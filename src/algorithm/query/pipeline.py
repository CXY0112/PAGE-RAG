"""PAGE-RAG query orchestration: retrieval, evidence packaging, and grounded answering."""

from collections import Counter
from dataclasses import asdict, dataclass, field
from typing import Callable, Protocol

from algorithm.common.enums import RetrievalMode
from algorithm.common.language import detect_language
from algorithm.common.models import QueryPlan
from algorithm.query.answer_generation import Answer, generate_answer
from algorithm.query.entity_linking import EntitySearcher, LinkedEntity, link_entities
from algorithm.query.evidence_grounding import GroundedEvidence, SpanReader
from algorithm.query.hybrid_retrieval import SpanSearcher, hybrid_evidence
from algorithm.query.local_search import NeighborhoodReader, Subgraph, local_search
from algorithm.query.global_search import CommunitySearcher, global_evidence
from algorithm.query.path_retrieval import PathSearcher, find_paths
from algorithm.query.router import RouteDecision, route as route_question
from algorithm.query.spoiler_guard import guard_answer
from infrastructure.llm.base import ChatModel, EmbeddingModel, Message, Reranker


class GraphReader(
    EntitySearcher, NeighborhoodReader, SpanReader, SpanSearcher, PathSearcher,
    CommunitySearcher, Protocol,
):
    """查询阶段需要的完整读取协议（infrastructure.neo4j.Neo4jRepository 满足）。"""


@dataclass
class QueryResult:
    question: str
    plan: QueryPlan
    linked: list[LinkedEntity] = field(default_factory=list)
    subgraph: Subgraph = field(default_factory=Subgraph)
    evidence: list[GroundedEvidence] = field(default_factory=list)
    path_hints: list[str] = field(default_factory=list)  # 语义选路选中的路径（可观测）
    answer: Answer | None = None
    route_trace: "RouteTrace | None" = None

    @property
    def cited_evidence(self) -> list[GroundedEvidence]:
        if self.answer is None:
            return []
        cited = set(self.answer.citations)
        return [e for e in self.evidence if e.citation_id in cited]


@dataclass
class RouteTrace:
    """逐题实际执行的路由信息，供消融审计而非参与检索决策。"""

    router_enabled: bool
    intent: str
    initial_mode: str
    final_mode: str
    path_requested: bool
    path_used: bool = False
    reranker_requested: bool = False
    reranker_used: bool = False
    seed_entity_count: int = 0
    evidence_sources: dict[str, int] = field(default_factory=dict)
    hints_count: int = 0

    def as_dict(self) -> dict:
        return asdict(self)


async def ask(
    question: str,
    work_id: str,
    *,
    reader: GraphReader,
    chat: ChatModel,
    embedder: EmbeddingModel | None = None,
    mode: RetrievalMode = RetrievalMode.LOCAL,
    top_k_entities: int = 5,
    max_hops: int = 2,
    max_spans: int = 12,
    reranker: Reranker | None = None,
    enable_paths: bool = False,  # 静态开关：无路由时是否对 ≥2 锚点题启用 path
    use_router: bool = False,  # P1.2-④：按问句类型路由 path/reranker（地板始终在线，路由只做加法）
    route_fn: Callable[[str], RouteDecision] | None = None,  # 实验适配器可注入隔离路由；产品默认不变
    disable_floor: bool = False,  # 消融 去增强检索：关闭 passage 地板，退回纯图谱邻域检索
    disable_global: bool = False,  # 消融 去社区摘要：禁止路由升级到 GLOBAL（主题题留 LOCAL）
    disable_hints: bool = False,  # 知识边界消融：保留证据集合，仅不向回答模型传图关系/path hints
    disable_paths: bool = False,  # 结构引导消融：保留路由决策但禁止实际执行 path 检索
    disable_evidence_constraint: bool = False,  # 消融：证据仅作可选上下文，允许模型越过证据边界回答
    as_of_releases: list[str] | None = None,  # 连载版本化：只用这些可见期的证据（None=全部，完结版不变）
    visible_until_chapter: int | None = None,  # 受限语料范围：只用 chapter ≤ K 的证据；None=全书
    conversation_history: list[Message] | None = None,  # 最近几轮问答，仅用于理解追问
) -> QueryResult:
    # P2.2 防剧透边界：K → chapter_id 边界字符串（chapter_id = {work_id}_chNNN，按阅读序可排序）
    chapter_boundary = (
        f"{work_id}_ch{visible_until_chapter:03d}" if visible_until_chapter is not None else None
    )

    # P1.2-④/P1.6e 路由：决定模式（LOCAL/GLOBAL）+ 地板之上叠哪种增量；误判最坏退回纯地板
    initial_mode = mode
    if use_router:
        decision = (route_fn or route_question)(question)
        if decision.mode == RetrievalMode.GLOBAL and not disable_global:
            mode = RetrievalMode.GLOBAL  # 路由识别为全局题 → 升级 GLOBAL
        want_paths = decision.use_path
        want_reranker = reranker if decision.use_reranker else None
    else:
        want_paths, want_reranker = enable_paths, reranker
        decision = None

    route_trace = RouteTrace(
        router_enabled=use_router,
        intent=decision.intent if decision is not None else "static",
        initial_mode=initial_mode.value,
        final_mode=mode.value,
        path_requested=bool(want_paths),
        reranker_requested=want_reranker is not None,
    )

    finalize = dict(
        visible_until_chapter=visible_until_chapter,
        require_spoiler_guard=mode == RetrievalMode.GLOBAL,
    )
    if mode == RetrievalMode.GLOBAL:
        # GLOBAL：社区摘要跨全图，第 1 层检索过滤不适用 → 仅靠第 2 层模型守卫防剧透
        result = await _ask_global(
            question, work_id, reader, chat, embedder, max_spans,
            disable_hints=disable_hints,
            disable_evidence_constraint=disable_evidence_constraint,
            conversation_history=conversation_history,
        )
        result.route_trace = route_trace
        route_trace.evidence_sources = _count_evidence_sources(result.evidence)
        route_trace.hints_count = 0 if disable_hints else sum(bool(e.related) for e in result.evidence)
        return await _finalize_answer(result, question, chat, **finalize)
    if mode != RetrievalMode.LOCAL:
        raise NotImplementedError(f"仅支持 LOCAL / GLOBAL 检索模式，{mode} 在后续实现")

    # 图谱路径（可能为空）：实体链接 → 邻域。作为加法增量，不再是召回的唯一入口。
    linked = await link_entities(question, work_id, reader, embedder, top_k=top_k_entities)
    plan = QueryPlan(
        intent="LOCAL_FACT",
        seed_nodes=[e.id for e in linked],
        retrieval_mode=mode,
        max_hops=max_hops,
        scope="FULL_BOOK",
    )
    result = QueryResult(question=question, plan=plan, linked=linked)
    result.route_trace = route_trace
    route_trace.seed_entity_count = len(linked)
    result.subgraph = (
        local_search(
            plan.seed_nodes,
            work_id,
            reader,
            max_hops=max_hops,
            limit=40,
            as_of_releases=as_of_releases,
        )
        if linked
        else Subgraph()
    )

    # 路径检索（P1.2-③/④/⑤b）：路由判定关系/多跳 + ≥2 锚点时，枚举候选路径并按问题语义选路。
    # 选路用 reranker 实例（不受 want_reranker 影响——那是 span 重排的开关，与选路是两回事）。
    paths = (
        await find_paths(
            question,
            plan.seed_nodes,
            work_id,
            reader,
            reranker=reranker,
            embedder=embedder,
            as_of_releases=as_of_releases,
        )
        if want_paths and not disable_paths and len(plan.seed_nodes) >= 2
        else None
    )

    # 混合检索：passage 地板 + 图谱邻域（RRF）→（可选 reranker）→ 加法叠 path（P1.2-④ 不挤地板）。
    result.evidence = await hybrid_evidence(
        question, work_id, result.subgraph, reader, reader, embedder,
        max_spans=max_spans, reranker=want_reranker,
        path_spans=paths.span_ids if paths else None,
        disable_passage_floor=disable_floor,
        as_of_releases=as_of_releases,
        visible_until_chapter=chapter_boundary,
    )
    # 图谱关系线索 + 路径推理链一起喂给回答模型
    result.path_hints = paths.hints if paths else []
    route_trace.path_used = bool(paths and (paths.hints or paths.span_ids))
    route_trace.reranker_used = bool(want_reranker is not None and result.evidence)
    route_trace.evidence_sources = _count_evidence_sources(result.evidence)
    hints = [] if disable_hints else result.subgraph.edge_labels() + result.path_hints
    route_trace.hints_count = len(hints)
    result.answer = await generate_answer(
        question,
        result.evidence,
        hints,
        chat,
        language=detect_language(question),
        disable_evidence_constraint=disable_evidence_constraint,
        conversation_history=conversation_history,
    )
    return await _finalize_answer(result, question, chat, **finalize)


async def _finalize_answer(
    result: QueryResult,
    question: str,
    chat: ChatModel,
    *,
    visible_until_chapter: int | None,
    require_spoiler_guard: bool,
) -> QueryResult:
    """对无法在检索阶段按章节过滤的全局结果施加范围守卫。"""
    if result.answer is None:
        return result
    if visible_until_chapter is not None and require_spoiler_guard:
        result.answer = await guard_answer(question, result.answer, visible_until_chapter, chat)
    return result


async def _ask_global(
    question: str,
    work_id: str,
    reader: GraphReader,
    chat: ChatModel,
    embedder: EmbeddingModel | None,
    max_spans: int,
    *,
    disable_hints: bool = False,
    disable_evidence_constraint: bool = False,
    conversation_history: list[Message] | None = None,
) -> QueryResult:
    """GLOBAL 模式（P1.6c）：相关社区摘要 → 综合回答。主题/全局题的解。"""
    plan = QueryPlan(
        intent="GLOBAL_THEME", seed_nodes=[], retrieval_mode=RetrievalMode.GLOBAL,
        max_hops=1, scope="FULL_BOOK",
    )
    result = QueryResult(question=question, plan=plan)
    language = detect_language(question)
    if embedder is None:
        result.answer = await generate_answer(
            question, [], [], chat, language=language,
            disable_evidence_constraint=disable_evidence_constraint,
            conversation_history=conversation_history,
        )
        return result
    result.evidence = await global_evidence(question, work_id, reader, embedder, top_k=max_spans // 2)
    hints = [] if disable_hints else [
        e.related[0] for e in result.evidence if e.related
    ]  # 社区主题作线索
    result.answer = await generate_answer(
        question, result.evidence, hints, chat, language=language,
        disable_evidence_constraint=disable_evidence_constraint,
        conversation_history=conversation_history,
    )
    return result


def _count_evidence_sources(evidence: list[GroundedEvidence]) -> dict[str, int]:
    counts: Counter[str] = Counter()
    for item in evidence:
        for source in item.sources or ["unspecified"]:
            counts[source] += 1
    return dict(sorted(counts.items()))
