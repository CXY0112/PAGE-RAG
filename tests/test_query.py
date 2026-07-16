"""M8：查询闭环测试（Fake 读取器/模型）。核心不变量：引用必须存在于检索证据集合（防幻引）。"""

import asyncio

import pytest

from algorithm.common.enums import RetrievalMode
from algorithm.common.models import EvidenceSpan
from algorithm.common.scoring import weighted_rrf
from algorithm.query.answer_generation import Answer, AnswerOutput, generate_answer
from algorithm.query.entity_linking import link_entities, sanitize_fulltext_query
from algorithm.query.evidence_grounding import ground_evidence
from algorithm.query.hybrid_retrieval import _row_to_span
from algorithm.query.local_search import Subgraph, local_search
from algorithm.query.pipeline import ask
from infrastructure.llm.base import ModelResponse


def make_span(span_id: str, text: str = "证据文本", chapter_id: str = "ch1") -> EvidenceSpan:
    return EvidenceSpan(
        id=span_id,
        chapter_id=chapter_id,
        char_start=0,
        char_end=len(text),
        text_hash="sha256:x",
        evidence_text=text,
    )


class FakeReader:
    def __init__(self):
        self.nodes = [
            {"id": "p1", "kind": "Person", "canonical_name": "梅尔基亚德斯",
             "confidence": 0.95, "source_spans": ["s1"]},
            {"id": "o1", "kind": "Object", "canonical_name": "磁铁",
             "confidence": 0.88, "source_spans": ["s2"]},
        ]
        self.edges = [
            {"id": "e1", "source_id": "p1", "target_id": "o1", "relation": "RELATED_TO",
             "confidence": 0.9, "surface_relation": "展示", "source_spans": ["s1", "s2"]},
        ]
        self.spans = {
            "s1": make_span("s1", "梅尔基亚德斯拖着两块磁铁挨家挨户进行展示。"),
            "s2": make_span("s2", "人人惊异地看到铁锅铁盆纷纷跌落。"),
        }

    def fulltext_search_entities(self, query, work_id, limit=10):
        return [dict(n, score=2.0) for n in self.nodes if n["canonical_name"] in query]

    def vector_search_entities(self, vector, work_id, limit=10):
        return [dict(n, score=0.8) for n in self.nodes]

    def neighborhood(self, work_id, seed_ids, max_hops=2, limit=40, release_ids=None):
        if not seed_ids:
            return {"nodes": [], "edges": []}
        if release_ids is None:
            return {"nodes": self.nodes, "edges": self.edges}

        def node_visible(node):
            return node.get("release_id") is None or node.get("release_id") in release_ids

        visible_nodes = [n for n in self.nodes if node_visible(n)]
        visible_ids = {n["id"] for n in visible_nodes}

        def edge_visible(edge):
            introduced = edge.get("release_id")
            if introduced is not None and introduced not in release_ids:
                return False
            if edge.get("valid_until") in release_ids:
                return False
            return edge["source_id"] in visible_ids and edge["target_id"] in visible_ids

        return {"nodes": visible_nodes, "edges": [e for e in self.edges if edge_visible(e)]}

    def get_evidence_spans(self, span_ids):
        return [self.spans[s] for s in span_ids if s in self.spans]

    def _span_row(self, sid):
        s = self.spans[sid]
        return {"id": s.id, "chapter_id": s.chapter_id, "char_start": s.char_start,
                "char_end": s.char_end, "text_hash": s.text_hash,
                "evidence_text": s.evidence_text, "release_id": s.release_id, "score": 1.0}

    def _visible(self, s, visible_until_chapter):
        return visible_until_chapter is None or s.chapter_id <= visible_until_chapter

    def fulltext_search_spans(self, query, work_id, limit=10, release_ids=None, visible_until_chapter=None):
        # 简化：含查询任一字符的 span 命中（passage 地板）；防剧透时只返回 chapter ≤ 边界的 span
        return [self._span_row(sid) for sid, s in self.spans.items()
                if any(ch in s.evidence_text for ch in query) and self._visible(s, visible_until_chapter)]

    def vector_search_spans(self, vector, work_id, limit=10, release_ids=None, visible_until_chapter=None):
        return [self._span_row(sid) for sid, s in self.spans.items()
                if self._visible(s, visible_until_chapter)]

    def vector_search_communities(self, vector, work_id, limit=5):
        return [{"id": "comm1", "community_id": 1, "title": "梅尔基亚德斯与发明",
                 "summary": "吉卜赛人带来磁铁等新奇事物。", "text": "梅尔基亚德斯与发明：吉卜赛人带来磁铁等新奇事物。",
                 "member_count": 20, "score": 0.9}]

    def paths_between(self, work_id, anchor_ids, max_len=3, candidate_limit=25, release_ids=None):
        # 两条候选路径：直接的"展示"边 vs 经磁力的长路径，供语义选路区分
        if {"p1", "o1"} <= set(anchor_ids):
            return [
                {"node_names": ["梅尔基亚德斯", "磁铁"],
                 "rels": [{"relation": "RELATED_TO", "surface_relation": "展示",
                           "source_spans": ["s1"]}], "len": 1},
                {"node_names": ["梅尔基亚德斯", "磁铁"],  # 同序列重复 → 应被去重
                 "rels": [{"relation": "RELATED_TO", "surface_relation": "展示",
                           "source_spans": ["s1"]}], "len": 1},
                {"node_names": ["梅尔基亚德斯", "马孔多", "磁铁"],
                 "rels": [{"relation": "LOCATED_IN", "surface_relation": "带到",
                           "source_spans": ["s2"]},
                          {"relation": "RELATED_TO", "surface_relation": "铁器跌落",
                           "source_spans": ["s2"]}], "len": 2},
            ]
        return []


class FakeEmbedder:
    async def embed(self, texts):
        return [[1.0, 0.0] for _ in texts]


class FakeChat:
    model = "fake"

    def __init__(self, output: AnswerOutput):
        self.output = output
        self.last_messages = None

    async def generate(self, messages, response_schema=None, temperature=0.2, max_tokens=2048):
        self.last_messages = messages
        return ModelResponse(content=self.output.model_dump_json(), parsed=self.output)


# ---------- RRF 与实体链接 ----------


def test_weighted_rrf_both_sources_rank_first():
    scores = weighted_rrf(
        {"fulltext": ["a", "b"], "vector": ["b", "c"]},
        weights={"fulltext": 1.0, "vector": 0.8},
    )
    assert max(scores, key=scores.get) == "b"  # 双源命中胜过单源第一
    assert set(scores) == {"a", "b", "c"}


def test_sanitize_fulltext_query():
    assert "AND" not in sanitize_fulltext_query('磁铁 AND "梅尔基亚德斯"?')
    assert sanitize_fulltext_query("梅尔基亚德斯/磁铁") == "梅尔基亚德斯 磁铁"
    assert sanitize_fulltext_query("What is the recurring structure ('X' -> Y)?") == (
        "What is the recurring structure 'X' > Y"
    )


def test_retrieval_row_preserves_paragraph_location():
    span = _row_to_span({
        "id": "span-1", "chapter_id": "w_ch001", "paragraph_id": "w_ch001_p0003",
        "char_start": 0, "char_end": 8, "text_hash": "sha256:x", "evidence_text": "证据文本",
    })
    assert span.paragraph_id == "w_ch001_p0003"


async def test_link_entities_fusion():
    reader = FakeReader()
    linked = await link_entities("梅尔基亚德斯的磁铁", "w1", reader, FakeEmbedder(), top_k=3)
    assert linked[0].canonical_name in ("梅尔基亚德斯", "磁铁")
    assert set(linked[0].sources) == {"fulltext", "vector"}


# ---------- 局部检索与证据回取 ----------


def test_local_search_empty_seeds():
    assert local_search([], "w1", FakeReader()).is_empty


def test_local_search_as_of_hides_superseded_edges():
    reader = FakeReader()
    reader.nodes = [
        {"id": "p1", "kind": "Person", "canonical_name": "阿尔卡迪奥", "release_id": "r1", "source_spans": ["s1"]},
        {"id": "pl1", "kind": "Place", "canonical_name": "马孔多", "release_id": "r1", "source_spans": ["s1"]},
        {"id": "pl2", "kind": "Place", "canonical_name": "首都", "release_id": "r2", "source_spans": ["s2"]},
    ]
    reader.edges = [
        {"id": "old", "source_id": "p1", "target_id": "pl1", "relation": "LOCATED_IN",
         "release_id": "r1", "valid_until": "r2", "confidence": 0.9, "source_spans": ["s1"]},
        {"id": "new", "source_id": "p1", "target_id": "pl2", "relation": "LOCATED_IN",
         "release_id": "r2", "confidence": 0.9, "source_spans": ["s2"]},
    ]

    at_r1 = local_search(["p1"], "w", reader, as_of_releases=["r1"])
    assert [e["id"] for e in at_r1.edges] == ["old"]

    at_r2 = local_search(["p1"], "w", reader, as_of_releases=["r1", "r2"])
    assert [e["id"] for e in at_r2.edges] == ["new"]


def test_ground_evidence_edge_first_and_capped():
    reader = FakeReader()
    subgraph = Subgraph(nodes=reader.nodes, edges=reader.edges)
    grounded = ground_evidence(subgraph, reader, max_spans=2)
    assert [g.citation_id for g in grounded] == [1, 2]
    # 关系证据优先：s1/s2 来自边，related 标注包含关系描述
    assert any("RELATED_TO" in r for r in grounded[0].related)


def test_ground_evidence_missing_span_skipped():
    reader = FakeReader()
    subgraph = Subgraph(
        nodes=[{"id": "x", "canonical_name": "幽灵", "confidence": 0.9, "source_spans": ["不存在"]}],
        edges=[],
    )
    assert ground_evidence(subgraph, reader) == []


# ---------- 回答与防幻引 ----------


async def test_answer_citation_hallucination_filtered():
    """防幻引：模型引用了不存在的证据编号 99，必须被剔除并记录。"""
    reader = FakeReader()
    subgraph = Subgraph(nodes=reader.nodes, edges=reader.edges)
    evidence = ground_evidence(subgraph, reader)
    chat = FakeChat(AnswerOutput(answer="他展示了磁铁 [1][99]", citations=[1, 99], sufficient=True))
    answer = await generate_answer("问题", evidence, [], chat)
    assert answer.citations == [1]
    assert answer.invalid_citations == [99]


async def test_answer_refuses_without_evidence():
    answer = await generate_answer("问题", [], [], FakeChat(AnswerOutput(answer="x", sufficient=True)))
    assert not answer.sufficient
    assert "无法回答" in answer.text


async def test_no_evidence_constraint_calls_model_without_evidence():
    chat = FakeChat(AnswerOutput(answer="模型生成的实质性回答", citations=[], sufficient=True))
    answer = await generate_answer(
        "没有检索证据的问题", [], [], chat, disable_evidence_constraint=True
    )
    assert answer.sufficient
    assert answer.text == "模型生成的实质性回答"
    assert chat.last_messages is not None
    assert "不构成知识边界" in chat.last_messages[0].content


async def test_no_evidence_constraint_allows_answer_without_citations():
    reader = FakeReader()
    evidence = ground_evidence(Subgraph(nodes=reader.nodes, edges=reader.edges), reader)
    chat = FakeChat(AnswerOutput(answer="未引用证据的回答", citations=[], sufficient=True))
    answer = await generate_answer(
        "问题", evidence, [], chat, disable_evidence_constraint=True
    )
    assert answer.sufficient
    assert answer.citations == []
    assert "可选上下文" in chat.last_messages[0].content


async def test_answer_insufficient_flag_passthrough():
    reader = FakeReader()
    evidence = ground_evidence(Subgraph(nodes=reader.nodes, edges=reader.edges), reader)
    chat = FakeChat(AnswerOutput(answer="证据未提及此事", citations=[], sufficient=False))
    answer = await generate_answer("问题", evidence, [], chat)
    assert not answer.sufficient


# ---------- 查询管线 ----------


async def test_ask_end_to_end():
    chat = FakeChat(AnswerOutput(answer="梅尔基亚德斯展示了磁铁 [1]", citations=[1], sufficient=True))
    result = await ask(
        "梅尔基亚德斯和磁铁是什么关系？",
        "w1",
        reader=FakeReader(),
        chat=chat,
        embedder=FakeEmbedder(),
    )
    assert result.plan.retrieval_mode == RetrievalMode.LOCAL
    assert result.plan.seed_nodes  # 计划记录种子
    assert result.answer.sufficient
    assert [e.citation_id for e in result.cited_evidence] == [1]
    # 证据片段确实进入了模型上下文
    assert "梅尔基亚德斯拖着两块磁铁" in chat.last_messages[-1].content


def test_local_evidence_answer_skips_redundant_spoiler_review():
    """章节过滤后的严格书内问答不再触发缺少原文上下文的二次守卫。"""
    result = asyncio.run(ask(
        "梅尔基亚德斯和磁铁是什么关系？",
        "w1",
        reader=FakeReader(),
        chat=FakeChat(AnswerOutput(answer="他展示了磁铁 [1]", citations=[1], sufficient=True)),
        embedder=FakeEmbedder(),
        visible_until_chapter=1,
    ))
    assert result.answer.sufficient
    assert result.answer.text == "他展示了磁铁 [1]"


async def test_no_hints_preserves_evidence_and_route_but_removes_prompt_hints():
    output = AnswerOutput(answer="梅尔基亚德斯展示了磁铁 [1]", citations=[1], sufficient=True)
    full_chat = FakeChat(output)
    no_hints_chat = FakeChat(output)
    kwargs = dict(
        question="梅尔基亚德斯和磁铁是什么关系？",
        work_id="w1",
        reader=FakeReader(),
        embedder=FakeEmbedder(),
        use_router=True,
    )
    full = await ask(chat=full_chat, **kwargs)
    no_hints = await ask(chat=no_hints_chat, disable_hints=True, **kwargs)

    assert [e.span.id for e in full.evidence] == [e.span.id for e in no_hints.evidence]
    assert [e.sources for e in full.evidence] == [e.sources for e in no_hints.evidence]
    assert full.route_trace.intent == no_hints.route_trace.intent == "relational"
    assert full.route_trace.path_requested and full.route_trace.path_used
    assert full.route_trace.hints_count > 0
    assert no_hints.route_trace.hints_count == 0
    assert "梅尔基亚德斯 -RELATED_TO-> 磁铁" in full_chat.last_messages[-1].content
    assert "图谱关系线索：\n（无）" in no_hints_chat.last_messages[-1].content


async def test_no_structural_guidance_disables_paths_and_hints_but_keeps_route_decision():
    output = AnswerOutput(answer="地板证据 [1]", citations=[1], sufficient=True)
    chat = FakeChat(output)
    result = await ask(
        "梅尔基亚德斯和磁铁是什么关系？",
        "w1",
        reader=FakeReader(),
        chat=chat,
        embedder=FakeEmbedder(),
        use_router=True,
        disable_hints=True,
        disable_paths=True,
    )
    assert result.route_trace.intent == "relational"
    assert result.route_trace.path_requested
    assert not result.route_trace.path_used
    assert result.route_trace.hints_count == 0
    assert all("path" not in evidence.sources for evidence in result.evidence)
    assert "图谱关系线索：\n（无）" in chat.last_messages[-1].content


async def test_no_floor_keeps_graph_route_and_removes_passage_sources():
    chat = FakeChat(AnswerOutput(answer="图证据 [1]", citations=[1], sufficient=True))
    result = await ask(
        "梅尔基亚德斯和磁铁是什么关系？",
        "w1",
        reader=FakeReader(),
        chat=chat,
        embedder=FakeEmbedder(),
        use_router=True,
        disable_floor=True,
    )
    assert result.linked and not result.subgraph.is_empty
    assert result.route_trace.intent == "relational"
    assert result.route_trace.path_requested
    assert result.evidence
    assert all(
        source not in {"passage_fulltext", "passage_vector"}
        for evidence in result.evidence
        for source in evidence.sources
    )


async def test_ask_global_mode_uses_community_summaries():
    """P1.6c：GLOBAL 模式用社区摘要作证据综合回答（主题/全局题）。"""
    chat = FakeChat(AnswerOutput(answer="吉卜赛人带来磁铁等新奇事物 [1]", citations=[1], sufficient=True))
    result = await ask(
        "这本书的主题是什么", "w1", reader=FakeReader(), chat=chat, embedder=FakeEmbedder(),
        mode=RetrievalMode.GLOBAL,
    )
    assert result.plan.retrieval_mode == RetrievalMode.GLOBAL
    assert result.evidence and result.evidence[0].sources == ["community"]
    assert result.answer.sufficient
    # 社区摘要文本进入了回答模型上下文
    assert "梅尔基亚德斯与发明" in chat.last_messages[-1].content
    assert result.route_trace.final_mode == "GLOBAL"
    assert result.route_trace.evidence_sources == {"community": 1}


async def test_ask_analytical_mode_not_implemented():
    with pytest.raises(NotImplementedError):
        await ask(
            "问题", "w1", reader=FakeReader(), chat=FakeChat(AnswerOutput(answer="", sufficient=True)),
            mode=RetrievalMode.ANALYTICAL,
        )


async def test_ask_refuses_only_when_graph_and_passage_both_empty():
    """混合检索：实体链接为空 + passage 地板也为空，才拒答（地板无条件在线）。"""
    class EmptyReader(FakeReader):
        def fulltext_search_entities(self, query, work_id, limit=10):
            return []

        def vector_search_entities(self, vector, work_id, limit=10):
            return []

        def fulltext_search_spans(self, query, work_id, limit=10, release_ids=None, visible_until_chapter=None):
            return []

        def vector_search_spans(self, vector, work_id, limit=10, release_ids=None, visible_until_chapter=None):
            return []

    result = await ask(
        "毫不相关的问题", "w1", reader=EmptyReader(),
        chat=FakeChat(AnswerOutput(answer="", sufficient=True)), embedder=FakeEmbedder(),
    )
    assert not result.answer.sufficient
    assert result.subgraph.is_empty


async def test_ask_no_evidence_constraint_answers_when_retrieval_is_empty():
    class EmptyReader(FakeReader):
        def fulltext_search_entities(self, query, work_id, limit=10):
            return []

        def vector_search_entities(self, vector, work_id, limit=10):
            return []

        def fulltext_search_spans(self, query, work_id, limit=10, release_ids=None, visible_until_chapter=None):
            return []

        def vector_search_spans(self, vector, work_id, limit=10, release_ids=None, visible_until_chapter=None):
            return []

    chat = FakeChat(AnswerOutput(answer="证据外回答", citations=[], sufficient=True))
    result = await ask(
        "毫不相关的问题", "w1", reader=EmptyReader(), chat=chat,
        embedder=FakeEmbedder(), disable_evidence_constraint=True,
    )
    assert result.answer.sufficient
    assert result.answer.text == "证据外回答"
    assert chat.last_messages is not None


def test_router_classifies_intents():
    """P1.2-④/P1.6e 路由：全局→GLOBAL、关系→path、事实→reranker、其余纯地板。"""
    from algorithm.common.enums import RetrievalMode
    from algorithm.query.router import route

    glob = route("这部小说反复出现的核心主题是什么？")
    assert glob.mode == RetrievalMode.GLOBAL and glob.intent == "global"
    rel = route("梅尔基亚德斯和磁铁是什么关系？")
    assert rel.use_path and rel.intent == "relational" and rel.mode == RetrievalMode.LOCAL
    fact = route("马孔多有多少户人家？")
    assert fact.use_reranker and not fact.use_path and fact.intent == "factoid"
    default = route("讲讲马孔多")
    assert not default.use_path and not default.use_reranker


async def test_additive_path_does_not_displace_floor():
    """P1.2-④ 加法集成：path span 只填预留配额，不挤占地板 top-k。"""
    from algorithm.query.hybrid_retrieval import hybrid_evidence
    from algorithm.query.local_search import Subgraph

    class FloorReader(FakeReader):
        # 地板只返回 s1（含答案），路径强行给一个无关 span s2
        def fulltext_search_spans(self, query, work_id, limit=10, release_ids=None, visible_until_chapter=None):
            return [self._span_row("s1")]

        def vector_search_spans(self, vector, work_id, limit=10, release_ids=None, visible_until_chapter=None):
            return [self._span_row("s1")]

    reader = FloorReader()
    ev = await hybrid_evidence(
        "问题", "w1", Subgraph(), reader, reader, FakeEmbedder(),
        max_spans=3, path_spans=["s2"], path_quota=1,
    )
    ids = [e.span.id for e in ev]
    assert "s1" in ids  # 地板证据必须保留（不被 path 挤掉）
    assert "s2" in ids  # path 在剩余配额里加进来
    assert ev[0].span.id == "s1"  # 地板在前


async def test_find_paths_dedupes_and_collects_spans():
    """P1.2-⑤b：候选路径去重、串行化为推理链、收集证据 span（无 reranker 退回最短优先）。"""
    from algorithm.query.path_retrieval import find_paths

    result = await find_paths("梅尔基亚德斯和磁铁", ["p1", "o1"], "w1", FakeReader())
    assert result.candidates == 2  # 3 条候选去重后 2 条不同节点序列
    assert result.hints and "梅尔基亚德斯" in result.hints[0]
    assert result.span_ids  # 收集到路径边证据
    assert (await find_paths("q", ["p1"], "w1", FakeReader())).span_ids == []  # 锚点不足 2 → 空


async def test_find_paths_semantic_selection_picks_relevant():
    """P1.2-⑤b 核心：同实体对，reranker 按问题语义选不同路径。"""
    from algorithm.query.path_retrieval import find_paths
    from infrastructure.llm.base import RankedDocument

    class PickLongPath:
        async def rerank(self, query, documents, top_k):
            order = sorted(range(len(documents)), key=lambda i: ("马孔多" not in documents[i], i))
            return [RankedDocument(index=i, score=1.0 - n * 0.1, document=documents[i])
                    for n, i in enumerate(order)][:top_k]

    result = await find_paths(
        "磁铁怎么影响马孔多", ["p1", "o1"], "w1", FakeReader(), reranker=PickLongPath(), top_paths=1
    )
    assert "马孔多" in result.hints[0]  # 语义选路选中了经马孔多的长路径
    assert result.span_ids == ["s2"]


async def test_reranker_reorders_fused_candidates():
    """P1.2-②：reranker 把相关 span 提到前面（覆盖 RRF 序）。"""
    from algorithm.query.hybrid_retrieval import hybrid_evidence
    from algorithm.query.local_search import Subgraph
    from infrastructure.llm.base import RankedDocument

    class FakeReranker:
        async def rerank(self, query, documents, top_k):
            # 把含"磁铁"的文档排到最前，模拟相关度重排
            order = sorted(range(len(documents)), key=lambda i: ("磁铁" not in documents[i], i))
            return [RankedDocument(index=i, score=1.0 - n * 0.1, document=documents[i])
                    for n, i in enumerate(order)][:top_k]

    reader = FakeReader()
    ev = await hybrid_evidence(
        "展示", "w1", Subgraph(), reader, reader, FakeEmbedder(),
        max_spans=2, reranker=FakeReranker(),
    )
    assert "磁铁" in ev[0].span.evidence_text  # 重排后含磁铁的 span 居首


async def test_ask_passage_floor_answers_without_linked_entities():
    """地板价值：实体没链接上，但 passage 检索到证据，仍能回答（不再直接拒答）。"""
    class NoEntityReader(FakeReader):
        def fulltext_search_entities(self, query, work_id, limit=10):
            return []

        def vector_search_entities(self, vector, work_id, limit=10):
            return []

    chat = FakeChat(AnswerOutput(answer="梅尔基亚德斯展示了磁铁 [1]", citations=[1], sufficient=True))
    result = await ask(
        "磁铁的展示", "w1", reader=NoEntityReader(), chat=chat, embedder=FakeEmbedder(),
    )
    assert not result.plan.seed_nodes  # 没有实体种子
    assert result.evidence  # 但 passage 地板捞到了证据
    assert result.answer.sufficient
    assert result.subgraph.is_empty


# ---------- P2.2 防剧透 ----------


class SchemaChat:
    """按 response_schema 返回不同结构化输出的 chat（同一实例既作答又当守卫）。"""
    model = "fake"

    def __init__(self, outputs: dict):
        self.outputs = outputs  # {schema_class: pydantic_instance}
        self.calls = 0

    async def generate(self, messages, response_schema=None, temperature=0.2, max_tokens=2048):
        self.calls += 1
        out = self.outputs[response_schema]
        return ModelResponse(content=out.model_dump_json(), parsed=out)


async def test_hybrid_evidence_spoiler_filters_future_spans():
    """第 1 层：passage 地板（检索层）与图谱邻域 span（materialize 兜底）都按章节边界过滤。"""
    from algorithm.query.hybrid_retrieval import hybrid_evidence

    reader = FakeReader()
    reader.spans = {
        "early": make_span("early", "前文已读到的内容磁铁", chapter_id="w1_ch003"),
        "future": make_span("future", "后文剧透磁铁结局", chapter_id="w1_ch018"),
    }
    # 图谱邻域同时引入一个后文 span，验证 materialize 兜底过滤
    subgraph = Subgraph(
        nodes=[{"id": "n1", "canonical_name": "磁铁", "confidence": 0.9, "source_spans": ["future"]}],
        edges=[],
    )
    ev = await hybrid_evidence(
        "磁铁", "w1", subgraph, reader, reader, FakeEmbedder(),
        max_spans=5, visible_until_chapter="w1_ch010",
    )
    ids = {e.span.id for e in ev}
    assert "early" in ids       # 前文章节可见
    assert "future" not in ids  # 后文章节被过滤（地板检索 + 图谱兜底两条路径都挡住）


async def test_spoiler_guard_redacts_leak():
    """第 2 层：守卫判定泄漏 → 用安全版本替换、清空引用、降级 sufficient。"""
    from algorithm.query.spoiler_guard import SpoilerVerdict, guard_answer

    answer = Answer(text="上校最终被枪决 [1]", sufficient=True, citations=[1])
    chat = SchemaChat({SpoilerVerdict: SpoilerVerdict(leaks=True, safe_answer="上校参与了多次战争。", reason="结局属后文")})
    guarded = await guard_answer("上校的结局", answer, 10, chat)
    assert guarded.text == "上校参与了多次战争。"
    assert not guarded.sufficient
    assert guarded.citations == []
    assert chat.calls == 1


async def test_spoiler_guard_passes_clean_answer():
    """守卫判定无泄漏 → 原样返回。"""
    from algorithm.query.spoiler_guard import SpoilerVerdict, guard_answer

    answer = Answer(text="马孔多由何塞建立 [1]", sufficient=True, citations=[1])
    chat = SchemaChat({SpoilerVerdict: SpoilerVerdict(leaks=False)})
    guarded = await guard_answer("谁建立了马孔多", answer, 10, chat)
    assert guarded is answer  # 未改写


async def test_spoiler_guard_reframes_refusal_to_boundary_message():
    """防剧透下的拒答 → 改写为"当前章节无法定论 + 可关闭防剧透"的动态文案，且不调用模型。"""
    from algorithm.query.spoiler_guard import SpoilerVerdict, guard_answer

    refusal = Answer(text="证据不足", sufficient=False)
    chat = SchemaChat({SpoilerVerdict: SpoilerVerdict(leaks=True, safe_answer="x")})
    guarded = await guard_answer("问题", refusal, 10, chat)
    assert not guarded.sufficient
    assert "第 10 章" in guarded.text  # 动态嵌入已读章节号
    assert "防剧透" in guarded.text     # 提示可关闭防剧透模式
    assert chat.calls == 0              # 拒答改写无需调用模型


async def test_ask_disabled_spoiler_is_noop():
    """开关关闭（visible_until_chapter=None）→ 不调用守卫，行为同现状。"""
    chat = FakeChat(AnswerOutput(answer="梅尔基亚德斯展示磁铁 [1]", citations=[1], sufficient=True))
    result = await ask("磁铁的展示", "w1", reader=FakeReader(), chat=chat, embedder=FakeEmbedder())
    assert result.answer.sufficient
    assert result.answer.citations == [1]  # 引用保留（守卫未介入）
