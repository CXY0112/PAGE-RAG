"""小模型候选抽取：按话语模式路由提取器，输出候选节点/关系/证据（白皮书 §6.6）。

P0 简化：discourse_mode 由用户手动指定（画像分类器在 P1）；
提取器输出高召回候选（status=candidate），清洗交给 M6 校验与对齐。

证据定位：模型为每个节点/关系给出原文引语 evidence_quote，
系统将引语匹配回 chunk 覆盖的段落级 EvidenceSpan；匹配失败时
回退绑定整个 chunk 的全部 span（M6 会按证据明确度降权）。
"""

import asyncio
import json
from dataclasses import dataclass, field
from pathlib import Path

from pydantic import BaseModel, Field

from algorithm.common.enums import (
    AssertionMode,
    DiscourseMode,
    FactStatus,
    NodeKind,
    RelationType,
)
from algorithm.common.exceptions import GraphRAGError, StructuredOutputError
from algorithm.common.language import detect_language  # noqa: F401（重导出，兼容既有 import）
from algorithm.common.models import Edge, EvidenceSpan, Node, TextChunk
from infrastructure.llm.base import ChatModel, Message

EXTRACTOR_VERSION = "v2"

# 输出预算梯度：常规 8192，被截断的密集 chunk 逐级升级重试。
# 第三档 24576：百年孤独英文版密集叙事 chunk（大量 Person/Event+关系）实测烧穿 16384，
# 6/180 chunk 截断丢失（含结尾章）→ 加档兜底。24576 与答案生成同档，MiMo 实测可用。
_MAX_TOKENS_BUDGETS = (8192, 16384, 24576)


# ---------- 模型输出 Schema ----------


class ExtractedNode(BaseModel):
    kind: str = Field(description="节点类型")
    name: str = Field(description="规范名称")
    aliases: list[str] = Field(default_factory=list, description="文中出现的别名/称谓")
    description: str | None = Field(default=None, description="一句话描述")
    evidence_quote: str = Field(description="支撑该节点的原文片段（必须逐字摘自正文）")
    # 默认 0.5：小模型偶发漏字段（实测 9 次重试都漏）会毁掉整 chunk；
    # 兜底值压低模型置信特征（权重 0.40），单 chunk 事实只会落 uncertain
    confidence: float = Field(default=0.5, ge=0.0, le=1.0)


class ExtractedEdge(BaseModel):
    source: str = Field(description="源节点规范名称")
    target: str = Field(description="目标节点规范名称")
    relation: str = Field(description="标准关系类型")
    surface_text: str | None = Field(default=None, description="原文中表达该关系的措辞")
    evidence_quote: str = Field(description="支撑该关系的原文片段（必须逐字摘自正文）")
    confidence: float = Field(default=0.5, ge=0.0, le=1.0)


class ChunkExtraction(BaseModel):
    nodes: list[ExtractedNode] = Field(default_factory=list)
    edges: list[ExtractedEdge] = Field(default_factory=list)
    unresolved_references: list[str] = Field(
        default_factory=list, description="无法消解的代词或指代"
    )


# ---------- 提取器定义 ----------


@dataclass(frozen=True)
class ExtractorSpec:
    name: str
    node_kinds: tuple[NodeKind, ...]
    relations: tuple[RelationType, ...]
    instruction: str  # 中文 body（语言槽 zh）；保持原样以零回归
    instruction_en: str = ""  # 英文 body（语言槽 en），缺省回退中文


_NARRATIVE = ExtractorSpec(
    name="narrative",
    node_kinds=(
        NodeKind.PERSON,
        NodeKind.ORGANIZATION,
        NodeKind.PLACE,
        NodeKind.OBJECT,
        NodeKind.EVENT,
    ),
    relations=(
        RelationType.PARTICIPATES_IN,
        RelationType.CAUSES,
        RelationType.ENABLES,
        RelationType.PRECEDES,
        RelationType.MOTIVATES,
        RelationType.LOCATED_IN,
        RelationType.CHANGES_STATE_OF,
        RelationType.PART_OF,
        RelationType.ASSOCIATED_WITH,
        RelationType.RELATED_TO,
    ),
    instruction=(
        "你是叙事文本知识抽取器。从正文中抽取人物(Person)、组织(Organization)、"
        "地点(Place)、重要物品(Object)、事件(Event)，以及它们之间的关系。\n"
        "节点要求：\n"
        "1. 人物与世界的每个重要互动都建模为 Event 节点，命名用「主体+动作(+对象)」"
        "（如「何塞购买磁铁」「奥雷里亚诺见识冰块」）；\n"
        "2. 人物的别名、称谓、绰号记入 aliases，不要拆成多个节点；\n"
        "3. 泛指（人们、村民们）和无名场所（街道、房间）不抽取；\n"
        "4. 人物说的话表达的主张不要当作事实节点。\n"
        "关系的类型约束（必须遵守，违反即无效）：\n"
        "- PARTICIPATES_IN：人物/组织 → 事件（目标只能是 Event，不能是物品或地点）；\n"
        "- CAUSES / PRECEDES：事件 → 事件，且 CAUSES 仅在原文有明确因果表述"
        "（因为/导致/因此/于是）时使用，仅先后出现用 PRECEDES；\n"
        "- MOTIVATES：人物/事件 → 事件（动机驱动）；\n"
        "- LOCATED_IN：人物/事件/组织 → 地点；\n"
        "- CHANGES_STATE_OF：事件 → 人物/物品/地点；\n"
        "- PART_OF：部分 → 整体（不用于人际关系）；\n"
        "- ASSOCIATED_WITH：人物 ↔ 人物（婚姻、亲属、友谊等，surface_text 写明具体关系）。\n"
        "同一对节点的同一关系只输出一次。\n"
        "置信度要求如实区分：原文明确陈述 0.9-1.0；语义明确但表述间接 0.7-0.9；"
        "需要推断 0.4-0.7。禁止全部给 1.0。"
    ),
    instruction_en=(
        "You are a narrative knowledge extractor. From the BODY text, extract characters "
        "(Person), organizations (Organization), places (Place), important objects (Object), "
        "and events (Event), together with the relations among them.\n"
        "Node requirements:\n"
        "1. Model every significant interaction between a character and the world as an Event "
        "node, named as 'subject + action (+ object)' (e.g. 'Jose buys magnets', "
        "'Aureliano discovers ice');\n"
        "2. Record a character's aliases, titles and nicknames in aliases; do not split them "
        "into separate nodes;\n"
        "3. Do not extract generic groups (people, villagers) or unnamed locations "
        "(the street, the room);\n"
        "4. Do not treat propositions spoken by a character as fact nodes.\n"
        "Relation type constraints (must obey; a violation is invalid):\n"
        "- PARTICIPATES_IN: Person/Organization -> Event (target must be an Event, not an "
        "object or place);\n"
        "- CAUSES / PRECEDES: Event -> Event; use CAUSES only when the text explicitly states "
        "causality (because/led to/therefore/so), otherwise use PRECEDES for mere ordering;\n"
        "- MOTIVATES: Person/Event -> Event (motivation-driven);\n"
        "- LOCATED_IN: Person/Event/Organization -> Place;\n"
        "- CHANGES_STATE_OF: Event -> Person/Object/Place;\n"
        "- PART_OF: part -> whole (not for interpersonal relations);\n"
        "- ASSOCIATED_WITH: Person <-> Person (marriage, kinship, friendship, etc.; state the "
        "specific relation in surface_text).\n"
        "Output the same (node pair, relation) only once.\n"
        "Assign confidence honestly: explicitly stated 0.9-1.0; semantically clear but "
        "indirect 0.7-0.9; requires inference 0.4-0.7. Do not give everything 1.0."
    ),
)

_CONCEPTUAL = ExtractorSpec(
    name="conceptual",
    node_kinds=(NodeKind.CONCEPT, NodeKind.METHOD),
    relations=(
        RelationType.DEFINES,
        RelationType.IS_A,
        RelationType.PART_OF,
        RelationType.DEPENDS_ON,
        RelationType.CONTRASTS_WITH,
        RelationType.APPLIES_TO,
        RelationType.EXEMPLIFIES,
        RelationType.RELATED_TO,
    ),
    instruction=(
        "你是概念知识抽取器。从正文中抽取被定义、解释、比较或依赖的概念(Concept)"
        "和方法(Method)，以及概念间关系。\n"
        "要求：\n"
        "1. 概念必须有定义句或跨段稳定含义，一次性修辞短语不抽取；\n"
        "2. 有明确定义句时用 DEFINES，并把定义记入 description；\n"
        "3. 上下位用 IS_A，前置依赖用 DEPENDS_ON，对比用 CONTRASTS_WITH。"
    ),
    instruction_en=(
        "You are a conceptual-knowledge extractor. From the BODY text, extract concepts "
        "(Concept) and methods (Method) that are defined, explained, compared or depended "
        "upon, together with the relations among concepts.\n"
        "Requirements:\n"
        "1. A concept must have a defining sentence or a stable cross-paragraph meaning; "
        "do not extract one-off rhetorical phrases;\n"
        "2. When there is an explicit defining sentence, use DEFINES and record the "
        "definition in description;\n"
        "3. Use IS_A for hypernym/hyponym, DEPENDS_ON for prerequisite dependency, "
        "CONTRASTS_WITH for contrast."
    ),
)

_ARGUMENTATIVE = ExtractorSpec(
    name="argumentative",
    node_kinds=(NodeKind.CLAIM, NodeKind.EVIDENCE, NodeKind.CONCEPT),
    relations=(
        RelationType.ASSERTS,
        RelationType.SUPPORTS,
        RelationType.OPPOSES,
        RelationType.QUALIFIES,
        RelationType.ASSUMES,
        RelationType.DERIVES,
        RelationType.RELATED_TO,
    ),
    instruction=(
        "你是论证结构抽取器。从正文中抽取主张(Claim)、证据(Evidence)和论证关系。\n"
        "要求：\n"
        "1. Claim 记录提出者与立场，写入 description（如「作者主张：…」）；\n"
        "2. 证据支持/反驳主张用 SUPPORTS/OPPOSES，目标必须是 Claim；\n"
        "3. 区分作者观点与被引述观点。"
    ),
    instruction_en=(
        "You are an argument-structure extractor. From the BODY text, extract claims "
        "(Claim), evidence (Evidence) and argumentative relations.\n"
        "Requirements:\n"
        "1. Name a Claim as a concise, self-contained proposition (do NOT prefix it with "
        "'The author argues'). Record the proponent and stance in description, phrased as "
        "'The author argues that ...' for the author's own claims, or 'According to "
        "<source>, ...' for claims attributed to others;\n"
        "2. Name an Evidence node as 'Evidence: ...';\n"
        "3. Use SUPPORTS/OPPOSES when evidence supports/refutes a claim; the target must "
        "be a Claim;\n"
        "4. Distinguish the author's own views from views quoted from others."
    ),
)

EXTRACTORS: dict[DiscourseMode, ExtractorSpec] = {
    DiscourseMode.NARRATIVE: _NARRATIVE,
    DiscourseMode.CONCEPTUAL: _CONCEPTUAL,
    DiscourseMode.ARGUMENTATIVE: _ARGUMENTATIVE,
}


def route_extractors(modes: list[DiscourseMode]) -> list[ExtractorSpec]:
    """P0 路由：按用户指定的话语模式选择提取器（画像分类器在 P1 接入）。"""
    specs = []
    for mode in modes:
        if mode not in EXTRACTORS:
            raise ValueError(f"P0 暂不支持话语模式 {mode}，可选: {list(EXTRACTORS)}")
        specs.append(EXTRACTORS[mode])
    return specs


# ---------- 抽取执行 ----------


@dataclass
class ChunkExtractionResult:
    chunk_id: str
    extractor: str
    nodes: list[Node] = field(default_factory=list)
    edges: list[Edge] = field(default_factory=list)
    unresolved_references: list[str] = field(default_factory=list)
    dropped_edges: list[str] = field(default_factory=list)  # 端点缺失被丢弃的关系
    from_cache: bool = False
    error: str | None = None  # 抽取失败原因（失败 chunk 跳过不中断构图）


# ---------- 语言槽：meta 骨架共享，语言相关文案按文档语言取（zh 渲染与原实现逐字一致） ----------

_KIND_SEP = {"zh": "、", "en": ", "}
_KNOWN_SEP = {"zh": "；", "en": "; "}
_NONE_TOKEN = {"zh": "（无）", "en": "(none)"}

_USER_TEMPLATE = {
    "zh": (
        "已知实体（同名时沿用规范名）：{known}\n\n"
        "【前文片段（仅供理解，不要从中抽取）】\n{left}\n\n"
        "【正文（从这里抽取）】\n{body}\n\n"
        "【后文片段（仅供理解，不要从中抽取）】\n{right}"
    ),
    "en": (
        "Known entities (reuse the canonical name when the same entity reappears): {known}\n\n"
        "[Preceding context (for understanding only; do NOT extract from it)]\n{left}\n\n"
        "[BODY (extract from here)]\n{body}\n\n"
        "[Following context (for understanding only; do NOT extract from it)]\n{right}"
    ),
}

_SYSTEM_TAIL = {
    "zh": (
        "允许的节点类型：{kinds}\n"
        "允许的关系类型：{relations}\n"
        "每个节点和关系必须给出 evidence_quote：逐字摘自【正文】的一句原文（不超过 80 字）。"
        "宁可多抽（高召回），置信度如实给出；不确定的项给低置信度而不是省略。"
    ),
    "en": (
        "Allowed node types: {kinds}\n"
        "Allowed relation types: {relations}\n"
        "Every node and relation must include an evidence_quote: one sentence copied "
        "verbatim from the BODY (up to ~60 words). Prefer high recall (extract liberally); "
        "give confidence honestly; for uncertain items give a low confidence rather than "
        "omitting them.\n"
        "OUTPUT LANGUAGE: write every canonical name, alias, description, surface_text and "
        "evidence_quote in English, copied verbatim from the BODY where applicable. Never "
        "translate the source into another language."
    ),
}


def _build_messages(
    chunk: TextChunk,
    spec: ExtractorSpec,
    known_entities: list[str],
    language: str = "zh",
) -> list[Message]:
    lang = language if language in _SYSTEM_TAIL else "zh"
    kinds = _KIND_SEP[lang].join(k.value for k in spec.node_kinds)
    relations = _KIND_SEP[lang].join(r.value for r in spec.relations)
    none_tok = _NONE_TOKEN[lang]
    known = _KNOWN_SEP[lang].join(known_entities[:50]) if known_entities else none_tok
    user = _USER_TEMPLATE[lang].format(
        known=known,
        left=chunk.left_context or none_tok,
        body=chunk.text,
        right=chunk.right_context or none_tok,
    )
    instruction = spec.instruction if lang == "zh" else (spec.instruction_en or spec.instruction)
    system = f"{instruction}\n\n" + _SYSTEM_TAIL[lang].format(kinds=kinds, relations=relations)
    return [Message(role="system", content=system), Message(role="user", content=user)]


def _match_spans(
    quote: str, chunk: TextChunk, spans_by_id: dict[str, EvidenceSpan]
) -> tuple[list[str], bool]:
    """把模型引语匹配回段落级 span；失败时回退整个 chunk 的 span 集。

    返回 (span_ids, 是否精确命中)。精确与否参与 M6 置信度计算（证据明确度）。"""
    quote = quote.strip()
    if quote:
        probe = quote[:40]  # 引语可能被模型截断或轻微改写，用前缀提高命中率
        matched = [
            sid
            for sid in chunk.span_ids
            if sid in spans_by_id and probe in spans_by_id[sid].evidence_text
        ]
        if matched:
            return matched, True
    return list(chunk.span_ids), False


def _to_candidates(
    raw: ChunkExtraction,
    chunk: TextChunk,
    spec: ExtractorSpec,
    spans_by_id: dict[str, EvidenceSpan],
) -> ChunkExtractionResult:
    result = ChunkExtractionResult(chunk_id=chunk.id, extractor=spec.name)
    allowed_kinds = {k.value for k in spec.node_kinds}
    allowed_relations = {r.value for r in spec.relations}
    name_to_id: dict[str, str] = {}

    for i, item in enumerate(raw.nodes):
        if item.kind not in allowed_kinds or not item.name.strip():
            continue
        node_id = f"cand_{chunk.id}_{spec.name}_n{i}"
        name_to_id[item.name.strip()] = node_id
        for alias in item.aliases:
            name_to_id.setdefault(alias.strip(), node_id)
        spans, exact = _match_spans(item.evidence_quote, chunk, spans_by_id)
        result.nodes.append(
            Node(
                id=node_id,
                kind=NodeKind(item.kind),
                canonical_name=item.name.strip(),
                aliases=[a.strip() for a in item.aliases if a.strip()],
                description=item.description,
                attributes={"evidence_match": "exact" if exact else "fallback"},
                confidence=item.confidence,
                assertion_mode=AssertionMode.BOOK_ASSERTED,
                status=FactStatus.CANDIDATE,
                source_spans=spans,
                extractor=spec.name,
                extractor_version=EXTRACTOR_VERSION,
            )
        )

    for i, item in enumerate(raw.edges):
        source_id = name_to_id.get(item.source.strip())
        target_id = name_to_id.get(item.target.strip())
        if source_id is None or target_id is None:
            result.dropped_edges.append(f"{item.source} -{item.relation}-> {item.target}")
            continue
        # 不在白名单的关系降级为 RELATED_TO（候选召回边），原措辞保留
        if item.relation in allowed_relations:
            relation = RelationType(item.relation)
        else:
            relation = RelationType.RELATED_TO
        spans, exact = _match_spans(item.evidence_quote, chunk, spans_by_id)
        result.edges.append(
            Edge(
                id=f"cand_{chunk.id}_{spec.name}_e{i}",
                source_id=source_id,
                target_id=target_id,
                canonical_relation=relation,
                surface_relation=item.surface_text or item.relation,
                confidence=item.confidence,
                assertion_mode=AssertionMode.BOOK_ASSERTED,
                status=FactStatus.CANDIDATE,
                source_spans=spans,
                attributes={"evidence_match": "exact" if exact else "fallback"},
            )
        )
    result.unresolved_references = raw.unresolved_references
    return result


class ExtractionCache:
    """文件缓存：chunk_hash + extractor + 版本 + 模型 为幂等键（核心规格 §13.2）。"""

    def __init__(self, cache_dir: str | Path):
        self._dir = Path(cache_dir)
        self._dir.mkdir(parents=True, exist_ok=True)

    def _path(self, chunk: TextChunk, spec: ExtractorSpec, model: str) -> Path:
        key = f"{chunk.chunk_hash.removeprefix('sha256:')}_{spec.name}_{EXTRACTOR_VERSION}_{model.replace('/', '_')}"
        return self._dir / f"{key}.json"

    def get(self, chunk: TextChunk, spec: ExtractorSpec, model: str) -> ChunkExtraction | None:
        path = self._path(chunk, spec, model)
        if path.exists():
            return ChunkExtraction.model_validate_json(path.read_text(encoding="utf-8"))
        return None

    def put(self, chunk: TextChunk, spec: ExtractorSpec, model: str, raw: ChunkExtraction) -> None:
        self._path(chunk, spec, model).write_text(
            raw.model_dump_json(), encoding="utf-8"
        )


async def extract_chunk(
    chat: ChatModel,
    chunk: TextChunk,
    spec: ExtractorSpec,
    spans_by_id: dict[str, EvidenceSpan],
    known_entities: list[str] | None = None,
    cache: ExtractionCache | None = None,
    language: str = "zh",
) -> ChunkExtractionResult:
    model_name = getattr(chat, "model", "unknown")
    if cache is not None:
        cached = cache.get(chunk, spec, model_name)
        if cached is not None:
            result = _to_candidates(cached, chunk, spec, spans_by_id)
            result.from_cache = True
            return result
    # 高召回抽取输出量大（含逐字引语），密集 chunk 可能超过常规预算被截断——
    # 截断时用更大预算重试一次，而不是让整本书构图失败
    raw: ChunkExtraction | None = None
    for budget in _MAX_TOKENS_BUDGETS:
        try:
            response = await chat.generate(
                _build_messages(chunk, spec, known_entities or [], language),
                response_schema=ChunkExtraction,
                temperature=0.1,
                max_tokens=budget,
            )
            raw = response.parsed
            break
        except StructuredOutputError as exc:
            if not exc.truncated or budget == _MAX_TOKENS_BUDGETS[-1]:
                raise
    assert raw is not None
    if cache is not None:
        cache.put(chunk, spec, model_name, raw)
    return _to_candidates(raw, chunk, spec, spans_by_id)


async def extract_chunks(
    chat: ChatModel,
    chunks: list[TextChunk],
    specs: list[ExtractorSpec],
    spans_by_id: dict[str, EvidenceSpan],
    known_entities: list[str] | None = None,
    cache: ExtractionCache | None = None,
    concurrency: int = 16,
    language: str = "zh",
) -> list[ChunkExtractionResult]:
    """并行抽取（同章节内独立单元可并行，白皮书 §6.6）。

    单 chunk 失败只标记 error 跳过，不让整本书构图中断——失败 chunk 可在
    重跑时凭缓存幂等键补抽。
    """
    semaphore = asyncio.Semaphore(concurrency)

    async def run_one(chunk: TextChunk, spec: ExtractorSpec) -> ChunkExtractionResult:
        async with semaphore:
            try:
                return await extract_chunk(
                    chat, chunk, spec, spans_by_id, known_entities, cache, language
                )
            except GraphRAGError as exc:
                return ChunkExtractionResult(
                    chunk_id=chunk.id, extractor=spec.name, error=str(exc)
                )

    tasks = [run_one(chunk, spec) for chunk in chunks for spec in specs]
    return list(await asyncio.gather(*tasks))
