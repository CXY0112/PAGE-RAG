"""核心数据结构：Node、Edge、EvidenceSpan、GraphPatch、QueryPlan（核心规格 §5/§8/§9）。"""

from pydantic import BaseModel, ConfigDict, Field

from algorithm.common.enums import (
    AssertionMode,
    FactStatus,
    GraphPatchOp,
    NodeKind,
    RelationType,
    RetrievalMode,
)


class EvidenceSpan(BaseModel):
    """原文证据定位单元（白皮书 §4.3）。所有正式知识必须可回溯到它。"""

    model_config = ConfigDict(frozen=True)

    id: str
    chapter_id: str
    paragraph_id: str | None = None
    sentence_start: int | None = None
    sentence_end: int | None = None
    char_start: int
    char_end: int
    epub_cfi: str | None = None
    text_hash: str
    evidence_text: str
    release_id: str | None = None  # 连载：本 span 所属期；完结版为 None（不参与 as-of 过滤）


class Paragraph(BaseModel):
    """解析产物：段落，偏移相对于所属章节重建文本（'\\n' 连接全部段落）。"""

    model_config = ConfigDict(frozen=True)

    id: str
    index: int
    text: str
    char_start: int
    char_end: int
    text_hash: str


class ParsedChapter(BaseModel):
    id: str
    index: int
    title: str
    is_front_matter: bool = False
    source: str | None = None  # epub href / "txt:行号范围"
    paragraphs: list[Paragraph] = Field(default_factory=list)

    def full_text(self) -> str:
        return "\n".join(p.text for p in self.paragraphs)


class ParsedDocument(BaseModel):
    """确定性解析输出：不可变文档骨架（白皮书 §6.1）。"""

    work_id: str
    title: str
    author: str | None = None
    source_format: str  # "epub" | "txt"
    chapters: list[ParsedChapter] = Field(default_factory=list)

    def body_chapters(self) -> list[ParsedChapter]:
        return [c for c in self.chapters if not c.is_front_matter]


class TextChunk(BaseModel):
    """抽取单元：700-1200 token 语义块（白皮书 §6.5）。

    chunk 文本是章节重建文本的连续切片；left/right_context 为补充窗口，
    只作为模型上下文，不参与证据定位。
    """

    model_config = ConfigDict(frozen=True)

    id: str
    chapter_id: str
    index: int
    text: str
    token_count: int
    char_start: int
    char_end: int
    paragraph_ids: list[str] = Field(default_factory=list)
    span_ids: list[str] = Field(default_factory=list)
    left_context: str = ""
    right_context: str = ""
    chunk_hash: str


class Node(BaseModel):
    id: str
    kind: NodeKind
    canonical_name: str
    aliases: list[str] = Field(default_factory=list)
    description: str | None = None
    attributes: dict = Field(default_factory=dict)
    confidence: float = Field(ge=0.0, le=1.0)
    assertion_mode: AssertionMode
    status: FactStatus = FactStatus.CANDIDATE
    release_id: str | None = None
    source_spans: list[str] = Field(default_factory=list)
    extractor: str | None = None
    extractor_version: str | None = None


class Edge(BaseModel):
    id: str
    source_id: str
    target_id: str
    canonical_relation: RelationType
    surface_relation: str | None = None
    directed: bool = True
    confidence: float = Field(ge=0.0, le=1.0)
    assertion_mode: AssertionMode
    status: FactStatus = FactStatus.CANDIDATE
    release_id: str | None = None
    source_spans: list[str] = Field(default_factory=list)
    attributes: dict = Field(default_factory=dict)  # 管线簿记：证据匹配方式、降级来源、支持次数等


class GraphPatchOperation(BaseModel):
    """强模型输出的单个图操作，op 限定在白名单内（白皮书 §6.9）。"""

    op: GraphPatchOp
    target_ids: list[str] = Field(default_factory=list)
    replacement: dict = Field(default_factory=dict)
    evidence_ids: list[str] = Field(default_factory=list)
    confidence: float = Field(ge=0.0, le=1.0)
    rationale_code: str | None = None


class GraphPatch(BaseModel):
    """可验证、可审计的图谱补丁，是强模型修改图谱的唯一通道。"""

    id: str
    operations: list[GraphPatchOperation]
    unresolved: list[str] = Field(default_factory=list)
    model_version: str
    input_packet_hash: str | None = None


class QueryPlan(BaseModel):
    """结构化查询计划（核心规格 §9）。"""

    intent: str
    seed_nodes: list[str] = Field(default_factory=list)
    node_types: list[NodeKind] = Field(default_factory=list)
    relation_types: list[RelationType] = Field(default_factory=list)
    max_hops: int = Field(default=2, ge=1, le=6)
    scope: str = "FULL_BOOK"
    retrieval_mode: RetrievalMode = RetrievalMode.LOCAL
    release_id: str | None = None
    allow_inference: bool = False
    token_budget: int = Field(default=8000, gt=0)
