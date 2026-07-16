"""构建阶段唯一编排入口（核心规格 §11）：解析 → 分块 → 抽取 → 校验 → 对齐 → 写入。

架构约束：本模块不依赖 Neo4j Driver 或厂家 SDK——
- 存储通过 GraphWriter 协议注入（infrastructure.neo4j.Neo4jRepository 结构化满足）；
- 模型通过 ChatModel / EmbeddingModel 最小协议注入。

状态流转：抽取产出 candidate → 结构规则降级/拒绝 → 置信度路由出
accepted / uncertain（rejected 不入图）→ 写入发布图。
"""

import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

from algorithm.common.enums import (
    AssertionMode,
    DiscourseMode,
    FactStatus,
    NodeKind,
    RelationType,
    WorkStatus,
)
from algorithm.common.exceptions import ConfigurationError
from algorithm.common.models import Edge, EvidenceSpan, Node, ParsedDocument
from algorithm.construction.document_parsing import build_paragraph_spans, parse_document
from algorithm.construction.entity_alignment import align
from algorithm.construction.extraction import (
    ExtractionCache,
    extract_chunks,
    route_extractors,
)
from algorithm.construction.graph_validation import score_and_route, validate_candidates
from algorithm.common.language import detect_language
from algorithm.construction.profiling import DocumentProfile, profile_document
from algorithm.construction.text_chunking import chunk_chapter
from infrastructure.llm.base import ChatModel, EmbeddingModel

_EMBED_BATCH = 32
_KNOWN_ENTITY_KINDS = {NodeKind.PERSON, NodeKind.ORGANIZATION, NodeKind.PLACE}


class GraphWriter(Protocol):
    """算法层声明的最小存储协议，由 infrastructure 实现。"""

    def ensure_schema(self, embedding_dim: int = 1024) -> None: ...

    def delete_work(self, work_id: str) -> None: ...

    def upsert_evidence_spans(self, work_id: str, spans: list[EvidenceSpan]) -> int: ...

    def upsert_nodes(self, work_id: str, nodes: list[Node]) -> int: ...

    def upsert_edges(self, work_id: str, edges: list[Edge]) -> int: ...

    def set_node_embeddings(self, items: list[tuple[str, list[float]]]) -> int: ...


@dataclass
class BuildReport:
    work_id: str
    work_status: str
    title: str = ""
    chapters: int = 0
    chunks: int = 0
    spans: int = 0
    extracted_nodes: int = 0
    extracted_edges: int = 0
    cache_hits: int = 0
    failed_chunks: dict[str, str] = field(default_factory=dict)  # chunk_id -> 失败原因
    violations_by_rule: dict[str, int] = field(default_factory=dict)
    merge_groups: int = 0
    merge_candidates: int = 0
    alias_conflicts: int = 0
    node_status: dict[str, int] = field(default_factory=dict)
    edge_status: dict[str, int] = field(default_factory=dict)
    embedded_nodes: int = 0
    embedded_spans: int = 0
    profile: dict | None = None  # 自动画像结果（form/domain/modes/confidence），手动指定时为 None
    stage_seconds: dict[str, float] = field(default_factory=dict)


def _structure_graph(
    work_id: str,
    doc: ParsedDocument,
    work_status: WorkStatus,
    profile: DocumentProfile | None = None,
):
    """Work/Chapter 结构节点与 HAS_CHAPTER 边（SYSTEM_DERIVED，不经候选校验）。"""
    work_attributes = {
        "work_status": work_status.value,
        "author": doc.author,
        "source_format": doc.source_format,
    }
    if profile is not None:
        work_attributes.update(profile.to_attributes())
    work_node = Node(
        id=work_id,
        kind=NodeKind.WORK,
        canonical_name=doc.title,
        attributes=work_attributes,
        confidence=1.0,
        assertion_mode=AssertionMode.SYSTEM_DERIVED,
        status=FactStatus.ACCEPTED,
    )
    chapter_nodes: list[Node] = []
    structure_edges: list[Edge] = []
    for chapter in doc.body_chapters():
        chapter_nodes.append(
            Node(
                id=chapter.id,
                kind=NodeKind.CHAPTER,
                canonical_name=chapter.title,
                attributes={"index": chapter.index, "source": chapter.source},
                confidence=1.0,
                assertion_mode=AssertionMode.SYSTEM_DERIVED,
                status=FactStatus.ACCEPTED,
            )
        )
        structure_edges.append(
            Edge(
                id=f"struct_{chapter.id}",
                source_id=work_id,
                target_id=chapter.id,
                canonical_relation=RelationType.HAS_CHAPTER,
                confidence=1.0,
                assertion_mode=AssertionMode.SYSTEM_DERIVED,
                status=FactStatus.ACCEPTED,
            )
        )
    return [work_node, *chapter_nodes], structure_edges


async def _embed_entities(
    embedder: EmbeddingModel, nodes: list[Node]
) -> list[tuple[str, list[float]]]:
    """实体节点 embedding：名称 + 别名 + 描述。"""
    entities = [n for n in nodes if n.kind not in (NodeKind.WORK, NodeKind.CHAPTER)]
    items: list[tuple[str, list[float]]] = []
    for i in range(0, len(entities), _EMBED_BATCH):
        batch = entities[i : i + _EMBED_BATCH]
        texts = [
            " ".join(filter(None, [n.canonical_name, *n.aliases, n.description or ""]))
            for n in batch
        ]
        vectors = await embedder.embed(texts)
        items.extend((n.id, v) for n, v in zip(batch, vectors))
    return items


async def _embed_spans(
    embedder: EmbeddingModel, spans: list[EvidenceSpan]
) -> list[tuple[str, list[float]]]:
    """证据 span embedding（正文文本），P1.2 span 级混合检索的召回底座。"""
    items: list[tuple[str, list[float]]] = []
    for i in range(0, len(spans), _EMBED_BATCH):
        batch = spans[i : i + _EMBED_BATCH]
        vectors = await embedder.embed([s.evidence_text for s in batch])
        items.extend((s.id, v) for s, v in zip(batch, vectors))
    return items


async def build_graph(
    *,
    path: str | Path,
    work_id: str,
    work_status: WorkStatus | None,
    discourse_modes: list[DiscourseMode] | None,
    chat: ChatModel,
    writer: GraphWriter,
    embedder: EmbeddingModel | None = None,
    cache: ExtractionCache | None = None,
    embedding_dim: int = 1024,
    concurrency: int = 16,
    max_chunks: int | None = None,
) -> BuildReport:
    # 构图前置门：work_status 必须显式确认（白皮书 §1.4）
    if work_status is None:
        raise ConfigurationError("构图前必须显式确认 work_status（COMPLETED 或 SERIALIZED）")
    if work_status == WorkStatus.SERIALIZED:
        raise NotImplementedError("SERIALIZED 增量构图在 P1+ 实现，P0 仅支持 COMPLETED")

    report = BuildReport(work_id=work_id, work_status=work_status.value)
    timer = time.monotonic()

    # 1) 解析与证据定位
    doc = parse_document(path, work_id)
    body = doc.body_chapters()
    spans_by_id: dict[str, EvidenceSpan] = {}
    for chapter in body:
        for span in build_paragraph_spans(chapter):
            spans_by_id[span.id] = span
    report.title, report.chapters, report.spans = doc.title, len(body), len(spans_by_id)
    report.stage_seconds["parse"] = round(time.monotonic() - timer, 2)
    timer = time.monotonic()

    # 1.5) 三轴画像（核心规格 §4.2 节点 B）：未手动指定话语模式时自动推断
    profile: DocumentProfile | None = None
    if discourse_modes is None:
        profile = await profile_document(chat, doc)
        discourse_modes = profile.discourse_modes
        report.profile = profile.to_attributes()
        report.stage_seconds["profile"] = round(time.monotonic() - timer, 2)
        timer = time.monotonic()

    # 2) 分块
    chunks_by_chapter = {c.id: chunk_chapter(c) for c in body}
    if max_chunks is not None:
        remaining = max_chunks
        for chapter_id, chapter_chunks in chunks_by_chapter.items():
            chunks_by_chapter[chapter_id] = chapter_chunks[: max(0, remaining)]
            remaining -= len(chunks_by_chapter[chapter_id])
    report.chunks = sum(len(v) for v in chunks_by_chapter.values())
    report.stage_seconds["chunk"] = round(time.monotonic() - timer, 2)
    timer = time.monotonic()

    # 3) 抽取：章节内并行，章节间顺序推进并累积已知实体词典（白皮书 §6.6）
    # 文档主语言 → 路由抽取器语言槽（zh 保持原行为；en 走英文提示，消除输出漂移）
    language = detect_language(" ".join(p.text for c in body[:3] for p in c.paragraphs[:5]))
    report.profile = {**(getattr(report, "profile", None) or {}), "language": language}
    specs = route_extractors(discourse_modes)
    raw_nodes: list[Node] = []
    raw_edges: list[Edge] = []
    known_names: Counter[str] = Counter()
    for chapter in body:
        chapter_chunks = chunks_by_chapter.get(chapter.id, [])
        if not chapter_chunks:
            continue
        known = [name for name, _count in known_names.most_common(50)]
        results = await extract_chunks(
            chat,
            chapter_chunks,
            specs,
            spans_by_id,
            known_entities=known,
            cache=cache,
            concurrency=concurrency,
            language=language,
        )
        for result in results:
            if result.error is not None:
                report.failed_chunks[result.chunk_id] = result.error
                continue
            raw_nodes.extend(result.nodes)
            raw_edges.extend(result.edges)
            report.cache_hits += int(result.from_cache)
            for node in result.nodes:
                if node.kind in _KNOWN_ENTITY_KINDS:
                    known_names[node.canonical_name] += 1
    report.extracted_nodes, report.extracted_edges = len(raw_nodes), len(raw_edges)
    report.stage_seconds["extract"] = round(time.monotonic() - timer, 2)
    timer = time.monotonic()

    # 4) 结构校验 → 5) 实体对齐 → 6) 置信度路由
    nodes, edges, report1 = validate_candidates(raw_nodes, raw_edges, spans_by_id)
    aligned = align(work_id, nodes, edges)
    final_nodes, final_edges, report2 = score_and_route(
        aligned.nodes, aligned.edges, spans_by_id
    )
    for violation in [*report1.violations, *report2.violations]:
        report.violations_by_rule[violation.rule] = (
            report.violations_by_rule.get(violation.rule, 0) + 1
        )
    report.merge_groups = len(aligned.merge_groups)
    report.merge_candidates = len(aligned.merge_candidates)
    report.alias_conflicts = len(aligned.alias_conflicts)
    report.node_status = dict(Counter(n.status.value for n in final_nodes))
    report.edge_status = dict(Counter(e.status.value for e in final_edges))
    report.stage_seconds["validate_align"] = round(time.monotonic() - timer, 2)
    timer = time.monotonic()

    # 7) 写入发布图（全量重建语义：先清后写，实体 id 确定性保证幂等）
    structure_nodes, structure_edges = _structure_graph(work_id, doc, work_status, profile)
    writer.ensure_schema(embedding_dim=embedding_dim)
    writer.delete_work(work_id)
    writer.upsert_evidence_spans(work_id, list(spans_by_id.values()))
    writer.upsert_nodes(work_id, structure_nodes)
    writer.upsert_edges(work_id, structure_edges)
    writer.upsert_nodes(work_id, final_nodes)
    writer.upsert_edges(work_id, final_edges)
    report.stage_seconds["write"] = round(time.monotonic() - timer, 2)
    timer = time.monotonic()

    # 8) 实体与证据 span embedding 写入向量索引
    if embedder is not None:
        if final_nodes:
            items = await _embed_entities(embedder, final_nodes)
            report.embedded_nodes = writer.set_node_embeddings(items)
        if spans_by_id:
            span_items = await _embed_spans(embedder, list(spans_by_id.values()))
            report.embedded_spans = writer.set_node_embeddings(span_items)
        report.stage_seconds["embed"] = round(time.monotonic() - timer, 2)

    return report
