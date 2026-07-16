"""连载增量构图（P2.1，白皮书 §4.2）：按 release 喂入新章节，增量并入既有图谱。

与完结版（`pipeline.build_graph`）的关系——**完结版路径零改动**：
- 复用同一批无状态纯函数（解析/分块/抽取/校验/对齐/路由），不调用 build_graph 主体；
- 不 `delete_work`，仅增量 upsert；
- 节点 id 确定性（`{work_id}_{kind}_hash(规范名)`），同名实体跨 release 自动同 id；
  因 upsert 的 `SET +=` 会覆盖，故本模块**先把新证据并入既有节点**再 upsert（并 spans/别名/
  support、保留最早 release_id），保证累积而非覆盖；
- 边按 `(source, relation, target)` 去重，撞既有则并 spans、保留既有边 id 与最早 release_id。

事实生命周期（CONFIRM/CONTRADICT/SUPERSEDE）的完整流转见 P2.1c；本模块先做累积合并 +
release 打标 + 跨 release 去重（exact 身份），矛盾/修正裁决随后接入。
"""

import asyncio
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

from pydantic import BaseModel, Field

from algorithm.common.enums import (
    AssertionMode,
    DiscourseMode,
    FactStatus,
    NodeKind,
    RelationType,
    WorkStatus,
)
from algorithm.common.models import Edge, EvidenceSpan, Node
from algorithm.construction.document_parsing import build_paragraph_spans, parse_document
from algorithm.construction.entity_alignment import align
from algorithm.construction.extraction import ExtractionCache, extract_chunks, route_extractors
from algorithm.construction.graph_validation import score_and_route, validate_candidates
from algorithm.construction.pipeline import (
    GraphWriter,
    _embed_entities,
    _embed_spans,
    _structure_graph,
)
from algorithm.construction.profiling import profile_document
from algorithm.construction.text_chunking import chunk_chapter
from infrastructure.llm.base import ChatModel, EmbeddingModel, Message


class GraphReaderForRelease(Protocol):
    def get_entity_nodes(self, work_id: str) -> list[Node]: ...
    def get_entity_edges(self, work_id: str) -> list[Edge]: ...
    def get_release_nodes(self, work_id: str) -> list[Node]: ...
    def get_evidence_spans(self, span_ids: list[str]) -> list[EvidenceSpan]: ...


@dataclass
class ReleaseReport:
    work_id: str
    release_id: str
    chapters: list[str] = field(default_factory=list)
    new_chunks: int = 0
    cache_hits: int = 0
    extracted_nodes: int = 0
    extracted_edges: int = 0
    merged_into_existing_nodes: int = 0  # 既有实体获得新证据（跨 release 归一）
    new_nodes: int = 0
    merged_into_existing_edges: int = 0
    new_edges: int = 0
    confirmed_nodes: int = 0
    confirmed_edges: int = 0
    contradicted_edges: int = 0
    superseded_edges: int = 0
    lifecycle_adjudications: int = 0
    lifecycle_coexist: int = 0
    lifecycle_uncertain: int = 0
    lifecycle_suggested_supersede: int = 0
    lifecycle_suggested_contradict: int = 0
    release_ordinal: int | None = None
    parent_release_id: str | None = None
    node_status: dict = field(default_factory=dict)
    failed_chunks: dict = field(default_factory=dict)
    stage_seconds: dict = field(default_factory=dict)


_FUNCTIONAL_RELATIONS = {
    RelationType.LOCATED_IN,
    RelationType.PART_OF,
    RelationType.IS_A,
    RelationType.INSTANCE_OF,
}

_LIFECYCLE_MARKERS = (
    "迁往", "搬到", "搬进", "移居", "迁居", "迁到", "离开", "离去", "离任",
    "返回", "回到", "住进", "定居", "改为", "改成", "变成", "成为", "不再",
    "取代", "代替", "接替", "继任", "改名", "更名", "修订", "纠正", "推翻",
    "instead", "replaced", "became", "moved to", "no longer",
)


class LifecycleDecisionOut(BaseModel):
    decision: str = Field(
        description="supersede / coexist / contradict / uncertain"
    )
    confidence: float = Field(ge=0.0, le=1.0)
    rationale_code: str = Field(
        description="state_change / replacement / different_granularity / coexist / insufficient_evidence / ambiguous"
    )
    reason: str = Field(description="一句话说明，必须基于给定证据")


@dataclass
class LifecycleDecision:
    old_edge_id: str
    decision: str
    confidence: float
    rationale_code: str
    reason: str


def _edge_key(e: Edge) -> tuple:
    return (e.source_id, e.canonical_relation.value, e.target_id)


def _union(a: list[str], b: list[str]) -> list[str]:
    return list(dict.fromkeys([*a, *b]))


def _support_count(item: Node | Edge) -> int:
    return int(item.attributes.get("support_count", 1) or 1)


def _confirm_status(existing_status: FactStatus, support: int) -> FactStatus:
    if existing_status == FactStatus.UNCERTAIN and support >= 2:
        return FactStatus.ACCEPTED
    return existing_status


def _merge_node(new: Node, existing: Node, release_id: str) -> Node:
    """把新 release 的同 id 节点并入既有：累积 spans/别名/support，保留最早 release_id。"""
    support = _support_count(existing) + _support_count(new)
    status = _confirm_status(existing.status, support)
    attributes = {**existing.attributes, **new.attributes, "support_count": support}
    if status != existing.status:
        attributes.update({"confirmed_by_release": release_id, "confirmed_support_count": support})
    return existing.model_copy(
        update={
            "source_spans": _union(existing.source_spans, new.source_spans),
            "aliases": _union(existing.aliases, new.aliases),
            "description": existing.description or new.description,
            "confidence": max(existing.confidence, new.confidence),
            "status": status,
            "release_id": existing.release_id or release_id,  # 保留引入期
            "attributes": attributes,
        }
    )


def _merge_edge(new: Edge, existing: Edge, release_id: str) -> Edge:
    support = _support_count(existing) + _support_count(new)
    status = _confirm_status(existing.status, support)
    attributes = {**existing.attributes, **new.attributes, "support_count": support}
    attributes["valid_from"] = (
        existing.attributes.get("valid_from") or existing.release_id or release_id
    )
    if status != existing.status:
        attributes.update({"confirmed_by_release": release_id, "confirmed_support_count": support})
    return existing.model_copy(
        update={
            "source_spans": _union(existing.source_spans, new.source_spans),
            "confidence": max(existing.confidence, new.confidence),
            "status": status,
            "release_id": existing.release_id or release_id,
            "attributes": attributes,
        }
    )


def _is_active_for_conflict(edge: Edge) -> bool:
    return edge.status not in {
        FactStatus.REJECTED,
        FactStatus.SUPERSEDED,
        FactStatus.CONTRADICTED,
    }


def _has_lifecycle_marker(edge: Edge, spans_by_id: dict[str, EvidenceSpan]) -> bool:
    # 只信抽取出的关系谓词，不扫整段证据。长段落里常有“成为/不再”等词，
    # 与当前关系无关，若据此 supersede 会在叙事文本中误杀共存地点/身份。
    surface = edge.surface_relation or ""
    return any(marker in surface for marker in _LIFECYCLE_MARKERS)


def _edge_evidence(edge: Edge, spans_by_id: dict[str, EvidenceSpan], limit: int = 3) -> list[str]:
    out = []
    for sid in edge.source_spans:
        span = spans_by_id.get(sid)
        if span is not None:
            out.append(span.evidence_text)
        if len(out) >= limit:
            break
    return out


def _node_name(nodes_by_id: dict[str, Node], node_id: str) -> str:
    node = nodes_by_id.get(node_id)
    return node.canonical_name if node is not None else node_id


def _fallback_lifecycle_decision(old: Edge, new: Edge) -> LifecycleDecision:
    if _has_lifecycle_marker(new, {}):
        if new.status == FactStatus.ACCEPTED:
            decision, confidence, code = "supersede", 0.72, "state_change"
        elif new.status == FactStatus.UNCERTAIN:
            decision, confidence, code = "contradict", 0.60, "ambiguous"
        else:
            decision, confidence, code = "uncertain", 0.0, "insufficient_evidence"
    else:
        decision, confidence, code = "coexist", 0.65, "different_granularity"
    return LifecycleDecision(
        old_edge_id=old.id,
        decision=decision,
        confidence=confidence,
        rationale_code=code,
        reason="fallback heuristic",
    )


def _lifecycle_messages(
    *,
    old: Edge,
    new: Edge,
    nodes_by_id: dict[str, Node],
    old_spans: dict[str, EvidenceSpan],
    new_spans: dict[str, EvidenceSpan],
    release_id: str,
) -> list[Message]:
    old_evidence = _edge_evidence(old, old_spans)
    new_evidence = _edge_evidence(new, new_spans)
    old_source = _node_name(nodes_by_id, old.source_id)
    old_target = _node_name(nodes_by_id, old.target_id)
    new_source = _node_name(nodes_by_id, new.source_id)
    new_target = _node_name(nodes_by_id, new.target_id)
    system = (
        "你是连载知识图谱的事实生命周期裁决员。"
        "判断后续 release 的新事实是否让旧事实失效。"
        "只依据给定证据，不臆造。"
        "重要：不同粒度的地点/身份/分类通常可以共存，例如城市与房间、组织与部门、职业与身份；"
        "只有证据明确表达迁移、离开、接替、取代、改名、修订、否定或状态改变时，才判 supersede。"
        "若新旧事实可以同时为真，判 coexist。若互相冲突但证据不足以确认替代，判 contradict 或 uncertain。"
    )
    user = (
        f"当前 release：{release_id}\n"
        f"关系类型：{new.canonical_relation.value}\n\n"
        f"旧事实（较早 release）：{old_source} -{old.canonical_relation.value}-> {old_target}\n"
        f"旧事实谓词：{old.surface_relation or old.canonical_relation.value}\n"
        "旧事实证据：\n"
        + "\n".join(f"- {t}" for t in old_evidence[:3])
        + "\n\n"
        f"新事实（当前 release）：{new_source} -{new.canonical_relation.value}-> {new_target}\n"
        f"新事实谓词：{new.surface_relation or new.canonical_relation.value}\n"
        "新事实证据：\n"
        + "\n".join(f"- {t}" for t in new_evidence[:3])
        + "\n\n"
        "请选择 decision：\n"
        "- supersede：新事实明确替代/修正旧事实，旧事实从当前 release 失效\n"
        "- coexist：新旧事实可共存（不同粒度、不同语境、不同时间但未否定旧事实）\n"
        "- contradict：新旧事实冲突，但不能确认替代关系\n"
        "- uncertain：证据不足\n"
        "返回 JSON。"
    )
    return [Message(role="system", content=system), Message(role="user", content=user)]


async def _adjudicate_lifecycle_pair(
    *,
    chat: ChatModel,
    old: Edge,
    new: Edge,
    nodes_by_id: dict[str, Node],
    old_spans: dict[str, EvidenceSpan],
    new_spans: dict[str, EvidenceSpan],
    release_id: str,
) -> LifecycleDecision:
    try:
        resp = await chat.generate(
            _lifecycle_messages(
                old=old,
                new=new,
                nodes_by_id=nodes_by_id,
                old_spans=old_spans,
                new_spans=new_spans,
                release_id=release_id,
            ),
            response_schema=LifecycleDecisionOut,
            temperature=0.1,
            max_tokens=1024,
        )
        out: LifecycleDecisionOut = resp.parsed
        decision = out.decision.strip().lower()
        if decision not in {"supersede", "coexist", "contradict", "uncertain"}:
            decision = "uncertain"
        return LifecycleDecision(
            old_edge_id=old.id,
            decision=decision,
            confidence=out.confidence,
            rationale_code=out.rationale_code,
            reason=out.reason,
        )
    except Exception:
        return _fallback_lifecycle_decision(old, new)


async def _adjudicate_lifecycle_conflicts(
    *,
    chat: ChatModel,
    conflicts: list[Edge],
    new: Edge,
    nodes_by_id: dict[str, Node],
    old_spans: dict[str, EvidenceSpan],
    new_spans: dict[str, EvidenceSpan],
    release_id: str,
) -> list[LifecycleDecision]:
    return list(await asyncio.gather(*(
        _adjudicate_lifecycle_pair(
            chat=chat,
            old=old,
            new=new,
            nodes_by_id=nodes_by_id,
            old_spans=old_spans,
            new_spans=new_spans,
            release_id=release_id,
        )
        for old in conflicts
    )))


def _new_edge_with_lifecycle(edge: Edge, release_id: str) -> Edge:
    attributes = {**edge.attributes, "valid_from": edge.attributes.get("valid_from") or release_id}
    return edge.model_copy(update={"release_id": release_id, "attributes": attributes})


def _supersede_edge(old: Edge, new: Edge, release_id: str) -> Edge:
    attributes = {
        **old.attributes,
        "valid_until": release_id,
        "superseded_at": release_id,
        "superseded_by": new.id,
    }
    attributes.setdefault("valid_from", old.release_id or old.attributes.get("valid_from"))
    return old.model_copy(update={"status": FactStatus.SUPERSEDED, "attributes": attributes})


def _mark_contradicted(edge: Edge, conflicts: list[Edge], release_id: str) -> Edge:
    attributes = {
        **edge.attributes,
        "conflict_at": release_id,
        "contradicts": [e.id for e in conflicts],
    }
    return edge.model_copy(update={"status": FactStatus.CONTRADICTED, "attributes": attributes})


def _release_node_id(work_id: str, release_id: str) -> str:
    safe = release_id.replace(":", "_").replace("/", "_").replace("\\", "_")
    return f"{work_id}_release_{safe}"


def _release_ordinal(release_id: str, existing_releases: list[Node]) -> int:
    for node in existing_releases:
        if (node.attributes.get("release_id") or node.release_id or node.canonical_name) == release_id:
            return int(node.attributes.get("ordinal", 0) or 0) or 1
    digits = ""
    for ch in reversed(release_id):
        if ch.isdigit():
            digits = ch + digits
        elif digits:
            break
    if digits:
        return int(digits)
    ordinals = [
        int(n.attributes.get("ordinal", 0) or 0)
        for n in existing_releases
        if n.attributes.get("ordinal") is not None
    ]
    return (max(ordinals) if ordinals else 0) + 1


def _release_structure(
    *,
    work_id: str,
    release_id: str,
    release_chapters,
    existing_releases: list[Node],
) -> tuple[Node, list[Edge], int, str | None]:
    ordinal = _release_ordinal(release_id, existing_releases)
    release_node = Node(
        id=_release_node_id(work_id, release_id),
        kind=NodeKind.RELEASE,
        canonical_name=release_id,
        attributes={
            "release_id": release_id,
            "ordinal": ordinal,
            "chapter_ids": [c.id for c in release_chapters],
            "chapter_indices": [c.index for c in release_chapters],
        },
        confidence=1.0,
        assertion_mode=AssertionMode.SYSTEM_DERIVED,
        status=FactStatus.ACCEPTED,
        release_id=release_id,
    )
    edges = [
        Edge(
            id=f"struct_{work_id}_has_release_{release_id}",
            source_id=work_id,
            target_id=release_node.id,
            canonical_relation=RelationType.HAS_RELEASE,
            confidence=1.0,
            assertion_mode=AssertionMode.SYSTEM_DERIVED,
            status=FactStatus.ACCEPTED,
            release_id=release_id,
        )
    ]
    parent = max(
        (n for n in existing_releases if int(n.attributes.get("ordinal", 0) or 0) < ordinal),
        key=lambda n: int(n.attributes.get("ordinal", 0) or 0),
        default=None,
    )
    parent_release_id = None
    if parent is not None:
        parent_release_id = parent.attributes.get("release_id") or parent.release_id or parent.canonical_name
        edges.append(
            Edge(
                id=f"struct_{release_node.id}_parent_{parent.id}",
                source_id=release_node.id,
                target_id=parent.id,
                canonical_relation=RelationType.PARENT_RELEASE,
                confidence=1.0,
                assertion_mode=AssertionMode.SYSTEM_DERIVED,
                status=FactStatus.ACCEPTED,
                release_id=release_id,
            )
        )
    return release_node, edges, ordinal, parent_release_id


async def build_release(
    *,
    path: str | Path,
    work_id: str,
    release_id: str,
    chapter_indices: list[int],
    chat: ChatModel,
    writer: GraphWriter,
    reader: GraphReaderForRelease,
    discourse_modes: list[DiscourseMode] | None = None,
    embedder: EmbeddingModel | None = None,
    cache: ExtractionCache | None = None,
    embedding_dim: int = 1024,
    concurrency: int = 16,
) -> ReleaseReport:
    """喂入一期（chapter_indices 指定本期正文章节下标）增量构图。

    work_status 固定 SERIALIZED；不 delete_work。首期建 Work 节点，后续期补 Chapter。
    """
    report = ReleaseReport(work_id=work_id, release_id=release_id)
    timer = time.monotonic()

    # 1) 解析全书（确定性）→ 取本期章节
    doc = parse_document(path, work_id)
    body = doc.body_chapters()
    release_chapters = [body[i] for i in chapter_indices if 0 <= i < len(body)]
    report.chapters = [c.id for c in release_chapters]
    spans_by_id: dict[str, EvidenceSpan] = {}
    for chapter in release_chapters:
        for span in build_paragraph_spans(chapter):
            spans_by_id[span.id] = span.model_copy(update={"release_id": release_id})  # 本期 span 打标
    report.stage_seconds["parse"] = round(time.monotonic() - timer, 2)
    timer = time.monotonic()

    # 1.5) 话语模式：未指定则自动画像（连载各期模式一般一致）
    if discourse_modes is None:
        profile = await profile_document(chat, doc)
        discourse_modes = profile.discourse_modes

    # 2) 分块本期章节
    chunks = [c for chapter in release_chapters for c in chunk_chapter(chapter)]
    report.new_chunks = len(chunks)
    report.stage_seconds["chunk"] = round(time.monotonic() - timer, 2)
    timer = time.monotonic()

    # 3) 抽取（缓存复用——已构建过的章节命中缓存，零重抽）
    specs = route_extractors(discourse_modes)
    results = await extract_chunks(chat, chunks, specs, spans_by_id, cache=cache, concurrency=concurrency)
    raw_nodes: list[Node] = []
    raw_edges: list[Edge] = []
    for r in results:
        if r.error is not None:
            report.failed_chunks[r.chunk_id] = r.error
            continue
        raw_nodes.extend(r.nodes)
        raw_edges.extend(r.edges)
        report.cache_hits += int(r.from_cache)
    report.extracted_nodes, report.extracted_edges = len(raw_nodes), len(raw_edges)
    report.stage_seconds["extract"] = round(time.monotonic() - timer, 2)
    timer = time.monotonic()

    # 4) 本期内校验 → 对齐 → 路由（与完结版同一批纯函数；existing 无关，行为不变）
    nodes, edges, _r1 = validate_candidates(raw_nodes, raw_edges, spans_by_id)
    aligned = align(work_id, nodes, edges)
    final_nodes, final_edges, _r2 = score_and_route(aligned.nodes, aligned.edges, spans_by_id)

    # 5) 跨 release 增量合并（确定性 id 节点 / (源,关系,目标) 边）
    existing_nodes = {n.id: n for n in reader.get_entity_nodes(work_id)}
    existing_edges = reader.get_entity_edges(work_id)
    existing_edge_keys = {_edge_key(e): e for e in existing_edges}
    old_span_ids = sorted({sid for e in existing_edges for sid in e.source_spans})
    old_spans_by_id = {s.id: s for s in reader.get_evidence_spans(old_span_ids)}
    existing_functional: dict[tuple[str, RelationType], list[Edge]] = {}
    for e in existing_edges:
        if e.canonical_relation in _FUNCTIONAL_RELATIONS and _is_active_for_conflict(e):
            existing_functional.setdefault((e.source_id, e.canonical_relation), []).append(e)
    nodes_by_id = {**existing_nodes, **{n.id: n for n in final_nodes}}

    merged_nodes: list[Node] = []
    for n in final_nodes:
        if n.id in existing_nodes:
            merged = _merge_node(n, existing_nodes[n.id], release_id)
            if existing_nodes[n.id].status == FactStatus.UNCERTAIN and merged.status == FactStatus.ACCEPTED:
                report.confirmed_nodes += 1
            merged_nodes.append(merged)
            report.merged_into_existing_nodes += 1
        else:
            merged_nodes.append(n.model_copy(update={"release_id": release_id}))
            report.new_nodes += 1

    merged_edges: list[Edge] = []
    superseded_updates: dict[str, Edge] = {}
    for e in final_edges:
        e = _new_edge_with_lifecycle(e, release_id)
        key = _edge_key(e)
        if key in existing_edge_keys:
            merged = _merge_edge(e, existing_edge_keys[key], release_id)
            if existing_edge_keys[key].status == FactStatus.UNCERTAIN and merged.status == FactStatus.ACCEPTED:
                report.confirmed_edges += 1
            merged_edges.append(merged)
            report.merged_into_existing_edges += 1
        else:
            conflicts = [
                old
                for old in existing_functional.get((e.source_id, e.canonical_relation), [])
                if old.target_id != e.target_id
            ]
            if conflicts and e.canonical_relation in _FUNCTIONAL_RELATIONS:
                decisions = await _adjudicate_lifecycle_conflicts(
                    chat=chat,
                    conflicts=conflicts,
                    new=e,
                    nodes_by_id=nodes_by_id,
                    old_spans=old_spans_by_id,
                    new_spans=spans_by_id,
                    release_id=release_id,
                )
                report.lifecycle_adjudications += len(decisions)
                report.lifecycle_suggested_supersede += sum(
                    1 for d in decisions if d.decision == "supersede"
                )
                report.lifecycle_suggested_contradict += sum(
                    1 for d in decisions if d.decision == "contradict"
                )
                supersede_ids = [
                    d.old_edge_id
                    for d in decisions
                    if d.decision == "supersede" and d.confidence >= 0.80 and e.status == FactStatus.ACCEPTED
                ]
                contradict_ids = [
                    d.old_edge_id
                    for d in decisions
                    if d.decision == "contradict" and d.confidence >= 0.65
                ]
                report.lifecycle_coexist += sum(1 for d in decisions if d.decision == "coexist")
                report.lifecycle_uncertain += sum(1 for d in decisions if d.decision == "uncertain")
                if supersede_ids:
                    conflicts_by_id = {old.id: old for old in conflicts}
                    for old_id in supersede_ids:
                        superseded_updates[old_id] = _supersede_edge(conflicts_by_id[old_id], e, release_id)
                    e = e.model_copy(
                        update={
                            "attributes": {
                                **e.attributes,
                                "supersedes": supersede_ids,
                                "lifecycle_decisions": [d.__dict__ for d in decisions],
                            }
                        }
                    )
                    report.superseded_edges += len(supersede_ids)
                elif contradict_ids:
                    conflicts_by_id = {old.id: old for old in conflicts}
                    e = _mark_contradicted(
                        e,
                        [conflicts_by_id[old_id] for old_id in contradict_ids],
                        release_id,
                    ).model_copy(
                        update={
                            "attributes": {
                                **e.attributes,
                                "conflict_at": release_id,
                                "contradicts": contradict_ids,
                                "lifecycle_decisions": [d.__dict__ for d in decisions],
                            }
                        }
                    )
                    report.contradicted_edges += 1
                else:
                    e = e.model_copy(
                        update={
                            "attributes": {
                                **e.attributes,
                                "lifecycle_decisions": [d.__dict__ for d in decisions],
                            }
                        }
                    )
            merged_edges.append(e)
            report.new_edges += 1
    merged_edges.extend(superseded_updates.values())

    report.node_status = dict(Counter(n.status.value for n in merged_nodes))
    report.stage_seconds["validate_align_merge"] = round(time.monotonic() - timer, 2)
    timer = time.monotonic()

    # 6) 增量写入（**不 delete_work**）：本期 span + 结构（Work/本期 Chapter）+ 合并后实体/边
    structure_nodes, structure_edges = _structure_graph(work_id, doc, WorkStatus.SERIALIZED)
    release_node, release_edges, release_ordinal, parent_release_id = _release_structure(
        work_id=work_id,
        release_id=release_id,
        release_chapters=release_chapters,
        existing_releases=reader.get_release_nodes(work_id),
    )
    report.release_ordinal = release_ordinal
    report.parent_release_id = parent_release_id
    release_chapter_ids = set(report.chapters)
    structure_nodes = [
        n for n in structure_nodes
        if n.kind == NodeKind.WORK or n.id in release_chapter_ids
    ]
    structure_edges = [e for e in structure_edges if e.target_id in release_chapter_ids]
    structure_nodes.append(release_node)
    structure_edges.extend(release_edges)

    writer.ensure_schema(embedding_dim=embedding_dim)
    writer.upsert_evidence_spans(work_id, list(spans_by_id.values()))
    writer.upsert_nodes(work_id, structure_nodes)
    writer.upsert_edges(work_id, structure_edges)
    writer.upsert_nodes(work_id, merged_nodes)
    writer.upsert_edges(work_id, merged_edges)
    report.stage_seconds["write"] = round(time.monotonic() - timer, 2)
    timer = time.monotonic()

    # 7) embedding：合并后实体 + 本期 span
    if embedder is not None:
        if merged_nodes:
            writer.set_node_embeddings(await _embed_entities(embedder, merged_nodes))
        if spans_by_id:
            writer.set_node_embeddings(await _embed_spans(embedder, list(spans_by_id.values())))
        report.stage_seconds["embed"] = round(time.monotonic() - timer, 2)

    return report
