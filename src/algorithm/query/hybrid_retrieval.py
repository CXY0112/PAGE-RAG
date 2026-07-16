"""混合检索（P1.2-①）：原文 passage 召回地板 + 图谱邻域证据，Weighted RRF 融合。

设计依据（开发计划 2026-06-16 决策）：
- 图谱是源文本的有损投影，未 reify 的事实 span 图谱遍历够不到 → 召回会塌。
- 因此 passage 直检（全文 BM25 + 向量）作为**无条件在线的召回地板**，
  图谱邻域 span 作为**加法增量**叠加；两路用 Weighted RRF 融合。
- 仅当地板与图谱都为空时才无证据可回。

证据来源（provenance）记入 GroundedEvidence.sources，供证据包追溯与后续路由分析。
"""

from typing import Protocol

from algorithm.common.models import EvidenceSpan
from algorithm.common.scoring import weighted_rrf
from algorithm.query.entity_linking import sanitize_fulltext_query
from algorithm.query.evidence_grounding import GroundedEvidence, SpanReader
from algorithm.query.local_search import Subgraph
from infrastructure.llm.base import EmbeddingModel, Reranker

# 地板融合权重：全文对精确名/数字打分高，向量补语义改写，图谱邻域 span 高精确（命中即强相关）。
# 注意 path 不在此竞争——P1.2-③ 实测高权重注入会挤掉地板，P1.2-④ 改为加法配额（见下）。
_RRF_WEIGHTS = {"passage_fulltext": 1.0, "passage_vector": 0.8, "graph": 1.0}


class SpanSearcher(Protocol):
    def fulltext_search_spans(
        self, query: str, work_id: str, limit: int = 10, release_ids: list[str] | None = None,
        visible_until_chapter: str | None = None,
    ) -> list[dict]: ...

    def vector_search_spans(
        self, vector: list[float], work_id: str, limit: int = 10, release_ids: list[str] | None = None,
        visible_until_chapter: str | None = None,
    ) -> list[dict]: ...


def _graph_span_order(subgraph: Subgraph) -> tuple[list[str], dict[str, list[str]]]:
    """图谱邻域 span 排序（边证据优先按置信度，再节点）+ 每个 span 的人类可读关联标签。"""
    ordered: list[str] = []
    related: dict[str, list[str]] = {}

    def add(span_id: str, label: str) -> None:
        if span_id not in related:
            related[span_id] = []
            ordered.append(span_id)
        if label and label not in related[span_id]:
            related[span_id].append(label)

    for edge in sorted(subgraph.edges, key=lambda e: -(e.get("confidence") or 0)):
        label = (
            f"{subgraph.node_name(edge['source_id'])} -{edge['relation']}-> "
            f"{subgraph.node_name(edge['target_id'])}"
        )
        for span_id in edge.get("source_spans") or []:
            add(span_id, label)
    for node in sorted(subgraph.nodes, key=lambda n: -(n.get("confidence") or 0)):
        for span_id in node.get("source_spans") or []:
            add(span_id, node.get("canonical_name", node["id"]))
    return ordered, related


def _row_to_span(row: dict) -> EvidenceSpan:
    return EvidenceSpan(
        id=row["id"], chapter_id=row["chapter_id"], paragraph_id=row.get("paragraph_id"), char_start=row["char_start"],
        char_end=row["char_end"], text_hash=row["text_hash"], evidence_text=row["evidence_text"],
        release_id=row.get("release_id"),
    )


async def hybrid_evidence(
    question: str,
    work_id: str,
    subgraph: Subgraph,
    reader: SpanReader,
    searcher: SpanSearcher,
    embedder: EmbeddingModel | None = None,
    max_spans: int = 12,
    candidate_k: int = 20,
    reranker: Reranker | None = None,
    rerank_pool: int = 30,
    path_spans: list[str] | None = None,
    path_quota: int = 3,
    disable_passage_floor: bool = False,
    as_of_releases: list[str] | None = None,
    visible_until_chapter: str | None = None,
) -> list[GroundedEvidence]:
    """passage 地板 + 图谱邻域 → RRF 融合 →（可选 reranker）→ 加法叠 path → top max_spans。

    P1.2-②：reranker 在地板候选池上按相关度重排（补根因②）。
    P1.2-④：path **不进 RRF 竞争**，改为加法配额——地板锁定 max_spans-path_quota 个，
    path 只填剩余 path_quota 个（去重），绝不挤占地板（修 P1.2-③ 的抢占式回退）。
    """
    rankings: dict[str, list[str]] = {}
    sources_by_id: dict[str, set[str]] = {}
    span_rows: dict[str, dict] = {}  # passage 命中已带正文，省一次回取

    def record(span_id: str, source: str, row: dict | None = None) -> None:
        sources_by_id.setdefault(span_id, set()).add(source)
        if row is not None and span_id not in span_rows:
            span_rows[span_id] = row

    # 1) passage 地板：全文 + 向量（消融 去增强检索 时关闭，退回纯图谱邻域检索）
    #    as_of_releases 给定时只检索可见期的 span（连载版本化/防剧透）
    if not disable_passage_floor:
        sanitized = sanitize_fulltext_query(question)
        hits = (
            searcher.fulltext_search_spans(
                sanitized, work_id, limit=candidate_k,
                release_ids=as_of_releases,
                visible_until_chapter=visible_until_chapter,
            )
            if sanitized
            else []
        )
        rankings["passage_fulltext"] = [h["id"] for h in hits]
        for h in hits:
            record(h["id"], "passage_fulltext", h)
        if embedder is not None:
            vector = (await embedder.embed([question]))[0]
            hits = searcher.vector_search_spans(
                vector, work_id, limit=candidate_k,
                release_ids=as_of_releases, visible_until_chapter=visible_until_chapter,
            )
            rankings["passage_vector"] = [h["id"] for h in hits]
            for h in hits:
                record(h["id"], "passage_vector", h)

    # 2) 图谱邻域 span（加法增量）
    graph_order, related = _graph_span_order(subgraph)
    if graph_order:
        rankings["graph"] = graph_order
        for sid in graph_order:
            record(sid, "graph")

    if not any(rankings.values()) and not path_spans:
        return []

    # 预算划分：有 path 时为其预留配额，地板锁定其余（保证地板不被挤占）
    reserve = min(path_quota, len(path_spans)) if path_spans else 0
    floor_slots = max(1, max_spans - reserve)

    # 3) 地板 Weighted RRF 融合 → 候选池（有 reranker 取更大池供重排）
    fused = weighted_rrf(rankings, weights=_RRF_WEIGHTS)
    fused_order = [sid for sid, _ in sorted(fused.items(), key=lambda kv: -kv[1])]
    floor_pool = fused_order[: (rerank_pool if reranker is not None else floor_slots)]

    async def materialize(ids: list[str]) -> list[tuple[str, EvidenceSpan]]:
        need = [sid for sid in ids if sid not in span_rows]
        got = {s.id: s for s in reader.get_evidence_spans(need)} if need else {}
        out = []
        for sid in ids:
            span = _row_to_span(span_rows[sid]) if sid in span_rows else got.get(sid)
            if span is None:  # 证据缺失不伪造
                continue
            # as-of：丢弃不可见期的 span（兜底图谱邻域引入的未来 span；passage 地板已在检索层过滤）
            if as_of_releases is not None and span.release_id not in as_of_releases:
                continue
            # 防剧透：丢弃后文章节的 span（图谱邻域/路径不带 chapter 过滤，在此兜底；passage 地板已检索层过滤）
            if visible_until_chapter is not None and span.chapter_id > visible_until_chapter:
                continue
            out.append((sid, span))
        return out

    floor_spans = await materialize(floor_pool)

    # 4) 可选 cross-encoder 重排（仅作用于地板候选），否则保持 RRF 序
    if reranker is not None and floor_spans:
        ranked = await reranker.rerank(question, [s.evidence_text for _, s in floor_spans], top_k=floor_slots)
        floor_spans = [floor_spans[r.index] for r in ranked]
    floor_spans = floor_spans[:floor_slots]

    # 5) 加法叠 path：只取地板未选中的 path span，填满预留配额（绝不挤占地板）
    chosen = {sid for sid, _ in floor_spans}
    path_extra: list[tuple[str, EvidenceSpan]] = []
    if path_spans and reserve:
        path_ids = [sid for sid in path_spans if sid not in chosen][:reserve]
        for sid in path_ids:
            record(sid, "path")
        path_extra = await materialize(path_ids)

    grounded: list[GroundedEvidence] = []
    for sid, span in [*floor_spans, *path_extra]:
        grounded.append(
            GroundedEvidence(
                citation_id=len(grounded) + 1,
                span=span,
                related=related.get(sid, [])[:5],
                sources=sorted(sources_by_id.get(sid, [])),
            )
        )
    return grounded
