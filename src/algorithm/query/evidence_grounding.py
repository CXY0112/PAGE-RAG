"""证据回取：图结果 → EvidenceSpan → 原文片段（核心规格 §4.3 步骤 5）。

排序策略：关系的证据优先（关系是最信息密集的事实），按置信度降序；
其后是节点证据。每条证据带引用编号与定位信息，供回答标注引用并跳回原文。
"""

from dataclasses import dataclass, field
from typing import Protocol

from algorithm.common.models import EvidenceSpan
from algorithm.query.local_search import Subgraph


class SpanReader(Protocol):
    def get_evidence_spans(self, span_ids: list[str]) -> list[EvidenceSpan]: ...


@dataclass
class GroundedEvidence:
    citation_id: int  # 引用编号 [n]
    span: EvidenceSpan
    related: list[str]  # 该证据支撑的实体/关系（人类可读）
    sources: list[str] = field(default_factory=list)  # 证据来源（provenance）：passage_fulltext/passage_vector/graph


def ground_evidence(
    subgraph: Subgraph,
    reader: SpanReader,
    max_spans: int = 12,
) -> list[GroundedEvidence]:
    ordered_ids: list[str] = []
    related: dict[str, list[str]] = {}

    def add(span_id: str, label: str) -> None:
        if span_id not in related:
            related[span_id] = []
            ordered_ids.append(span_id)
        if label not in related[span_id]:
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

    selected = ordered_ids[:max_spans]
    spans_by_id = {s.id: s for s in reader.get_evidence_spans(selected)}
    grounded: list[GroundedEvidence] = []
    for span_id in selected:
        span = spans_by_id.get(span_id)
        if span is None:
            continue  # 证据缺失不静默伪造，直接跳过
        grounded.append(
            GroundedEvidence(
                citation_id=len(grounded) + 1,
                span=span,
                related=related[span_id][:5],
            )
        )
    return grounded
