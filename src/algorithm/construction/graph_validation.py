"""元规则校验：类型约束、证据必需、因果升级保护、去重与阈值路由（核心规格 §6）。

管线顺序：抽取 → validate_candidates（结构规则）→ entity_alignment.align（合并）
→ score_and_route（置信度计算与状态路由）。

设计原则：
- 共现不能推出因果（causal_upgrade_guard）；
- 语义相似不能推出实体相同（对齐模块只做高置信合并）；
- 无证据的候选不进入正式图；
- 违规边降级为 RELATED_TO（安全的候选召回边）而非静默丢弃，全程留痕。
"""

from dataclasses import dataclass, field

from algorithm.common.enums import FactStatus, NodeKind, RelationType
from algorithm.common.models import Edge, EvidenceSpan, Node
from algorithm.common.scoring import ConfidenceFeatures, confidence_score, route

# ---------- 关系 domain/range 约束表（白皮书 §5.3 + 提取器承诺的语义） ----------

_E = frozenset({NodeKind.EVENT})
_PERSON_ORG = frozenset({NodeKind.PERSON, NodeKind.ORGANIZATION})
_PLACEABLE = frozenset(
    {NodeKind.PERSON, NodeKind.ORGANIZATION, NodeKind.EVENT, NodeKind.OBJECT, NodeKind.PLACE}
)
_STATEABLE = frozenset(
    {NodeKind.PERSON, NodeKind.OBJECT, NodeKind.PLACE, NodeKind.ORGANIZATION, NodeKind.STATE}
)
_CLAIM = frozenset({NodeKind.CLAIM})

# relation -> (允许的 source kinds, 允许的 target kinds)；None 表示不限
RELATION_CONSTRAINTS: dict[RelationType, tuple[frozenset | None, frozenset | None]] = {
    RelationType.PARTICIPATES_IN: (_PERSON_ORG, _E),
    RelationType.CAUSES: (_E, _E),
    RelationType.PRECEDES: (_E, _E),
    RelationType.FOLLOWS: (_E, _E),
    RelationType.MOTIVATES: (frozenset({NodeKind.PERSON, NodeKind.EVENT, NodeKind.CLAIM}), _E),
    RelationType.LOCATED_IN: (_PLACEABLE, frozenset({NodeKind.PLACE})),
    RelationType.CHANGES_STATE_OF: (_E, _STATEABLE),
    RelationType.SUPPORTS: (None, _CLAIM),
    RelationType.OPPOSES: (None, _CLAIM),
    RelationType.QUALIFIES: (None, _CLAIM),
    RelationType.ASSUMES: (_CLAIM, None),
    RelationType.DEFINES: (frozenset({NodeKind.CONCEPT, NodeKind.CLAIM}), None),
    RelationType.ASSOCIATED_WITH: (frozenset({NodeKind.PERSON}), frozenset({NodeKind.PERSON})),
}

# 对称关系：方向无意义，按端点排序归一以便去重
SYMMETRIC_RELATIONS = {RelationType.ASSOCIATED_WITH, RelationType.CONTRASTS_WITH}

# 因果升级保护：CAUSES 必须有明确因果话语标记，否则降级（白皮书 §5.4）
_CAUSAL_MARKERS = (
    "因为", "由于", "导致", "因此", "因而", "于是", "使得", "致使", "造成", "源于", "引发", "以致",
)
_CAUSAL_CONFIDENCE_ESCAPE = 0.90  # 模型置信度达到该值时可豁免标记要求

_MIN_NAME_LEN = 2


@dataclass
class Violation:
    item_id: str
    rule: str
    action: str  # rejected / downgraded
    detail: str


@dataclass
class ValidationReport:
    violations: list[Violation] = field(default_factory=list)

    def add(self, item_id: str, rule: str, action: str, detail: str) -> None:
        self.violations.append(Violation(item_id, rule, action, detail))

    def count(self, action: str | None = None) -> int:
        if action is None:
            return len(self.violations)
        return sum(1 for v in self.violations if v.action == action)


def _has_causal_marker(edge: Edge, spans_by_id: dict[str, EvidenceSpan]) -> bool:
    texts = [edge.surface_relation or ""]
    texts += [spans_by_id[s].evidence_text for s in edge.source_spans if s in spans_by_id]
    return any(marker in text for marker in _CAUSAL_MARKERS for text in texts)


def dedup_edges(edges: list[Edge]) -> list[Edge]:
    """(source, target, relation) 去重：保留最高置信度，合并证据，累计支持次数。"""
    merged: dict[tuple[str, str, RelationType], Edge] = {}
    for edge in edges:
        source, target = edge.source_id, edge.target_id
        if edge.canonical_relation in SYMMETRIC_RELATIONS and source > target:
            source, target = target, source
            edge = edge.model_copy(update={"source_id": source, "target_id": target})
        key = (source, target, edge.canonical_relation)
        if key not in merged:
            edge.attributes.setdefault("support_count", 1)
            merged[key] = edge
            continue
        kept = merged[key]
        spans = list(dict.fromkeys(kept.source_spans + edge.source_spans))
        attributes = dict(kept.attributes)
        attributes["support_count"] = attributes.get("support_count", 1) + edge.attributes.get(
            "support_count", 1
        )
        if edge.attributes.get("evidence_match") == "exact":
            attributes["evidence_match"] = "exact"
        merged[key] = kept.model_copy(
            update={
                "confidence": max(kept.confidence, edge.confidence),
                "source_spans": spans,
                "surface_relation": kept.surface_relation or edge.surface_relation,
                "attributes": attributes,
            }
        )
    return list(merged.values())


def validate_candidates(
    nodes: list[Node],
    edges: list[Edge],
    spans_by_id: dict[str, EvidenceSpan],
) -> tuple[list[Node], list[Edge], ValidationReport]:
    """结构规则校验（在实体对齐之前执行）。"""
    report = ValidationReport()

    valid_nodes: list[Node] = []
    for node in nodes:
        if len(node.canonical_name.strip()) < _MIN_NAME_LEN:
            report.add(node.id, "name_too_short", "rejected", node.canonical_name)
            continue
        if not node.source_spans:
            report.add(node.id, "evidence_required", "rejected", node.canonical_name)
            continue
        valid_nodes.append(node)
    node_kinds = {n.id: n.kind for n in valid_nodes}

    valid_edges: list[Edge] = []
    for edge in edges:
        label = f"{edge.source_id} -{edge.canonical_relation.value}-> {edge.target_id}"
        if edge.source_id not in node_kinds or edge.target_id not in node_kinds:
            report.add(edge.id, "endpoint_missing", "rejected", label)
            continue
        if edge.source_id == edge.target_id:
            report.add(edge.id, "self_loop", "rejected", label)
            continue
        if not edge.source_spans:
            report.add(edge.id, "evidence_required", "rejected", label)
            continue

        # domain/range 校验：违规降级为 RELATED_TO（保留为候选召回边）
        constraint = RELATION_CONSTRAINTS.get(edge.canonical_relation)
        if constraint is not None:
            source_ok = constraint[0] is None or node_kinds[edge.source_id] in constraint[0]
            target_ok = constraint[1] is None or node_kinds[edge.target_id] in constraint[1]
            if not (source_ok and target_ok):
                report.add(edge.id, "relation_domain_range", "downgraded", label)
                edge = edge.model_copy(
                    update={
                        "canonical_relation": RelationType.RELATED_TO,
                        "status": FactStatus.UNCERTAIN,
                        "attributes": {
                            **edge.attributes,
                            "downgraded_from": edge.canonical_relation.value,
                        },
                    }
                )

        # 因果升级保护：共现不能推出因果
        if edge.canonical_relation == RelationType.CAUSES:
            if not _has_causal_marker(edge, spans_by_id) and edge.confidence < _CAUSAL_CONFIDENCE_ESCAPE:
                report.add(edge.id, "causal_upgrade_guard", "downgraded", label)
                edge = edge.model_copy(
                    update={
                        "canonical_relation": RelationType.RELATED_TO,
                        "status": FactStatus.UNCERTAIN,
                        "attributes": {**edge.attributes, "downgraded_from": "CAUSES"},
                    }
                )
        valid_edges.append(edge)

    return valid_nodes, dedup_edges(valid_edges), report


def _node_features(node: Node) -> ConfidenceFeatures:
    return ConfidenceFeatures(
        model_confidence=node.confidence,
        evidence_explicit=node.attributes.get("evidence_match", "exact") == "exact",
        support_count=node.attributes.get("support_count", 1),
        type_constraint_ok=True,
        pattern_strength=0.7 if node.aliases or node.description else 0.5,
        ambiguity_penalty=1.0 if node.attributes.get("ambiguous") else 0.0,
    )


def _edge_features(edge: Edge, spans_by_id: dict[str, EvidenceSpan]) -> ConfidenceFeatures:
    if edge.canonical_relation == RelationType.CAUSES and _has_causal_marker(edge, spans_by_id):
        pattern = 1.0
    elif edge.surface_relation:
        pattern = 0.7
    else:
        pattern = 0.5
    return ConfidenceFeatures(
        model_confidence=edge.confidence,
        evidence_explicit=edge.attributes.get("evidence_match", "exact") == "exact",
        support_count=edge.attributes.get("support_count", 1),
        type_constraint_ok="downgraded_from" not in edge.attributes,
        pattern_strength=pattern,
        ambiguity_penalty=1.0 if edge.attributes.get("ambiguous") else 0.0,
    )


def score_and_route(
    nodes: list[Node],
    edges: list[Edge],
    spans_by_id: dict[str, EvidenceSpan],
) -> tuple[list[Node], list[Edge], ValidationReport]:
    """置信度计算与阈值路由（在实体对齐之后执行）。

    REJECTED 的节点/边被移除（连同悬挂边），其余按 ACCEPTED/UNCERTAIN 标注。"""
    report = ValidationReport()

    routed_nodes: list[Node] = []
    kept_node_ids: set[str] = set()
    for node in nodes:
        score = confidence_score(_node_features(node))
        status = route(score)
        if status == FactStatus.REJECTED:
            report.add(node.id, "confidence_routing", "rejected", f"{node.canonical_name} score={score:.2f}")
            continue
        kept_node_ids.add(node.id)
        routed_nodes.append(node.model_copy(update={"confidence": round(score, 4), "status": status}))

    routed_edges: list[Edge] = []
    for edge in edges:
        if edge.source_id not in kept_node_ids or edge.target_id not in kept_node_ids:
            report.add(edge.id, "endpoint_rejected", "rejected", edge.id)
            continue
        score = confidence_score(_edge_features(edge, spans_by_id))
        status = route(score)
        if status == FactStatus.REJECTED:
            report.add(edge.id, "confidence_routing", "rejected", f"score={score:.2f}")
            continue
        routed_edges.append(edge.model_copy(update={"confidence": round(score, 4), "status": status}))

    return routed_nodes, routed_edges, report
