"""M6：元规则校验测试——每条规则一个正反用例。"""

from algorithm.common.enums import AssertionMode, FactStatus, NodeKind, RelationType
from algorithm.common.models import Edge, EvidenceSpan, Node
from algorithm.common.scoring import ConfidenceFeatures, confidence_score, route
from algorithm.construction.graph_validation import (
    score_and_route,
    validate_candidates,
)

_SPAN = EvidenceSpan(
    id="span_1",
    chapter_id="ch1",
    char_start=0,
    char_end=30,
    text_hash="sha256:x",
    evidence_text="因为奥雷里亚诺发动了起义，战争由此爆发。",
)
_SPAN_PLAIN = EvidenceSpan(
    id="span_2",
    chapter_id="ch1",
    char_start=31,
    char_end=60,
    text_hash="sha256:y",
    evidence_text="他随后离开了马孔多，再也没有回来。",
)
SPANS = {"span_1": _SPAN, "span_2": _SPAN_PLAIN}


def mk_node(node_id, kind, name, spans=("span_1",), conf=0.9, **attrs):
    return Node(
        id=node_id,
        kind=kind,
        canonical_name=name,
        confidence=conf,
        assertion_mode=AssertionMode.BOOK_ASSERTED,
        source_spans=list(spans),
        attributes={"evidence_match": "exact", **attrs},
    )


def mk_edge(edge_id, source, target, relation, spans=("span_1",), conf=0.9, surface=None, **attrs):
    return Edge(
        id=edge_id,
        source_id=source,
        target_id=target,
        canonical_relation=relation,
        surface_relation=surface,
        confidence=conf,
        assertion_mode=AssertionMode.BOOK_ASSERTED,
        source_spans=list(spans),
        attributes={"evidence_match": "exact", **attrs},
    )


PERSON = mk_node("n_person", NodeKind.PERSON, "奥雷里亚诺")
EVENT = mk_node("n_event", NodeKind.EVENT, "奥雷里亚诺发动起义")
OBJECT = mk_node("n_object", NodeKind.OBJECT, "小金鱼")
PLACE = mk_node("n_place", NodeKind.PLACE, "马孔多")
EVENT2 = mk_node("n_event2", NodeKind.EVENT, "战争爆发")


def run_validate(edges, nodes=None):
    return validate_candidates(nodes or [PERSON, EVENT, OBJECT, PLACE, EVENT2], edges, SPANS)


# ---------- domain/range ----------


def test_domain_range_pass():
    _, edges, report = run_validate([mk_edge("e1", "n_person", "n_event", RelationType.PARTICIPATES_IN)])
    assert edges[0].canonical_relation == RelationType.PARTICIPATES_IN
    assert report.count() == 0


def test_domain_range_violation_downgraded():
    """人物-参与->物品：目标必须是事件，违规降级为 RELATED_TO 并留痕。"""
    _, edges, report = run_validate([mk_edge("e1", "n_person", "n_object", RelationType.PARTICIPATES_IN)])
    assert edges[0].canonical_relation == RelationType.RELATED_TO
    assert edges[0].attributes["downgraded_from"] == "PARTICIPATES_IN"
    assert report.count("downgraded") == 1


# ---------- 因果升级保护 ----------


def test_causal_with_marker_kept():
    _, edges, _ = run_validate([mk_edge("e1", "n_event", "n_event2", RelationType.CAUSES, spans=("span_1",))])
    assert edges[0].canonical_relation == RelationType.CAUSES  # span_1 含"因为/由此"


def test_causal_without_marker_downgraded():
    _, edges, report = run_validate(
        [mk_edge("e1", "n_event", "n_event2", RelationType.CAUSES, spans=("span_2",), conf=0.8)]
    )
    assert edges[0].canonical_relation == RelationType.RELATED_TO
    assert any(v.rule == "causal_upgrade_guard" for v in report.violations)


def test_causal_high_confidence_escape():
    _, edges, _ = run_validate(
        [mk_edge("e1", "n_event", "n_event2", RelationType.CAUSES, spans=("span_2",), conf=0.95)]
    )
    assert edges[0].canonical_relation == RelationType.CAUSES


# ---------- 证据必需 ----------


def test_node_without_evidence_rejected():
    nodes, _, report = run_validate([], nodes=[mk_node("n_bad", NodeKind.PERSON, "无名氏", spans=())])
    assert nodes == []
    assert any(v.rule == "evidence_required" for v in report.violations)


def test_edge_without_evidence_rejected():
    _, edges, report = run_validate([mk_edge("e1", "n_person", "n_event", RelationType.PARTICIPATES_IN, spans=())])
    assert edges == []
    assert any(v.rule == "evidence_required" for v in report.violations)


# ---------- 其他结构规则 ----------


def test_short_name_rejected():
    nodes, _, report = run_validate([], nodes=[mk_node("n_bad", NodeKind.PERSON, "他")])
    assert nodes == []
    assert any(v.rule == "name_too_short" for v in report.violations)


def test_self_loop_rejected():
    _, edges, report = run_validate([mk_edge("e1", "n_person", "n_person", RelationType.ASSOCIATED_WITH)])
    assert edges == []
    assert any(v.rule == "self_loop" for v in report.violations)


def test_endpoint_missing_rejected():
    _, edges, report = run_validate([mk_edge("e1", "n_person", "n_ghost", RelationType.PARTICIPATES_IN)])
    assert edges == []
    assert any(v.rule == "endpoint_missing" for v in report.violations)


def test_symmetric_dedup_and_support_count():
    """对称关系的正反两条 + 完全重复，合并为一条，支持次数累计。"""
    person2 = mk_node("n_person2", NodeKind.PERSON, "乌尔苏拉")
    edges_in = [
        mk_edge("e1", "n_person", "n_person2", RelationType.ASSOCIATED_WITH),
        mk_edge("e2", "n_person2", "n_person", RelationType.ASSOCIATED_WITH, spans=("span_2",)),
    ]
    _, edges, _ = run_validate(edges_in, nodes=[PERSON, person2])
    assert len(edges) == 1
    assert edges[0].attributes["support_count"] == 2
    assert set(edges[0].source_spans) == {"span_1", "span_2"}


# ---------- 置信度路由 ----------


def test_scoring_features():
    strong = ConfidenceFeatures(model_confidence=0.95, evidence_explicit=True, support_count=3)
    weak = ConfidenceFeatures(model_confidence=0.3, evidence_explicit=False)
    assert confidence_score(strong) > 0.85
    assert confidence_score(weak) < 0.40
    assert route(confidence_score(strong)) == FactStatus.ACCEPTED
    assert route(confidence_score(weak)) == FactStatus.REJECTED


def test_score_and_route_statuses():
    good = mk_node("n_good", NodeKind.PERSON, "奥雷里亚诺", conf=0.95)
    fallback = mk_node("n_mid", NodeKind.PERSON, "梅尔基亚德斯", conf=0.85, evidence_match="fallback")
    garbage = mk_node("n_low", NodeKind.OBJECT, "某物", conf=0.25, evidence_match="fallback")
    edge_ok = mk_edge("e1", "n_good", "n_mid", RelationType.ASSOCIATED_WITH, conf=0.9, surface="挚友")
    edge_dangling = mk_edge("e2", "n_good", "n_low", RelationType.ASSOCIATED_WITH, conf=0.9)

    nodes, edges, report = score_and_route([good, fallback, garbage], [edge_ok, edge_dangling], SPANS)

    by_id = {n.id: n for n in nodes}
    assert by_id["n_good"].status == FactStatus.ACCEPTED
    assert by_id["n_mid"].status == FactStatus.UNCERTAIN
    assert "n_low" not in by_id  # 低分拒绝
    assert [e.id for e in edges] == ["e1"]  # 悬挂边随端点拒绝
    assert any(v.rule == "endpoint_rejected" for v in report.violations)


def test_ambiguous_penalty_lowers_status():
    plain = mk_node("n_a", NodeKind.PERSON, "奥雷里亚诺", conf=0.95)
    flagged = mk_node("n_b", NodeKind.PERSON, "奥雷里亚诺第二", conf=0.95, ambiguous=True)
    nodes, _, _ = score_and_route([plain, flagged], [], SPANS)
    by_id = {n.id: n for n in nodes}
    assert by_id["n_a"].status == FactStatus.ACCEPTED
    assert by_id["n_b"].status == FactStatus.UNCERTAIN  # 歧义罚分压到待裁决区间
