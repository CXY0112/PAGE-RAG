"""M1：核心数据模型的约束测试。"""

import pytest
from pydantic import ValidationError

from algorithm.common.enums import (
    AssertionMode,
    FactStatus,
    GraphPatchOp,
    NodeKind,
    RelationType,
)
from algorithm.common.models import Edge, GraphPatch, GraphPatchOperation, Node, QueryPlan


def make_node(**overrides) -> Node:
    base = dict(
        id="concept_1",
        kind=NodeKind.CONCEPT,
        canonical_name="机会成本",
        confidence=0.94,
        assertion_mode=AssertionMode.BOOK_ASSERTED,
        source_spans=["span_1"],
    )
    base.update(overrides)
    return Node(**base)


def test_node_defaults_to_candidate_status():
    assert make_node().status == FactStatus.CANDIDATE


def test_node_confidence_bounds():
    with pytest.raises(ValidationError):
        make_node(confidence=1.2)
    with pytest.raises(ValidationError):
        make_node(confidence=-0.1)


def test_node_rejects_unknown_kind():
    with pytest.raises(ValidationError):
        make_node(kind="Banana")


def test_edge_uses_canonical_relation_enum():
    edge = Edge(
        id="edge_1",
        source_id="concept_scarcity",
        target_id="concept_opportunity_cost",
        canonical_relation=RelationType.ENABLES,
        surface_relation="稀缺性迫使人们作出选择",
        confidence=0.91,
        assertion_mode=AssertionMode.BOOK_ASSERTED,
        source_spans=["span_88_3"],
    )
    assert edge.canonical_relation == "ENABLES"
    with pytest.raises(ValidationError):
        Edge(
            id="edge_2",
            source_id="a",
            target_id="b",
            canonical_relation="LOVES",  # 不在标准关系表中
            confidence=0.9,
            assertion_mode=AssertionMode.BOOK_ASSERTED,
        )


def test_graph_patch_op_whitelist():
    op = GraphPatchOperation(
        op=GraphPatchOp.MERGE_NODES,
        target_ids=["person_17", "person_82"],
        evidence_ids=["span_102"],
        confidence=0.94,
        rationale_code="SAME_NAME_SAME_ROLE_SHARED_EVENTS",
    )
    patch = GraphPatch(id="patch_1", operations=[op], model_version="strong-v1")
    assert patch.operations[0].op == "merge_nodes"
    with pytest.raises(ValidationError):
        GraphPatchOperation(op="rewrite_whole_graph", confidence=0.9)


def test_query_plan_hop_limit():
    plan = QueryPlan(intent="CAUSAL_EXPLANATION", max_hops=4)
    assert plan.max_hops == 4
    with pytest.raises(ValidationError):
        QueryPlan(intent="X", max_hops=99)
