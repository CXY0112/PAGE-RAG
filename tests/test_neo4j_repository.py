"""M2：Neo4j 存取层集成测试（需要本机 Neo4j 实例，不可用时自动跳过）。"""

import pytest

from algorithm.common.enums import AssertionMode, FactStatus, NodeKind, RelationType
from algorithm.common.models import Edge, EvidenceSpan, Node

WORK = "_test_work"


from infrastructure.config import get_settings

# 与生产共用同一向量索引（维度取配置值），避免测试创建/删除索引干扰已构建的图谱
_DIM = get_settings().embedding_dim


@pytest.fixture(scope="module", autouse=True)
def prepared(neo4j_repo):
    neo4j_repo.ensure_schema(embedding_dim=_DIM)
    neo4j_repo.delete_work(WORK)
    yield
    neo4j_repo.delete_work(WORK)


def make_span(span_id: str) -> EvidenceSpan:
    return EvidenceSpan(
        id=span_id,
        chapter_id="chapter_01",
        char_start=0,
        char_end=42,
        text_hash="sha256:test",
        evidence_text="多年以后，面对行刑队，奥雷里亚诺·布恩迪亚上校将会回想起父亲带他去见识冰块的那个遥远的下午。",
    )


def make_node(node_id: str, name: str, kind=NodeKind.PERSON, spans=None) -> Node:
    return Node(
        id=node_id,
        kind=kind,
        canonical_name=name,
        aliases=["奥雷里亚诺上校"] if kind == NodeKind.PERSON else [],
        confidence=0.95,
        assertion_mode=AssertionMode.BOOK_ASSERTED,
        status=FactStatus.ACCEPTED,
        source_spans=spans or [],
    )


def test_ensure_schema_idempotent(neo4j_repo):
    neo4j_repo.ensure_schema(embedding_dim=_DIM)
    neo4j_repo.ensure_schema(embedding_dim=_DIM)  # 重复执行不报错


def test_span_node_edge_roundtrip(neo4j_repo):
    assert neo4j_repo.upsert_evidence_spans(WORK, [make_span("ts_span_1")]) == 1
    nodes = [
        make_node("ts_person_1", "奥雷里亚诺·布恩迪亚", spans=["ts_span_1"]),
        make_node("ts_event_1", "见识冰块", kind=NodeKind.EVENT, spans=["ts_span_1"]),
    ]
    assert neo4j_repo.upsert_nodes(WORK, nodes) == 2

    edge = Edge(
        id="ts_edge_1",
        source_id="ts_person_1",
        target_id="ts_event_1",
        canonical_relation=RelationType.PARTICIPATES_IN,
        surface_relation="将会回想起……见识冰块",
        confidence=0.9,
        assertion_mode=AssertionMode.BOOK_ASSERTED,
        source_spans=["ts_span_1"],
    )
    assert neo4j_repo.upsert_edges(WORK, [edge]) == 1

    fetched = neo4j_repo.get_node("ts_person_1")
    assert fetched["canonical_name"] == "奥雷里亚诺·布恩迪亚"
    assert "Entity" in fetched["labels"] and "Person" in fetched["labels"]

    spans = neo4j_repo.get_evidence_spans(["ts_span_1"])
    assert len(spans) == 1 and "行刑队" in spans[0].evidence_text


def test_upsert_is_idempotent(neo4j_repo):
    node = make_node("ts_person_dup", "乌尔苏拉")
    neo4j_repo.upsert_nodes(WORK, [node])
    neo4j_repo.upsert_nodes(WORK, [node])
    counts = neo4j_repo.counts(WORK)
    # 不因重复 upsert 产生重复节点
    with neo4j_repo._session() as sess:
        c = sess.run(
            "MATCH (n:KG {id: 'ts_person_dup'}) RETURN count(n) AS c"
        ).single()["c"]
    assert c == 1
    assert counts["nodes"] >= 1


def test_duplicate_id_constraint(neo4j_repo):
    """同一 id 即使 kind 不同也合并到同一节点（id 全局唯一由约束保证）。"""
    neo4j_repo.upsert_nodes(WORK, [make_node("ts_unique_1", "梅尔基亚德斯")])
    with neo4j_repo._session() as sess:
        before = sess.run("MATCH (n:KG) RETURN count(n) AS c").single()["c"]
        sess.run(
            "MERGE (n:KG {id: 'ts_unique_1'}) SET n.work_id = $w", w=WORK
        )
        after = sess.run("MATCH (n:KG) RETURN count(n) AS c").single()["c"]
    assert before == after


def test_fulltext_search_finds_alias(neo4j_repo):
    neo4j_repo.upsert_nodes(
        WORK, [make_node("ts_person_ft", "奥雷里亚诺·布恩迪亚")]
    )
    results = neo4j_repo.fulltext_search_entities("奥雷里亚诺", WORK, limit=5)
    assert any(r["id"] == "ts_person_ft" for r in results)


def test_vector_search_roundtrip(neo4j_repo):
    vector = [1.0] + [0.0] * (_DIM - 1)
    neo4j_repo.upsert_nodes(WORK, [make_node("ts_person_vec", "丽贝卡")])
    neo4j_repo.set_node_embeddings([("ts_person_vec", vector)])
    results = neo4j_repo.vector_search_entities(vector, WORK, limit=5)
    assert any(r["id"] == "ts_person_vec" for r in results)


def test_community_summary_roundtrip(neo4j_repo):
    """P1.6b：社区摘要节点写入 + 向量召回。"""
    neo4j_repo.upsert_communities(WORK, [{
        "community_id": 99, "title": "测试社区", "summary": "一簇测试实体。",
        "text": "测试社区：一簇测试实体。", "key_entities": ["甲", "乙"], "member_count": 7,
    }])
    vec = [0.0, 1.0] + [0.0] * (_DIM - 2)
    neo4j_repo.set_node_embeddings([(f"{WORK}_community_99", vec)])
    hits = neo4j_repo.vector_search_communities(vec, WORK, limit=3)
    assert any(h["community_id"] == 99 and h["title"] == "测试社区" for h in hits)
    neo4j_repo.delete_communities(WORK)


def test_export_entity_graph(neo4j_repo):
    """P1.6a：导出实体语义图（节点 + 带权边，排除证据边）。"""
    neo4j_repo.upsert_evidence_spans(WORK, [make_span("ts_eg_span")])
    neo4j_repo.upsert_nodes(WORK, [
        make_node("ts_eg_a", "甲", spans=["ts_eg_span"]),
        make_node("ts_eg_b", "乙", spans=["ts_eg_span"]),
    ])
    neo4j_repo.upsert_edges(WORK, [Edge(
        id="ts_eg_e", source_id="ts_eg_a", target_id="ts_eg_b",
        canonical_relation=RelationType.RELATED_TO, confidence=0.8,
        assertion_mode=AssertionMode.BOOK_ASSERTED, source_spans=["ts_eg_span"],
    )])
    node_ids, edges = neo4j_repo.export_entity_graph(WORK)
    assert "ts_eg_a" in node_ids and "ts_eg_b" in node_ids
    assert any(s == "ts_eg_a" and t == "ts_eg_b" for s, t, _ in edges)


def test_neighborhood_traversal(neo4j_repo):
    """邻域查询：1-2 跳语义边、种子必含、不穿越 EVIDENCED_BY。"""
    neo4j_repo.upsert_evidence_spans(WORK, [make_span("ts_span_nb")])
    nodes = [
        make_node("ts_nb_p1", "丽贝卡", spans=["ts_span_nb"]),
        make_node("ts_nb_e1", "丽贝卡到来", kind=NodeKind.EVENT, spans=["ts_span_nb"]),
        make_node("ts_nb_p2", "阿玛兰妲", spans=["ts_span_nb"]),
        make_node("ts_nb_lonely", "孤僻者", spans=["ts_span_nb"]),  # 无边孤立种子
    ]
    neo4j_repo.upsert_nodes(WORK, nodes)
    neo4j_repo.upsert_edges(
        WORK,
        [
            Edge(
                id="ts_nb_edge1",
                source_id="ts_nb_p1",
                target_id="ts_nb_e1",
                canonical_relation=RelationType.PARTICIPATES_IN,
                confidence=0.9,
                assertion_mode=AssertionMode.BOOK_ASSERTED,
                source_spans=["ts_span_nb"],
            ),
            Edge(
                id="ts_nb_edge2",
                source_id="ts_nb_p2",
                target_id="ts_nb_e1",
                canonical_relation=RelationType.PARTICIPATES_IN,
                confidence=0.9,
                assertion_mode=AssertionMode.BOOK_ASSERTED,
                source_spans=["ts_span_nb"],
            ),
        ],
    )
    # 2 跳：从丽贝卡出发经事件到阿玛兰妲
    data = neo4j_repo.neighborhood(WORK, ["ts_nb_p1"], max_hops=2)
    ids = {n["id"] for n in data["nodes"]}
    assert {"ts_nb_p1", "ts_nb_e1", "ts_nb_p2"} <= ids
    assert "ts_span_nb" not in ids  # 不把证据节点当实体返回
    assert all("embedding" not in n for n in data["nodes"])
    assert len(data["edges"]) == 2
    # 1 跳：阿玛兰妲不可达
    data1 = neo4j_repo.neighborhood(WORK, ["ts_nb_p1"], max_hops=1)
    assert "ts_nb_p2" not in {n["id"] for n in data1["nodes"]}
    # 孤立种子也返回自身
    lonely = neo4j_repo.neighborhood(WORK, ["ts_nb_lonely"], max_hops=2)
    assert {n["id"] for n in lonely["nodes"]} == {"ts_nb_lonely"}
    assert lonely["edges"] == []


def test_missing_edge_endpoint_skipped(neo4j_repo):
    edge = Edge(
        id="ts_edge_missing",
        source_id="ts_no_such_node",
        target_id="ts_person_1",
        canonical_relation=RelationType.RELATED_TO,
        confidence=0.5,
        assertion_mode=AssertionMode.LLM_INFERRED,
    )
    assert neo4j_repo.upsert_edges(WORK, [edge]) == 0


def test_edge_write_rejects_nodes_from_another_work(neo4j_repo):
    neo4j_repo.upsert_nodes(WORK, [make_node("ts_cross_source", "源")])
    neo4j_repo.upsert_nodes("other_work", [make_node("ts_cross_target", "目标")])
    edge = Edge(
        id="ts_cross_edge",
        source_id="ts_cross_source",
        target_id="ts_cross_target",
        canonical_relation=RelationType.RELATED_TO,
        confidence=0.8,
        assertion_mode=AssertionMode.BOOK_ASSERTED,
    )

    assert neo4j_repo.upsert_edges(WORK, [edge]) == 0
