"""M6：实体对齐测试——高置信合并、模糊簇待裁决、父子别名冲突保护。"""

from algorithm.common.enums import AssertionMode, NodeKind, RelationType
from algorithm.common.models import Edge, Node
from algorithm.construction.entity_alignment import align, normalize_name


def mk_node(node_id, name, kind=NodeKind.PERSON, aliases=(), spans=("span_1",), conf=0.9):
    return Node(
        id=node_id,
        kind=kind,
        canonical_name=name,
        aliases=list(aliases),
        confidence=conf,
        assertion_mode=AssertionMode.BOOK_ASSERTED,
        source_spans=list(spans),
        attributes={"evidence_match": "exact"},
    )


def mk_edge(edge_id, source, target, relation=RelationType.PARTICIPATES_IN, spans=("span_1",)):
    return Edge(
        id=edge_id,
        source_id=source,
        target_id=target,
        canonical_relation=relation,
        confidence=0.9,
        assertion_mode=AssertionMode.BOOK_ASSERTED,
        source_spans=list(spans),
        attributes={"evidence_match": "exact"},
    )


def test_normalize_name_dot_variants():
    assert normalize_name("加西亚•马尔克斯") == normalize_name("加西亚·马尔克斯")
    assert normalize_name(" 乌尔苏拉 ") == "乌尔苏拉"
    assert normalize_name("ＡＢＣ") == "abc"


def test_exact_name_merge_unions_evidence():
    nodes = [
        mk_node("c1", "乌尔苏拉·伊瓜兰", aliases=["乌尔苏拉"], spans=("span_1",)),
        mk_node("c2", "乌尔苏拉•伊瓜兰", spans=("span_2",)),  # 中点变体
        mk_node("c3", "乌尔苏拉·伊瓜兰", spans=("span_3",)),
    ]
    result = align("w1", nodes, [])
    assert len(result.nodes) == 1
    merged = result.nodes[0]
    assert set(merged.source_spans) == {"span_1", "span_2", "span_3"}
    assert merged.attributes["support_count"] == 3
    assert "乌尔苏拉" in merged.aliases
    assert len(result.merge_groups) == 1 and len(result.merge_groups[0].member_ids) == 3


def test_same_name_different_kind_not_merged():
    nodes = [
        mk_node("c1", "马孔多", kind=NodeKind.PLACE),
        mk_node("c2", "马孔多", kind=NodeKind.ORGANIZATION),
    ]
    result = align("w1", nodes, [])
    assert len(result.nodes) == 2


def test_merged_id_is_deterministic():
    nodes = [mk_node("c1", "梅尔基亚德斯"), mk_node("c2", "梅尔基亚德斯")]
    id_first = align("w1", nodes, []).nodes[0].id
    id_second = align("w1", [mk_node("c9", "梅尔基亚德斯")], []).nodes[0].id
    assert id_first == id_second  # 重跑/增量时实体 id 稳定


def test_edges_remapped_and_deduped():
    nodes = [
        mk_node("c1", "奥雷里亚诺", spans=("span_1",)),
        mk_node("c2", "奥雷里亚诺", spans=("span_2",)),
        mk_node("c3", "发动起义", kind=NodeKind.EVENT),
    ]
    edges = [
        mk_edge("e1", "c1", "c3", spans=("span_1",)),
        mk_edge("e2", "c2", "c3", spans=("span_2",)),  # 合并后与 e1 重复
    ]
    result = align("w1", nodes, edges)
    assert len(result.edges) == 1
    edge = result.edges[0]
    assert edge.attributes["support_count"] == 2
    assert set(edge.source_spans) == {"span_1", "span_2"}
    merged_person = next(n for n in result.nodes if n.kind == NodeKind.PERSON)
    assert edge.source_id == merged_person.id


def test_merge_induced_self_loop_dropped():
    nodes = [mk_node("c1", "奥雷里亚诺"), mk_node("c2", "奥雷里亚诺")]
    edges = [mk_edge("e1", "c1", "c2", RelationType.ASSOCIATED_WITH)]
    result = align("w1", nodes, edges)
    assert result.edges == []  # 同一实体合并后自环无意义


def test_father_son_alias_conflict_not_merged():
    """实测问题：小模型把父亲的名字塞进儿子的 aliases。
    两人不能合并；冲突别名被移除；双方标记歧义。"""
    son = mk_node(
        "c1",
        "奥雷里亚诺·布恩迪亚上校",
        aliases=["奥雷里亚诺", "何塞·阿尔卡蒂奥·布恩迪亚"],  # 第二个是父亲的名字
    )
    father = mk_node("c2", "何塞·阿尔卡蒂奥·布恩迪亚")
    result = align("w1", [son, father], [])

    assert len(result.nodes) == 2  # 没有被错误合并
    merged_son = next(n for n in result.nodes if "上校" in n.canonical_name)
    assert "何塞·阿尔卡蒂奥·布恩迪亚" not in merged_son.aliases  # 冲突别名被移除
    assert "奥雷里亚诺" in merged_son.aliases  # 正常别名保留
    assert len(result.alias_conflicts) == 1
    assert all(n.attributes.get("ambiguous") for n in result.nodes)  # 双方进入待裁决


def test_name_containment_is_candidate_not_merge():
    """奥雷里亚诺 ⊂ 奥雷里亚诺第二：语义相似不能推出实体相同（百年孤独多代同名）。"""
    nodes = [mk_node("c1", "奥雷里亚诺"), mk_node("c2", "奥雷里亚诺第二")]
    result = align("w1", nodes, [])
    assert len(result.nodes) == 2
    assert len(result.merge_candidates) == 1
    candidate = result.merge_candidates[0]
    assert candidate.reason == "name_containment"
    assert all(n.attributes.get("ambiguous") for n in result.nodes)


def test_unrelated_names_no_candidate():
    nodes = [mk_node("c1", "乌尔苏拉"), mk_node("c2", "梅尔基亚德斯")]
    result = align("w1", nodes, [])
    assert result.merge_candidates == []
    assert not any(n.attributes.get("ambiguous") for n in result.nodes)


def test_events_sharing_subject_prefix_not_candidates():
    """事件名共享主语前缀（不同动作）不应触发字符串相似度误报。"""
    nodes = [
        mk_node("c1", "何塞·阿尔卡蒂奥·布恩迪亚勘测土地", kind=NodeKind.EVENT),
        mk_node("c2", "何塞·阿尔卡蒂奥·布恩迪亚观测星体", kind=NodeKind.EVENT),
    ]
    result = align("w1", nodes, [])
    assert result.merge_candidates == []
    assert not any(n.attributes.get("ambiguous") for n in result.nodes)
