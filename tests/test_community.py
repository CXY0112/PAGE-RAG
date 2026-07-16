"""P1.6a：社区检测纯计算测试（不依赖 Neo4j）。"""

from algorithm.construction.community import detect_communities


def test_two_clear_communities():
    """两个团内紧密、团间一条弱边 → 应分成 2 个社区。"""
    nodes = ["a", "b", "c", "x", "y", "z"]
    edges = [
        ("a", "b", 1.0), ("b", "c", 1.0), ("a", "c", 1.0),  # 团 1
        ("x", "y", 1.0), ("y", "z", 1.0), ("x", "z", 1.0),  # 团 2
        ("c", "x", 0.1),  # 团间弱连接
    ]
    r = detect_communities(nodes, edges)
    assert r.num_communities == 2
    assert r.assignment["a"] == r.assignment["b"] == r.assignment["c"]
    assert r.assignment["x"] == r.assignment["y"] == r.assignment["z"]
    assert r.assignment["a"] != r.assignment["x"]
    assert r.modularity > 0


def test_isolated_node_is_own_community():
    nodes = ["a", "b", "lonely"]
    edges = [("a", "b", 1.0)]
    r = detect_communities(nodes, edges)
    assert r.isolated == 1
    assert r.assignment["lonely"] not in (r.assignment["a"],) or r.num_communities >= 2


def test_empty_graph():
    assert detect_communities([], []).num_communities == 0
