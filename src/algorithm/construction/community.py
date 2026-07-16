"""社区检测（P1.6a）：实体语义图上的 Leiden 社区划分（GraphLance 结构层）。

纯计算：输入节点 id 与带权边，输出 {node_id: community_id} + 统计。图算法用 igraph
（自带 Leiden，pip 轮子，不依赖 Neo4j/GDS）。社区供 P1.6b 分层摘要、P1.6c GLOBAL 检索。
"""

from collections import Counter
from dataclasses import dataclass, field


@dataclass
class CommunityResult:
    assignment: dict[str, int] = field(default_factory=dict)  # node_id -> community_id
    num_communities: int = 0
    sizes: dict[int, int] = field(default_factory=dict)  # community_id -> 成员数
    modularity: float = 0.0
    isolated: int = 0  # 无语义边的孤立实体（各自成单点社区）


def detect_communities(
    node_ids: list[str],
    edges: list[tuple[str, str, float]],
    resolution: float = 1.0,
    seed: int = 42,
) -> CommunityResult:
    """Leiden 社区划分（modularity 目标）。edges: (src_id, tgt_id, weight)。"""
    import igraph as ig

    if not node_ids:
        return CommunityResult()
    index = {nid: i for i, nid in enumerate(node_ids)}
    ig_edges, weights = [], []
    deg = Counter()
    for src, tgt, w in edges:
        if src in index and tgt in index and src != tgt:
            ig_edges.append((index[src], index[tgt]))
            weights.append(float(w) if w else 1.0)
            deg[src] += 1
            deg[tgt] += 1

    g = ig.Graph(n=len(node_ids), edges=ig_edges, directed=False)
    clustering = g.community_leiden(
        objective_function="modularity",
        weights=weights or None,
        resolution=resolution,
        n_iterations=-1,  # 迭代到收敛
    )
    membership = clustering.membership
    assignment = {nid: membership[i] for i, nid in enumerate(node_ids)}
    sizes = dict(Counter(membership))
    return CommunityResult(
        assignment=assignment,
        num_communities=len(sizes),
        sizes=sizes,
        modularity=round(g.modularity(membership, weights=weights or None), 4),
        isolated=sum(1 for nid in node_ids if deg[nid] == 0),
    )
