"""Local Search：种子实体的 1-2 跳语义邻域（核心规格 §9 LOCAL 模式）。"""

from dataclasses import dataclass, field
from typing import Protocol


class NeighborhoodReader(Protocol):
    def neighborhood(
        self,
        work_id: str,
        seed_ids: list[str],
        max_hops: int = 2,
        limit: int = 40,
        release_ids: list[str] | None = None,
    ) -> dict: ...


@dataclass
class Subgraph:
    nodes: list[dict] = field(default_factory=list)
    edges: list[dict] = field(default_factory=list)

    @property
    def is_empty(self) -> bool:
        return not self.nodes

    def node_name(self, node_id: str) -> str:
        for node in self.nodes:
            if node["id"] == node_id:
                return node.get("canonical_name", node_id)
        return node_id

    def edge_labels(self) -> list[str]:
        """人类可读的关系线索（喂给回答模型的图谱上下文）。"""
        labels = []
        for edge in self.edges:
            surface = f"（原文：{edge['surface_relation']}）" if edge.get("surface_relation") else ""
            labels.append(
                f"{self.node_name(edge['source_id'])} -{edge['relation']}-> "
                f"{self.node_name(edge['target_id'])}{surface}"
            )
        return labels


def local_search(
    seed_ids: list[str],
    work_id: str,
    reader: NeighborhoodReader,
    max_hops: int = 2,
    limit: int = 40,
    as_of_releases: list[str] | None = None,
) -> Subgraph:
    if not seed_ids:
        return Subgraph()
    data = reader.neighborhood(
        work_id, seed_ids, max_hops=max_hops, limit=limit, release_ids=as_of_releases
    )
    return Subgraph(nodes=data.get("nodes", []), edges=data.get("edges", []))
