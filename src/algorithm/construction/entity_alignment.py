"""实体对齐：归一化 → blocking → Union-Find 高置信合并 → 模糊簇待裁决（白皮书 §6.8）。

P0 边界（核心规格 §6：语义相似不能推出实体相同）：
- 只有「同类型 + 规范化名称完全相等」才自动合并（高置信，Union-Find）；
- 名称包含、别名重叠、字符串相似 → 只生成模糊合并候选（MergeCandidate），
  成员标记 ambiguous（参与置信度罚分），裁决留给 P1 的强模型 GraphPatch；
- 别名冲突保护：若 A 的别名恰好是另一实体 B 的规范名，删除该别名并记录冲突
  （针对实测发现的「父子被并为别名」问题——百年孤独同名多代场景）。
"""

import hashlib
import re
import unicodedata
from dataclasses import dataclass, field
from difflib import SequenceMatcher

from algorithm.common.enums import NodeKind
from algorithm.common.models import Edge, Node
from algorithm.construction.graph_validation import dedup_edges

# 中点变体统一（加西亚•马尔克斯 / 加西亚·马尔克斯 / 加西亚.马尔克斯）
_DOT_VARIANTS = re.compile(r"[·•・‧⋅\.]")
_FUZZY_SIMILARITY = 0.80


def normalize_name(name: str) -> str:
    """对齐专用名称归一：NFKC、去空白、中点统一、拉丁字母小写。"""
    name = unicodedata.normalize("NFKC", name).strip().lower()
    name = re.sub(r"\s+", "", name)
    return _DOT_VARIANTS.sub("·", name)


class UnionFind:
    def __init__(self) -> None:
        self._parent: dict[str, str] = {}

    def find(self, x: str) -> str:
        self._parent.setdefault(x, x)
        while self._parent[x] != x:
            self._parent[x] = self._parent[self._parent[x]]
            x = self._parent[x]
        return x

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self._parent[rb] = ra


@dataclass
class MergeGroup:
    merged_id: str
    member_ids: list[str]
    canonical_name: str


@dataclass
class MergeCandidate:
    """模糊合并候选：不自动合并，留待强模型裁决（P1 ProblemPacket 的素材）。"""

    node_ids: list[str]
    names: list[str]
    reason: str  # name_containment / alias_overlap / string_similarity
    similarity: float


@dataclass
class AliasConflict:
    node_id: str
    removed_alias: str
    conflicting_node_id: str


@dataclass
class AlignmentResult:
    nodes: list[Node] = field(default_factory=list)
    edges: list[Edge] = field(default_factory=list)
    merge_groups: list[MergeGroup] = field(default_factory=list)
    merge_candidates: list[MergeCandidate] = field(default_factory=list)
    alias_conflicts: list[AliasConflict] = field(default_factory=list)


def _merged_node_id(work_id: str, node: Node, norm_name: str) -> str:
    digest = hashlib.sha256(f"{node.kind.value}|{norm_name}".encode("utf-8")).hexdigest()[:10]
    return f"{work_id}_{node.kind.value.lower()}_{digest}"


def _merge_members(work_id: str, members: list[Node]) -> Node:
    """合并同名候选：规范名取最高频（平票取最长），别名取并集，证据取并集。"""
    name_freq: dict[str, int] = {}
    for m in members:
        name_freq[m.canonical_name] = name_freq.get(m.canonical_name, 0) + 1
    canonical = max(name_freq, key=lambda n: (name_freq[n], len(n)))

    aliases: list[str] = []
    spans: list[str] = []
    for m in members:
        for a in [m.canonical_name, *m.aliases]:
            if normalize_name(a) != normalize_name(canonical) and a not in aliases:
                aliases.append(a)
        spans.extend(s for s in m.source_spans if s not in spans)

    best = max(members, key=lambda m: m.confidence)
    description = max(
        (m.description for m in members if m.description), key=len, default=None
    )
    exact = any(m.attributes.get("evidence_match") == "exact" for m in members)
    return best.model_copy(
        update={
            "id": _merged_node_id(work_id, best, normalize_name(canonical)),
            "canonical_name": canonical,
            "aliases": aliases,
            "description": description,
            "source_spans": spans,
            "attributes": {
                **best.attributes,
                "evidence_match": "exact" if exact else "fallback",
                "support_count": len(members),
            },
        }
    )


def _find_merge_candidates(nodes: list[Node]) -> list[MergeCandidate]:
    """模糊合并候选发现。blocking：同类型 + 名称首字符（含别名键）。"""
    blocks: dict[tuple[str, str], list[Node]] = {}
    for node in nodes:
        keys = {normalize_name(node.canonical_name)[:1]}
        keys |= {normalize_name(a)[:1] for a in node.aliases if a}
        for key in keys:
            blocks.setdefault((node.kind.value, key), []).append(node)

    seen_pairs: set[tuple[str, str]] = set()
    candidates: list[MergeCandidate] = []
    for block in blocks.values():
        for i in range(len(block)):
            for j in range(i + 1, len(block)):
                a, b = block[i], block[j]
                pair = (min(a.id, b.id), max(a.id, b.id))
                if pair in seen_pairs:
                    continue
                na, nb = normalize_name(a.canonical_name), normalize_name(b.canonical_name)
                names_a = {na} | {normalize_name(x) for x in a.aliases}
                names_b = {nb} | {normalize_name(x) for x in b.aliases}

                reason = None
                similarity = 0.0
                if names_a & names_b:
                    reason, similarity = "alias_overlap", 1.0
                elif (na in nb or nb in na) and min(len(na), len(nb)) >= 2:
                    reason, similarity = "name_containment", min(len(na), len(nb)) / max(len(na), len(nb))
                elif a.kind != NodeKind.EVENT:
                    # 事件名为「主体+动作」结构，共享主语前缀会让字符串相似度
                    # 过度触发（实测：勘测土地 vs 观测星体 误报 0.82），故 Event 不用此信号
                    ratio = SequenceMatcher(None, na, nb).ratio()
                    if ratio >= _FUZZY_SIMILARITY:
                        reason, similarity = "string_similarity", ratio
                if reason:
                    seen_pairs.add(pair)
                    candidates.append(
                        MergeCandidate(
                            node_ids=[a.id, b.id],
                            names=[a.canonical_name, b.canonical_name],
                            reason=reason,
                            similarity=round(similarity, 3),
                        )
                    )
    return candidates


def align(work_id: str, nodes: list[Node], edges: list[Edge]) -> AlignmentResult:
    result = AlignmentResult()
    if not nodes:
        result.edges = edges
        return result

    # 1) 高置信合并：同类型 + 规范化名称完全相等
    uf = UnionFind()
    by_key: dict[tuple[str, str], str] = {}  # (kind, norm_name) -> 代表候选 id
    for node in nodes:
        key = (node.kind.value, normalize_name(node.canonical_name))
        if key in by_key:
            uf.union(by_key[key], node.id)
        else:
            by_key[key] = node.id

    groups: dict[str, list[Node]] = {}
    for node in nodes:
        groups.setdefault(uf.find(node.id), []).append(node)

    id_map: dict[str, str] = {}
    merged_nodes: list[Node] = []
    for members in groups.values():
        merged = _merge_members(work_id, members)
        merged_nodes.append(merged)
        for m in members:
            id_map[m.id] = merged.id
        if len(members) > 1:
            result.merge_groups.append(
                MergeGroup(
                    merged_id=merged.id,
                    member_ids=[m.id for m in members],
                    canonical_name=merged.canonical_name,
                )
            )

    # 2) 别名冲突保护：别名撞上其他实体的规范名 → 删别名、双方标记歧义
    canonical_index = {
        (n.kind.value, normalize_name(n.canonical_name)): n.id for n in merged_nodes
    }
    ambiguous_ids: set[str] = set()
    cleaned_nodes: list[Node] = []
    for node in merged_nodes:
        kept_aliases: list[str] = []
        for alias in node.aliases:
            other = canonical_index.get((node.kind.value, normalize_name(alias)))
            if other is not None and other != node.id:
                result.alias_conflicts.append(AliasConflict(node.id, alias, other))
                ambiguous_ids.update({node.id, other})
            else:
                kept_aliases.append(alias)
        cleaned_nodes.append(node.model_copy(update={"aliases": kept_aliases}))

    # 3) 模糊合并候选（不合并，标记歧义参与置信度罚分）
    result.merge_candidates = _find_merge_candidates(cleaned_nodes)
    for candidate in result.merge_candidates:
        ambiguous_ids.update(candidate.node_ids)

    result.nodes = [
        n.model_copy(update={"attributes": {**n.attributes, "ambiguous": True}})
        if n.id in ambiguous_ids
        else n
        for n in cleaned_nodes
    ]

    # 4) 边重映射 + 全局去重（跨 chunk 同一关系累计支持次数）
    remapped: list[Edge] = []
    for edge in edges:
        source = id_map.get(edge.source_id, edge.source_id)
        target = id_map.get(edge.target_id, edge.target_id)
        if source == target:
            continue  # 合并后产生的自环丢弃
        remapped.append(edge.model_copy(update={"source_id": source, "target_id": target}))
    result.edges = dedup_edges(remapped)
    return result
