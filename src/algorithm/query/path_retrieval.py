"""路径检索（P1.2-③/⑤b）：锚点实体间的连接路径，作为多跳/关系题的推理证据。

P1.2-⑤b 语义路径选择（解决"shortestPath 问题无关"缺陷）：
- 枚举锚点间**多条候选路径**（不止最短）；
- 按**问题语义**对候选路径排序（reranker 是其真正归宿——每条路径是自包含推理单元，
  要的就是最切题的一条，无 span 那种多条互补问题），取 top-k；
- 这样"同实体对、不同角度"能选出不同路径。

产出：reasoning hints（串行化路径，喂回答模型当脚手架）+ path span（路径边证据，加法注入融合）。
"""

import math
from dataclasses import dataclass, field
from typing import Protocol

from infrastructure.llm.base import EmbeddingModel, Reranker


class PathSearcher(Protocol):
    def paths_between(
        self,
        work_id: str,
        anchor_ids: list[str],
        max_len: int = 3,
        candidate_limit: int = 25,
        release_ids: list[str] | None = None,
    ) -> list[dict]: ...


@dataclass
class PathResult:
    hints: list[str] = field(default_factory=list)  # 选中路径串行化，作为 reasoning hint
    span_ids: list[str] = field(default_factory=list)  # 选中路径边证据 span（有序去重）
    candidates: int = 0  # 候选路径数（可观测：语义选路从多少条里选）


def _verbalize(path: dict) -> str:
    """节点名与边交替串成推理链；带 surface_relation 让 cross-encoder 有更多语义可匹配。"""
    names = path.get("node_names") or []
    rels = path.get("rels") or []
    parts = [names[0]] if names else []
    for i, rel in enumerate(rels):
        nxt = names[i + 1] if i + 1 < len(names) else ""
        surf = rel.get("surface_relation")
        label = f"{rel.get('relation', '')}" + (f"/{surf}" if surf else "")
        parts.append(f"-[{label}]-> {nxt}")
    return " ".join(parts)


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a)) or 1.0
    nb = math.sqrt(sum(y * y for y in b)) or 1.0
    return dot / (na * nb)


async def find_paths(
    question: str,
    anchor_ids: list[str],
    work_id: str,
    searcher: PathSearcher,
    reranker: Reranker | None = None,
    embedder: EmbeddingModel | None = None,
    max_len: int = 3,
    candidate_limit: int = 25,
    top_paths: int = 3,
    as_of_releases: list[str] | None = None,
) -> PathResult:
    """枚举候选路径 → 按问题语义选 top_paths → 推理链 hints + 路径 span。"""
    if len(anchor_ids) < 2:
        return PathResult()
    candidates = searcher.paths_between(
        work_id,
        anchor_ids,
        max_len=max_len,
        candidate_limit=candidate_limit,
        release_ids=as_of_releases,
    )

    # 去重：allShortestPaths/枚举常返回同一节点序列的重复路径
    seen: set = set()
    uniq: list[dict] = []
    for p in candidates:
        key = tuple(p.get("node_names") or [])
        if key and key not in seen:
            seen.add(key)
            uniq.append(p)
    if not uniq:
        return PathResult(candidates=0)

    verbalized = [_verbalize(p) for p in uniq]

    # 语义选路：reranker 优先（最切题），其次向量余弦，最后退回最短优先
    if reranker is not None and len(uniq) > 1:
        ranked = await reranker.rerank(question, verbalized, top_k=top_paths)
        chosen = [uniq[r.index] for r in ranked]
    elif embedder is not None and len(uniq) > 1:
        qv = (await embedder.embed([question]))[0]
        pvs = await embedder.embed(verbalized)
        order = sorted(range(len(uniq)), key=lambda i: -_cosine(qv, pvs[i]))
        chosen = [uniq[i] for i in order[:top_paths]]
    else:
        chosen = uniq[:top_paths]  # 退路：已按长度升序，取最短几条

    hints: list[str] = []
    span_ids: list[str] = []
    seen_span: set = set()
    for path in chosen:
        text = _verbalize(path)
        if text:
            hints.append(text)
        for rel in path.get("rels") or []:
            for sid in rel.get("source_spans") or []:
                if sid not in seen_span:
                    seen_span.add(sid)
                    span_ids.append(sid)
    return PathResult(hints=hints, span_ids=span_ids, candidates=len(uniq))
