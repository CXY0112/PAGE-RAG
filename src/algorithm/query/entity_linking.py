"""查询实体链接：问题 → 全文 + 向量混合召回 → Weighted RRF 融合（核心规格 §4.3）。

全文检索对精确名打分高、向量检索补语义改写——M7 实测短查询的向量排序偏弱，
因此全文权重高于向量。
"""

import re
from dataclasses import dataclass
from typing import Protocol

from algorithm.common.scoring import weighted_rrf
from infrastructure.llm.base import EmbeddingModel

# Lucene 语法特殊字符（全文检索的查询串必须清洗，否则解析报错）
_LUCENE_SPECIAL = re.compile(r'[+\-&|!(){}\[\]^"~*?:\\/]')

_RRF_WEIGHTS = {"fulltext": 1.0, "vector": 0.8}


class EntitySearcher(Protocol):
    def fulltext_search_entities(self, query: str, work_id: str, limit: int = 10) -> list[dict]: ...

    def vector_search_entities(self, vector: list[float], work_id: str, limit: int = 10) -> list[dict]: ...


@dataclass
class LinkedEntity:
    id: str
    canonical_name: str
    kind: str
    score: float
    sources: list[str]  # fulltext / vector
    props: dict


def sanitize_fulltext_query(question: str) -> str:
    text = _LUCENE_SPECIAL.sub(" ", question)
    text = re.sub(r"\b(AND|OR|NOT)\b", " ", text)  # Lucene 操作符词
    return re.sub(r"\s+", " ", text).strip()


async def link_entities(
    question: str,
    work_id: str,
    searcher: EntitySearcher,
    embedder: EmbeddingModel | None = None,
    top_k: int = 5,
) -> list[LinkedEntity]:
    rankings: dict[str, list[str]] = {}
    props_by_id: dict[str, dict] = {}

    sanitized = sanitize_fulltext_query(question)
    if sanitized:
        hits = searcher.fulltext_search_entities(sanitized, work_id, limit=top_k * 2)
        rankings["fulltext"] = [h["id"] for h in hits]
        for h in hits:
            props_by_id.setdefault(h["id"], h)

    if embedder is not None:
        vector = (await embedder.embed([question]))[0]
        hits = searcher.vector_search_entities(vector, work_id, limit=top_k * 2)
        rankings["vector"] = [h["id"] for h in hits]
        for h in hits:
            props_by_id.setdefault(h["id"], h)

    fused = weighted_rrf(rankings, weights=_RRF_WEIGHTS)
    linked: list[LinkedEntity] = []
    for entity_id, score in sorted(fused.items(), key=lambda kv: -kv[1])[:top_k]:
        props = props_by_id[entity_id]
        linked.append(
            LinkedEntity(
                id=entity_id,
                canonical_name=props.get("canonical_name", ""),
                kind=props.get("kind", ""),
                score=round(score, 5),
                sources=[s for s, ranking in rankings.items() if entity_id in ranking],
                props=props,
            )
        )
    return linked
