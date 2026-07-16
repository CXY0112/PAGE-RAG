"""GLOBAL 检索（P1.6c）：主题/全局题 → 相关社区摘要 → 综合回答。

定位：纯向量 RAG 与 LOCAL 邻域都答不了"这本书的主题""家族的共同宿命"这类全局综合题，
因为答案不在某条 span 或某个邻域，而在跨全书的结构归纳里。GLOBAL 用社区分层摘要作证据：
问题 → 向量召回相关社区摘要（map）→ 大模型综合（reduce）。引用粒度是社区主题。
"""

from typing import Protocol

from algorithm.common.models import EvidenceSpan
from algorithm.query.evidence_grounding import GroundedEvidence
from infrastructure.llm.base import EmbeddingModel


class CommunitySearcher(Protocol):
    def vector_search_communities(self, vector: list[float], work_id: str, limit: int = 5) -> list[dict]: ...


async def global_evidence(
    question: str,
    work_id: str,
    searcher: CommunitySearcher,
    embedder: EmbeddingModel,
    top_k: int = 6,
) -> list[GroundedEvidence]:
    """召回 top_k 相关社区摘要，包装成可引用证据（引用粒度 = 社区主题）。"""
    vector = (await embedder.embed([question]))[0]
    communities = searcher.vector_search_communities(vector, work_id, limit=top_k)
    grounded: list[GroundedEvidence] = []
    for c in communities:
        text = c.get("text") or c.get("summary") or ""
        if not text:
            continue
        grounded.append(
            GroundedEvidence(
                citation_id=len(grounded) + 1,
                span=EvidenceSpan(
                    id=c["id"],
                    chapter_id=f"community_{c.get('community_id')}",
                    char_start=0,
                    char_end=len(text),
                    text_hash="sha256:community",
                    evidence_text=text,
                ),
                related=[c.get("title", "")],
                sources=["community"],
            )
        )
    return grounded
