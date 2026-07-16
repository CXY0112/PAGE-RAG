"""构图 Use Case：构建实体图、社区结构与全书主题索引。"""

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from algorithm.common.enums import DiscourseMode, WorkStatus
from algorithm.common.language import detect_language
from algorithm.construction.community import detect_communities
from algorithm.construction.community_summary import summarize_communities
from algorithm.construction.extraction import ExtractionCache
from algorithm.construction.pipeline import BuildReport, build_graph
from infrastructure.config import get_settings
from infrastructure.llm.registry import get_chat_model, get_embedding_model
from infrastructure.neo4j.repository import Neo4jRepository

DEFAULT_CACHE_DIR = "data/cache/extraction"
ProgressReporter = Callable[[int, str], None]


@dataclass
class FullBuildReport:
    """产品侧一次“开始构图”的完整产物，而非只写入实体关系。"""

    graph: BuildReport
    community_count: int = 0
    summarized_communities: int = 0
    community_nodes: int = 0
    community_embeddings: int = 0
    community_modularity: float = 0.0
    isolated_entities: int = 0


async def build_graph_use_case(
    path: str | Path,
    work_id: str,
    work_status: WorkStatus,
    discourse_modes: list[DiscourseMode] | None = None,
    *,
    max_chunks: int | None = None,
    skip_embeddings: bool = False,
    concurrency: int = 16,
    progress: ProgressReporter | None = None,
) -> FullBuildReport:
    """Build the evidence graph and its community-level navigation layer.

    Community detection is local graph computation.  Only summaries and their
    embeddings require model calls, and only for non-trivial communities.
    """
    if progress:
        progress(8, "正在解析正文并抽取实体关系…")
    settings = get_settings()
    repo = Neo4jRepository.from_settings(settings)
    chat = get_chat_model("small", settings=settings)
    embedder = None if skip_embeddings else get_embedding_model(settings=settings)
    try:
        graph = await build_graph(
            path=path,
            work_id=work_id,
            work_status=work_status,
            discourse_modes=discourse_modes,
            chat=chat,
            writer=repo,
            embedder=embedder,
            cache=ExtractionCache(DEFAULT_CACHE_DIR),
            embedding_dim=settings.embedding_dim,
            concurrency=concurrency,
            max_chunks=max_chunks,
        )

        if progress:
            progress(66, "正在划分知识社区…")
        node_ids, edges = repo.export_entity_graph(work_id)
        communities = detect_communities(node_ids, edges)
        repo.set_community_ids(work_id, communities.assignment)

        if progress:
            progress(76, "正在生成社区主题摘要…")
        community_inputs = repo.community_members(work_id, min_size=5)
        summaries = []
        if community_inputs:
            sample = " ".join(
                entity["name"]
                for community in community_inputs[:5]
                for entity in community["entities"][:10]
            )
            language = detect_language(sample)
            summaries = await summarize_communities(chat, community_inputs, language=language)

        if progress:
            progress(92, "正在建立社区摘要索引…")
        repo.delete_communities(work_id)
        rows = [
            {
                "community_id": summary.community_id,
                "title": summary.title,
                "summary": summary.summary,
                "text": summary.text,
                "key_entities": summary.key_entities,
                "member_count": summary.member_count,
            }
            for summary in summaries
        ]
        community_nodes = repo.upsert_communities(work_id, rows)
        community_embeddings = 0
        if summaries and embedder is not None:
            vectors = await embedder.embed([summary.text for summary in summaries])
            items = [
                (f"{work_id}_community_{summary.community_id}", vector)
                for summary, vector in zip(summaries, vectors)
            ]
            community_embeddings = repo.set_node_embeddings(items)

        if progress:
            progress(98, "正在校验全书脉络…")
        return FullBuildReport(
            graph=graph,
            community_count=communities.num_communities,
            summarized_communities=len(summaries),
            community_nodes=community_nodes,
            community_embeddings=community_embeddings,
            community_modularity=communities.modularity,
            isolated_entities=communities.isolated,
        )
    finally:
        repo.close()
