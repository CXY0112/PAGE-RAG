"""连载增量构图 Use Case（P2.1）：组合基础设施调用 incremental_update.build_release。

与 build_graph_use_case 平行；repo 同时充当 writer 与 reader（增量需读既有图谱做跨 release 合并）。
"""

from pathlib import Path

from algorithm.common.enums import DiscourseMode
from algorithm.construction.extraction import ExtractionCache
from algorithm.construction.incremental_update import ReleaseReport, build_release
from infrastructure.config import get_settings
from infrastructure.llm.registry import get_chat_model, get_embedding_model
from infrastructure.neo4j.repository import Neo4jRepository

DEFAULT_CACHE_DIR = "data/cache/extraction"


async def build_release_use_case(
    path: str | Path,
    work_id: str,
    release_id: str,
    chapter_indices: list[int],
    *,
    discourse_modes: list[DiscourseMode] | None = None,
    skip_embeddings: bool = False,
    concurrency: int = 16,
) -> ReleaseReport:
    settings = get_settings()
    repo = Neo4jRepository.from_settings(settings)
    chat = get_chat_model("small", settings=settings)
    embedder = None if skip_embeddings else get_embedding_model(settings=settings)
    try:
        return await build_release(
            path=path,
            work_id=work_id,
            release_id=release_id,
            chapter_indices=chapter_indices,
            chat=chat,
            writer=repo,
            reader=repo,
            discourse_modes=discourse_modes,
            embedder=embedder,
            cache=ExtractionCache(DEFAULT_CACHE_DIR),
            embedding_dim=settings.embedding_dim,
            concurrency=concurrency,
        )
    finally:
        repo.close()
