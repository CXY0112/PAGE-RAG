"""问答 Use Case：组合基础设施调用查询管线。回答用强推理模型（large 角色）。"""

from algorithm.common.enums import RetrievalMode
from algorithm.query.pipeline import QueryResult, ask
from infrastructure.config import get_settings
from infrastructure.llm.registry import (
    get_chat_model,
    get_embedding_model,
    get_reranker,
)
from infrastructure.llm.base import Message
from infrastructure.neo4j.repository import Neo4jRepository


async def ask_question_use_case(
    question: str,
    work_id: str,
    *,
    top_k_entities: int = 5,
    max_hops: int = 2,
    max_spans: int = 12,
    use_reranker: bool = False,  # 静态开关（无路由时）：是否对所有题启用 reranker
    enable_paths: bool = False,  # 静态开关（无路由时）：是否对 ≥2 锚点题启用 path
    use_router: bool = True,  # P1.2-④：默认按问句类型路由 path/reranker（地板始终在线）
    mode: RetrievalMode = RetrievalMode.LOCAL,  # P1.6c：GLOBAL = 社区摘要综合（主题/全局题）
    visible_until_chapter: int | None = None,  # 限制到可见的章节范围；None=全书
    conversation_history: list[Message] | None = None,
) -> QueryResult:
    settings = get_settings()
    repo = Neo4jRepository.from_settings(settings)
    try:
        return await ask(
            question,
            work_id,
            reader=repo,
            chat=get_chat_model("large", settings=settings),
            embedder=get_embedding_model(settings=settings),
            top_k_entities=top_k_entities,
            max_hops=max_hops,
            max_spans=max_spans,
            # 路由开启时也需提供 reranker 实例（由路由按题决定是否用）
            reranker=get_reranker(settings=settings) if (use_reranker or use_router) else None,
            enable_paths=enable_paths,
            use_router=use_router,
            mode=mode,
            visible_until_chapter=visible_until_chapter,
            conversation_history=conversation_history,
        )
    finally:
        repo.close()
