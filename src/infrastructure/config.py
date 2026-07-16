"""应用配置：从环境变量与 .env 文件加载（参见 .env.example）。"""

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Neo4j（Neo4j Desktop 本机实例）
    neo4j_uri: str = "bolt://localhost:7687"
    neo4j_user: str = "neo4j"
    neo4j_password: str = ""
    neo4j_database: str = "neo4j"

    # OpenAI 兼容商业 API（DeepSeek / Qwen / MiMo 等）
    # 共享端点：未给某角色单独配 URL/KEY 时回退到这两个（同一提供商时只填这一组即可）
    openai_compat_base_url: str = ""
    openai_compat_api_key: str = ""
    # 双模型路线（核心规格 §2）：small = 批量抽取/画像的小 LLM，large = 裁决/复杂规划的强推理 LLM
    openai_compat_large_model: str = ""
    openai_compat_small_model: str = ""
    openai_compat_embedding_model: str = ""
    openai_compat_reranker_model: str = ""  # cross-encoder 重排（P1.2-② 用，如 BAAI/bge-reranker-v2-m3）
    # 按角色独立端点（可选，留空回退共享 base_url/api_key）——支持 chat 与 embedding/reranker
    # 分属不同提供商（如 chat 用 MiMo、embedding/reranker 仍用 SiliconFlow，P1.7）
    openai_compat_large_url: str = ""
    openai_compat_large_api_key: str = ""
    openai_compat_small_url: str = ""
    openai_compat_small_api_key: str = ""
    openai_compat_embedding_url: str = ""
    openai_compat_embedding_api_key: str = ""
    openai_compat_reranker_url: str = ""
    openai_compat_reranker_api_key: str = ""
    # 附加到 chat 请求体的 JSON（厂家专有参数，如 Qwen 的 {"enable_thinking": false}）
    openai_compat_small_extra_payload: str = ""
    openai_compat_large_extra_payload: str = ""
    # 结构化输出是否发送 response_format={"type":"json_object"}。多数端点支持；
    # MiMo 等推理模型开启后会跑飞（finish_reason=length），需设为 false（P1.7）。
    openai_compat_json_object_mode: bool = True
    # 本地推理（Ollama / vLLM 的 OpenAI 兼容端点）；单一 chat 模型，large/small 角色均映射到它
    local_base_url: str = "http://localhost:11434/v1"
    local_api_key: str = "ollama"
    local_chat_model: str = ""
    local_embedding_model: str = ""

    # 默认使用的 Provider：openai_compat 或 local
    default_provider: str = "openai_compat"

    # 向量索引维度（bge-m3 = 1024；更换 embedding 模型时需同步重建索引）
    embedding_dim: int = 1024


@lru_cache
def get_settings() -> Settings:
    return Settings()
