"""模型最小协议（核心规格 §7）：业务代码只依赖这些 Protocol，不依赖厂家 SDK。"""

from typing import Protocol, runtime_checkable

from pydantic import BaseModel, Field


class Message(BaseModel):
    role: str  # system / user / assistant
    content: str


class TokenUsage(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


class ModelResponse(BaseModel):
    content: str
    parsed: BaseModel | None = None  # response_schema 校验后的结构化结果
    usage: TokenUsage = Field(default_factory=TokenUsage)
    model: str = ""
    retries: int = 0


class RankedDocument(BaseModel):
    index: int  # 在输入 documents 中的下标
    score: float
    document: str


@runtime_checkable
class ChatModel(Protocol):
    async def generate(
        self,
        messages: list[Message],
        response_schema: type[BaseModel] | None = None,
        temperature: float = 0.2,
        max_tokens: int = 2048,
    ) -> ModelResponse: ...


@runtime_checkable
class EmbeddingModel(Protocol):
    async def embed(self, texts: list[str]) -> list[list[float]]: ...


@runtime_checkable
class Reranker(Protocol):
    async def rerank(
        self,
        query: str,
        documents: list[str],
        top_k: int,
    ) -> list[RankedDocument]: ...
