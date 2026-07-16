"""OpenAI 兼容端点适配器：覆盖商业 API（DeepSeek/Qwen 等）与本地推理（Ollama/vLLM）。

职责仅限核心规格 §7 列出的范围：消息格式、鉴权、结构化输出差异、
Token 统计、重试与限流、错误归一化。不包含任何业务逻辑。
"""

import asyncio
import json

import httpx
from pydantic import BaseModel, ValidationError

from algorithm.common.exceptions import ProviderError, StructuredOutputError
from infrastructure.llm.base import Message, ModelResponse, RankedDocument, TokenUsage

_RETRYABLE_STATUS = {429, 500, 502, 503, 504}


def _extract_json(text: str) -> str:
    """容错提取 JSON：剥掉 markdown 代码围栏与前后杂讯。"""
    text = text.strip()
    if text.startswith("```"):
        first_newline = text.find("\n")
        text = text[first_newline + 1 :] if first_newline != -1 else text
        if text.rstrip().endswith("```"):
            text = text.rstrip()[:-3]
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end > start:
        return text[start : end + 1]
    return text.strip()


class _OpenAICompatBase:
    def __init__(
        self,
        provider_name: str,
        base_url: str,
        api_key: str,
        model: str,
        timeout: float = 300.0,  # 密集 chunk 的结构化输出实测可达 200s+，120s 会误判为网络错误
        max_retries: int = 3,
        extra_payload: dict | None = None,
        json_object_mode: bool = True,
        transport: httpx.AsyncBaseTransport | None = None,
    ):
        self.provider_name = provider_name
        self.model = model
        self.max_retries = max_retries
        self.extra_payload = extra_payload or {}
        # 是否对结构化输出发送 response_format={"type":"json_object"}。
        # 多数 OpenAI 兼容端点支持；但部分推理模型（如 MiMo）开启后会跑飞到
        # finish_reason=length。关闭时仅靠提示词内嵌的 Schema + _extract_json 兜底（P1.7）。
        self.json_object_mode = json_object_mode
        self.rate_limit_hits = 0  # 累计 429 次数（并发调优与运维观测）
        self._client = httpx.AsyncClient(
            base_url=base_url.rstrip("/"),
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=timeout,
            transport=transport,
        )

    async def _post(self, path: str, payload: dict) -> dict:
        """带退避重试的 POST；网络错误与可重试状态码归一化为 ProviderError。"""
        last_error: ProviderError | None = None
        for attempt in range(self.max_retries + 1):
            try:
                resp = await self._client.post(path, json=payload)
            except httpx.HTTPError as exc:
                last_error = ProviderError(self.provider_name, f"网络错误: {exc}", retryable=True)
            else:
                if resp.status_code == 200:
                    return resp.json()
                if resp.status_code == 429:
                    self.rate_limit_hits += 1
                retryable = resp.status_code in _RETRYABLE_STATUS
                last_error = ProviderError(
                    self.provider_name,
                    f"HTTP {resp.status_code}: {resp.text[:300]}",
                    status_code=resp.status_code,
                    retryable=retryable,
                )
                if not retryable:
                    raise last_error
            if attempt < self.max_retries:
                if last_error.status_code == 429:
                    # TPM 滑动窗口饱和需要更长冷却（thinking 单请求即 30-80s 级）
                    await asyncio.sleep(min(15 * (attempt + 1), 45))
                else:
                    await asyncio.sleep(min(2**attempt, 8))
        assert last_error is not None
        raise last_error

    async def aclose(self) -> None:
        await self._client.aclose()


class OpenAICompatibleChatModel(_OpenAICompatBase):
    """实现 ChatModel 协议。"""

    async def generate(
        self,
        messages: list[Message],
        response_schema: type[BaseModel] | None = None,
        temperature: float = 0.2,
        max_tokens: int = 2048,
    ) -> ModelResponse:
        payload_messages = [m.model_dump() for m in messages]
        if response_schema is not None:
            schema_hint = json.dumps(response_schema.model_json_schema(), ensure_ascii=False)
            payload_messages.append(
                {
                    "role": "user",
                    "content": f"只输出一个符合以下 JSON Schema 的 JSON 对象，不要输出其他内容：\n{schema_hint}",
                }
            )

        usage = TokenUsage()
        schema_retries = 2 if response_schema is not None else 0
        last_validation_error = ""
        for attempt in range(schema_retries + 1):
            payload = {
                "model": self.model,
                "messages": payload_messages,
                "temperature": temperature,
                "max_tokens": max_tokens,
                **self.extra_payload,
            }
            if response_schema is not None and self.json_object_mode:
                payload["response_format"] = {"type": "json_object"}

            data = await self._post("/chat/completions", payload)
            raw_usage = data.get("usage") or {}
            usage = TokenUsage(
                prompt_tokens=usage.prompt_tokens + raw_usage.get("prompt_tokens", 0),
                completion_tokens=usage.completion_tokens + raw_usage.get("completion_tokens", 0),
            )
            choice = data["choices"][0]
            content = choice["message"]["content"] or ""
            if response_schema is not None and choice.get("finish_reason") == "length":
                # 输出被 max_tokens 截断，重试同参数无意义，标记 truncated 让调用方升级预算
                raise StructuredOutputError(
                    self.provider_name,
                    f"输出被 max_tokens={max_tokens} 截断（finish_reason=length），请增大预算",
                    truncated=True,
                )

            if response_schema is None:
                return ModelResponse(content=content, usage=usage, model=self.model, retries=attempt)

            try:
                parsed = response_schema.model_validate_json(_extract_json(content))
                return ModelResponse(
                    content=content, parsed=parsed, usage=usage, model=self.model, retries=attempt
                )
            except (ValidationError, json.JSONDecodeError) as exc:
                last_validation_error = str(exc)[:500]
                payload_messages.append({"role": "assistant", "content": content})
                payload_messages.append(
                    {
                        "role": "user",
                        "content": f"上面的输出未通过 Schema 校验：{last_validation_error}\n请重新只输出合法 JSON。",
                    }
                )

        raise StructuredOutputError(
            self.provider_name,
            f"结构化输出校验失败（{schema_retries + 1} 次尝试）: {last_validation_error}",
        )


class OpenAICompatibleEmbeddingModel(_OpenAICompatBase):
    """实现 EmbeddingModel 协议。"""

    async def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        data = await self._post("/embeddings", {"model": self.model, "input": texts})
        items = sorted(data["data"], key=lambda d: d.get("index", 0))
        return [item["embedding"] for item in items]


class OpenAICompatibleReranker(_OpenAICompatBase):
    """实现 Reranker 协议（cross-encoder 重排，如 BAAI/bge-reranker-v2-m3）。

    端点 /rerank，返回 results[{index, relevance_score}]，按相关度降序回 top_k。
    """

    async def rerank(
        self, query: str, documents: list[str], top_k: int
    ) -> list[RankedDocument]:
        if not documents:
            return []
        data = await self._post(
            "/rerank",
            {
                "model": self.model,
                "query": query,
                "documents": documents,
                "top_n": min(top_k, len(documents)),
            },
        )
        ranked = [
            RankedDocument(
                index=r["index"],
                score=r.get("relevance_score", r.get("score", 0.0)),
                document=r.get("document", {}).get("text", "")
                if isinstance(r.get("document"), dict)
                else (r.get("document") or documents[r["index"]]),
            )
            for r in data.get("results", [])
        ]
        ranked.sort(key=lambda d: -d.score)
        return ranked[:top_k]
