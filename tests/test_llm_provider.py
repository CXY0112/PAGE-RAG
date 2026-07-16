"""Offline tests for the OpenAI-compatible adapters used by PAGE-RAG."""

import json

import httpx
import pytest
from pydantic import BaseModel

from algorithm.common.exceptions import ConfigurationError, ProviderError, StructuredOutputError
from infrastructure.config import Settings
from infrastructure.llm.base import ChatModel, EmbeddingModel, Message
from infrastructure.llm.providers.openai_compatible import (
    OpenAICompatibleChatModel,
    OpenAICompatibleEmbeddingModel,
)
from infrastructure.llm.registry import get_chat_model, get_embedding_model


class ConceptOutput(BaseModel):
    name: str
    definition: str


def _chat_response(content: str) -> dict:
    return {"choices": [{"message": {"role": "assistant", "content": content}}]}


def _chat(handler) -> OpenAICompatibleChatModel:
    return OpenAICompatibleChatModel(
        provider_name="test",
        base_url="http://test/v1",
        api_key="test-key",
        model="test-model",
        transport=httpx.MockTransport(handler),
        max_retries=1,
    )


async def test_structured_chat_parses_schema():
    payload = json.dumps({"name": "opportunity cost", "definition": "best forgone alternative"})

    def handler(request: httpx.Request) -> httpx.Response:
        assert json.loads(request.content)["response_format"] == {"type": "json_object"}
        return httpx.Response(200, json=_chat_response(payload))

    response = await _chat(handler).generate(
        [Message(role="user", content="extract a concept")], response_schema=ConceptOutput
    )
    assert response.parsed == ConceptOutput(name="opportunity cost", definition="best forgone alternative")


async def test_provider_error_is_normalized():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, text="bad key")

    with pytest.raises(ProviderError) as error:
        await _chat(handler).generate([Message(role="user", content="hello")])
    assert error.value.status_code == 401
    assert not error.value.retryable


async def test_invalid_structured_output_retries_then_fails():
    with pytest.raises(StructuredOutputError):
        await _chat(lambda request: httpx.Response(200, json=_chat_response("not JSON"))).generate(
            [Message(role="user", content="extract")], response_schema=ConceptOutput
        )


async def test_embedding_restores_provider_indices():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"data": [
            {"index": 1, "embedding": [0.2]},
            {"index": 0, "embedding": [0.1]},
        ]})

    model = OpenAICompatibleEmbeddingModel(
        provider_name="test",
        base_url="http://test/v1",
        api_key="test-key",
        model="embedding-model",
        transport=httpx.MockTransport(handler),
    )
    assert await model.embed(["first", "second"]) == [[0.1], [0.2]]


def _settings(**overrides) -> Settings:
    base = {
        "_env_file": None,
        "openai_compat_base_url": "https://api.example.com/v1",
        "openai_compat_api_key": "test-key",
        "openai_compat_small_model": "small-model",
        "openai_compat_large_model": "large-model",
        "openai_compat_embedding_model": "embedding-model",
        "local_chat_model": "local-chat",
        "local_embedding_model": "local-embedding",
    }
    base.update(overrides)
    return Settings(**base)


def test_registry_builds_the_required_algorithm_roles():
    settings = _settings()
    for provider in ("openai_compat", "local"):
        assert isinstance(get_chat_model("small", provider=provider, settings=settings), ChatModel)
        assert isinstance(get_embedding_model(provider=provider, settings=settings), EmbeddingModel)


def test_registry_rejects_missing_core_configuration():
    with pytest.raises(ConfigurationError):
        get_chat_model("small", settings=_settings(openai_compat_base_url=""))
    with pytest.raises(ConfigurationError):
        get_chat_model("large", settings=_settings(openai_compat_large_model=""))
