"""Model-provider registry used by the PAGE-RAG algorithmic workflows."""

import json
from typing import Literal

from algorithm.common.exceptions import ConfigurationError
from infrastructure.config import Settings, get_settings
from infrastructure.llm.providers.openai_compatible import (
    OpenAICompatibleChatModel,
    OpenAICompatibleEmbeddingModel,
    OpenAICompatibleReranker,
)

_PROVIDERS = ("openai_compat", "local")
ModelRole = Literal["small", "large"]


def _parse_extra(raw: str, provider: str) -> dict:
    if not raw:
        return {}
    try:
        extra = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ConfigurationError(f"Provider {provider} extra_payload is not valid JSON: {exc}") from exc
    if not isinstance(extra, dict):
        raise ConfigurationError(f"Provider {provider} extra_payload must be a JSON object")
    return extra


def _provider_config(settings: Settings, provider: str) -> dict:
    if provider == "openai_compat":
        base_url, base_key = settings.openai_compat_base_url, settings.openai_compat_api_key

        def role(url: str, key: str, model: str, extra: dict | None = None) -> dict:
            return {
                "url": url or base_url,
                "api_key": key or base_key,
                "model": model,
                "extra": extra or {},
            }

        return {
            "small": role(
                settings.openai_compat_small_url,
                settings.openai_compat_small_api_key,
                settings.openai_compat_small_model,
                _parse_extra(settings.openai_compat_small_extra_payload, provider),
            ),
            "large": role(
                settings.openai_compat_large_url,
                settings.openai_compat_large_api_key,
                settings.openai_compat_large_model,
                _parse_extra(settings.openai_compat_large_extra_payload, provider),
            ),
            "embedding": role(
                settings.openai_compat_embedding_url,
                settings.openai_compat_embedding_api_key,
                settings.openai_compat_embedding_model,
            ),
            "reranker": role(
                settings.openai_compat_reranker_url,
                settings.openai_compat_reranker_api_key,
                settings.openai_compat_reranker_model,
            ),
        }
    if provider == "local":
        base = {"url": settings.local_base_url, "api_key": settings.local_api_key, "extra": {}}
        return {
            "small": {**base, "model": settings.local_chat_model},
            "large": {**base, "model": settings.local_chat_model},
            "embedding": {**base, "model": settings.local_embedding_model},
            "reranker": {**base, "model": ""},
        }
    raise ConfigurationError(f"Unknown provider: {provider}. Available providers: {_PROVIDERS}")


def get_chat_model(
    role: ModelRole = "small",
    provider: str | None = None,
    settings: Settings | None = None,
) -> OpenAICompatibleChatModel:
    settings = settings or get_settings()
    provider = provider or settings.default_provider
    config = _provider_config(settings, provider)[role]
    if not config["url"] or not config["model"]:
        raise ConfigurationError(f"Provider {provider} is missing the {role} URL or model")
    return OpenAICompatibleChatModel(
        provider_name=provider,
        base_url=config["url"],
        api_key=config["api_key"],
        model=config["model"],
        extra_payload=config["extra"],
        json_object_mode=settings.openai_compat_json_object_mode,
    )


def get_embedding_model(
    provider: str | None = None, settings: Settings | None = None
) -> OpenAICompatibleEmbeddingModel:
    settings = settings or get_settings()
    provider = provider or settings.default_provider
    config = _provider_config(settings, provider)["embedding"]
    if not config["url"] or not config["model"]:
        raise ConfigurationError(f"Provider {provider} is missing the embedding URL or model")
    return OpenAICompatibleEmbeddingModel(
        provider_name=provider,
        base_url=config["url"],
        api_key=config["api_key"],
        model=config["model"],
    )


def get_reranker(
    provider: str | None = None, settings: Settings | None = None
) -> OpenAICompatibleReranker | None:
    settings = settings or get_settings()
    provider = provider or settings.default_provider
    config = _provider_config(settings, provider)["reranker"]
    if not config["url"] or not config["model"]:
        return None
    return OpenAICompatibleReranker(
        provider_name=provider,
        base_url=config["url"],
        api_key=config["api_key"],
        model=config["model"],
    )
