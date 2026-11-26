"""Chat model and embedding factories. Providers are chosen per role in config.yaml."""

from __future__ import annotations

import os
from typing import Protocol

from langchain_core.language_models import BaseChatModel

from .config import Config, ModelRef

# Embedding models trained with task prefixes. Documents and queries get different
# prefixes; without them retrieval quality drops noticeably.
EMBEDDING_PREFIXES: dict[str, tuple[str, str]] = {
    "nomic-embed-text": ("search_document: ", "search_query: "),
}

EMBED_BATCH_SIZE = 32


class ModelError(Exception):
    pass


def model_id(ref: ModelRef) -> str:
    return f"{ref.provider}/{ref.model}"


def _api_key(config: Config, ref: ModelRef) -> str:
    env = config.api_key_env(ref.provider)
    key = os.environ.get(env or "")
    if not key:
        raise ModelError(f"{env} is not set (needed for {model_id(ref)})")
    return key


def _missing(package: str, provider: str) -> ModelError:
    return ModelError(f"{provider} support needs the '{package}' package: pip install {package}")


def chat_model(config: Config, role: str) -> BaseChatModel:
    ref: ModelRef = getattr(config.models, role)
    if ref.provider == "ollama":
        from langchain_ollama import ChatOllama

        kwargs = {}
        if ref.reasoning is not None:
            kwargs["reasoning"] = ref.reasoning
        if ref.max_tokens is not None:
            kwargs["num_predict"] = ref.max_tokens
        return ChatOllama(model=ref.model, base_url=config.ollama.base_url, temperature=0, **kwargs)
    if ref.provider == "anthropic":
        try:
            from langchain_anthropic import ChatAnthropic
        except ImportError as e:
            raise _missing("langchain-anthropic", "Anthropic") from e
        return ChatAnthropic(
            model=ref.model,
            api_key=_api_key(config, ref),
            temperature=0,
            max_tokens=ref.max_tokens or 4096,
        )
    if ref.provider == "openai":
        try:
            from langchain_openai import ChatOpenAI
        except ImportError as e:
            raise _missing("langchain-openai", "OpenAI") from e
        return ChatOpenAI(
            model=ref.model,
            api_key=_api_key(config, ref),
            temperature=0,
            max_tokens=ref.max_tokens,
        )
    if ref.provider == "groq":
        try:
            from langchain_groq import ChatGroq
        except ImportError as e:
            raise _missing("langchain-groq", "Groq") from e
        kwargs = {}
        if ref.reasoning is False:
            # GPT-OSS always reasons ("low" is its minimum); Qwen accepts "none".
            low = "low" if ref.model.startswith("openai/gpt-oss") else "none"
            kwargs["reasoning_effort"] = low
        return ChatGroq(
            model=ref.model,
            api_key=_api_key(config, ref),
            temperature=0,
            max_tokens=ref.max_tokens,
            # The SDK waits out 429s (retry-after <= 60 s); free-tier per-minute
            # token limits need more than the default 2 retries during eval.
            max_retries=6,
            **kwargs,
        )
    if ref.provider == "bedrock":
        try:
            from langchain_aws import ChatBedrockConverse
        except ImportError as e:
            raise _missing("langchain-aws", "Bedrock") from e
        return ChatBedrockConverse(
            model_id=ref.model,
            region_name=config.bedrock.region,
            credentials_profile_name=config.bedrock.profile,
            temperature=0,
            max_tokens=ref.max_tokens,
        )
    raise ModelError(f"unknown provider {ref.provider}")


class Embedder(Protocol):
    id: str

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...

    def dimension(self) -> int: ...


class LangChainEmbedder:
    """Wraps a LangChain embeddings client and applies model-specific prefixes."""

    def __init__(self, client, model: str, id_: str):
        self._client = client
        self.id = id_
        self._doc_prefix, self._query_prefix = EMBEDDING_PREFIXES.get(model, ("", ""))
        self._dimension: int | None = None

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for i in range(0, len(texts), EMBED_BATCH_SIZE):
            batch = [self._doc_prefix + t for t in texts[i : i + EMBED_BATCH_SIZE]]
            vectors.extend(self._client.embed_documents(batch))
        return vectors

    def embed_query(self, text: str) -> list[float]:
        return self._client.embed_query(self._query_prefix + text)

    def dimension(self) -> int:
        if self._dimension is None:
            self._dimension = len(self.embed_query("dimension probe"))
        return self._dimension


def embedder(config: Config) -> Embedder:
    ref = config.models.embeddings
    if ref.provider == "ollama":
        from langchain_ollama import OllamaEmbeddings

        client = OllamaEmbeddings(model=ref.model, base_url=config.ollama.base_url)
    elif ref.provider == "openai":
        try:
            from langchain_openai import OpenAIEmbeddings
        except ImportError as e:
            raise _missing("langchain-openai", "OpenAI") from e
        client = OpenAIEmbeddings(model=ref.model, api_key=_api_key(config, ref))
    else:
        raise ModelError(f"{ref.provider} does not provide embeddings; use ollama or openai")
    return LangChainEmbedder(client, ref.model, model_id(ref))
