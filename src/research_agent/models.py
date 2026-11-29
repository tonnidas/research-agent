"""Chat model and embedding factories. Each role in config.yaml names a LangChain
provider, a model, and params for the provider's model class."""

from __future__ import annotations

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


def chat_model(config: Config, role: str) -> BaseChatModel:
    """The role's chat model, from any LangChain provider (init_chat_model)."""
    from langchain.chat_models import init_chat_model

    ref: ModelRef = getattr(config.models, role)
    try:
        return init_chat_model(
            ref.model, model_provider=ref.provider, **{"temperature": 0, **ref.params}
        )
    except (ImportError, ValueError) as e:  # missing package, unknown provider, bad params
        raise ModelError(f"{model_id(ref)}: {e}") from e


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
    from langchain.embeddings import init_embeddings

    ref = config.models.embeddings
    try:
        client = init_embeddings(ref.model, provider=ref.provider, **ref.params)
    except (ImportError, ValueError) as e:
        raise ModelError(f"{model_id(ref)}: {e}") from e
    return LangChainEmbedder(client, ref.model, model_id(ref))
