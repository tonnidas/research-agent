"""Chat model, embedding, and reranker factories. Each role in config.yaml names a
provider, a model, and params for the provider's model class."""

from __future__ import annotations

from fastembed.rerank.cross_encoder import TextCrossEncoder
from langchain.chat_models import init_chat_model
from langchain.embeddings import init_embeddings
from langchain_aws import BedrockRerank
from langchain_core.language_models import BaseChatModel

from .config import Config, ModelRef
from .workspace import DATA_DIR, REPO_ROOT

# FastEmbed's default is the OS temp folder, which macOS clears; keep models with the data.
FASTEMBED_CACHE = REPO_ROOT / DATA_DIR / "cache" / "fastembed"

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
    ref: ModelRef = getattr(config.models, role)
    try:
        return init_chat_model(ref.model, model_provider=ref.provider, **ref.params)
    except (ImportError, ValueError) as e:  # missing package, unknown provider, bad params
        raise ModelError(f"{model_id(ref)}: {e}") from e


class Embedder:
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
    try:
        client = init_embeddings(ref.model, provider=ref.provider, **ref.params)
    except (ImportError, ValueError) as e:
        raise ModelError(f"{model_id(ref)}: {e}") from e
    return Embedder(client, ref.model, model_id(ref))


class Reranker:
    """Scores passages against a query: Cohere Rerank on Bedrock (params: region_name), or
    a local FastEmbed cross-encoder (ONNX). The local model loads on first use, so
    building one (as preflight does) is cheap and a process holds one copy."""

    def __init__(self, provider: str, model: str, params: dict):
        self.provider = provider
        self.id = f"{provider}/{model}"
        if provider == "bedrock":
            region = params.get("region_name")
            if not region:
                raise ModelError("the Bedrock reranker needs a region: set params.region_name")
            arn = f"arn:aws:bedrock:{region}::foundation-model/{model}"
            self._bedrock = BedrockRerank(model_arn=arn, region_name=region)
        elif provider == "fastembed":
            supported = {m["model"] for m in TextCrossEncoder.list_supported_models()}
            if model not in supported:
                raise ModelError(
                    f"unknown FastEmbed reranker {model!r}; one of {sorted(supported)}"
                )
            self._fastembed_args = (model, {"cache_dir": str(FASTEMBED_CACHE), **params})
            self._local = None
        else:
            raise ModelError(
                f"unsupported reranker provider {provider!r}; use bedrock or fastembed"
            )

    def scores(self, query: str, texts: list[str]) -> list[float]:
        if self.provider == "bedrock":
            out = [0.0] * len(texts)
            for r in self._bedrock.rerank(texts, query, top_n=len(texts)):
                out[r["index"]] = r["relevance_score"]
            return out
        if self.provider == "fastembed":
            if self._local is None:  # the first use downloads the model into FastEmbed's cache
                model, params = self._fastembed_args
                self._local = TextCrossEncoder(model, **params)
            return [float(s) for s in self._local.rerank(query, texts)]


def reranker(config: Config) -> Reranker | None:
    ref = config.models.reranker
    return Reranker(ref.provider, ref.model, ref.params) if ref else None
