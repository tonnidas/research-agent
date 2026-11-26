"""config.yaml schema, defaults, and loading."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError

Provider = Literal["ollama", "anthropic", "openai", "groq", "bedrock"]
# Providers that authenticate with an API key. Bedrock uses AWS credentials instead.
HOSTED_PROVIDERS: tuple[Provider, ...] = ("anthropic", "openai", "groq")


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ModelRef(_Strict):
    provider: Provider
    model: str
    # Reasoning ("thinking") for models that support it. None keeps the model default.
    reasoning: bool | None = None
    # Cap on generated tokens. Guards against structured output that never stops.
    max_tokens: int | None = Field(None, gt=0)


def _llm(model: str = "gemma4:12b-mlx", max_tokens: int | None = None) -> ModelRef:
    return ModelRef(provider="ollama", model=model, reasoning=False, max_tokens=max_tokens)


class Models(_Strict):
    answer: ModelRef = Field(default_factory=_llm)
    agent: ModelRef = Field(default_factory=_llm)
    extractor: ModelRef = Field(default_factory=lambda: _llm(max_tokens=2048))
    judge: ModelRef = Field(default_factory=_llm)
    embeddings: ModelRef = Field(
        default_factory=lambda: ModelRef(provider="ollama", model="nomic-embed-text")
    )

    def roles(self) -> dict[str, ModelRef]:
        return {name: getattr(self, name) for name in type(self).model_fields}


class Neo4jSettings(_Strict):
    uri: str = "bolt://127.0.0.1:7687"
    user: str = "neo4j"
    password_env: str = "NEO4J_PASSWORD"
    database: str = "neo4j"


class OllamaSettings(_Strict):
    base_url: str = "http://127.0.0.1:11434"


class HostedSettings(_Strict):
    api_key_env: str


class BedrockSettings(_Strict):
    # None uses the AWS SDK defaults: AWS_REGION / AWS_PROFILE, then ~/.aws/config.
    region: str | None = None
    profile: str | None = None


class Chunking(_Strict):
    target_tokens: int = Field(400, gt=0)
    overlap_tokens: int = Field(50, ge=0)


class Metadata(_Strict):
    enabled: bool = True
    # Contact email sent to OpenAlex for its faster "polite pool". Optional.
    mailto: str | None = None


SectionKind = Literal[
    "front",
    "abstract",
    "introduction",
    "related_work",
    "method",
    "experiments",
    "body",
    "conclusion",
    "back_matter",
    "references",
    "appendix",
    "page",
]


class Extraction(_Strict):
    enabled: bool = True
    # Related work and appendices mention many other papers' methods, which the
    # extractor tends to attribute to the paper itself.
    section_kinds: list[SectionKind] = Field(
        default_factory=lambda: [
            "abstract",
            "introduction",
            "method",
            "body",
            "experiments",
            "conclusion",
            "page",
        ]
    )


class Resolution(_Strict):
    enabled: bool = True
    # Name-embedding cosine similarity at which two entities become a merge candidate.
    similarity_threshold: float = Field(0.88, gt=0, le=1)
    # Ask the extractor model to confirm candidate merges. Off: rules only.
    llm_confirm: bool = True


class RerankerRef(_Strict):
    # Bedrock hosts the rerank models; Ollama has no rerank API.
    provider: Literal["bedrock"]
    model: str


class Retrieval(_Strict):
    top_k: int = Field(8, gt=0)
    # Merge Lucene keyword (BM25) search with vector search.
    keyword: bool = True
    # Optional reranker. Each strategy then gathers `candidates` passages, the reranker
    # reorders them, and the top_k go to the answer step.
    reranker: RerankerRef | None = None
    candidates: int = Field(50, gt=0)


class Config(_Strict):
    neo4j: Neo4jSettings = Field(default_factory=Neo4jSettings)
    models: Models = Field(default_factory=Models)
    ollama: OllamaSettings = Field(default_factory=OllamaSettings)
    anthropic: HostedSettings = Field(
        default_factory=lambda: HostedSettings(api_key_env="ANTHROPIC_API_KEY")
    )
    openai: HostedSettings = Field(
        default_factory=lambda: HostedSettings(api_key_env="OPENAI_API_KEY")
    )
    groq: HostedSettings = Field(default_factory=lambda: HostedSettings(api_key_env="GROQ_API_KEY"))
    bedrock: BedrockSettings = Field(default_factory=BedrockSettings)
    chunking: Chunking = Field(default_factory=Chunking)
    retrieval: Retrieval = Field(default_factory=Retrieval)
    metadata: Metadata = Field(default_factory=Metadata)
    extraction: Extraction = Field(default_factory=Extraction)
    resolution: Resolution = Field(default_factory=Resolution)

    def api_key_env(self, provider: Provider) -> str | None:
        if provider in HOSTED_PROVIDERS:
            return getattr(self, provider).api_key_env
        return None


class ConfigError(Exception):
    pass


def load_config(path: Path | None) -> Config:
    """Load config.yaml, or return defaults when path is None or missing."""
    if path is None or not path.exists():
        return Config()
    try:
        data = yaml.safe_load(path.read_text()) or {}
    except yaml.YAMLError as e:
        raise ConfigError(f"{path}: invalid YAML: {e}") from e
    try:
        return Config.model_validate(data)
    except ValidationError as e:
        raise ConfigError(f"{path}: {e}") from e


def write_default_config(path: Path) -> None:
    path.write_text(yaml.safe_dump(Config().model_dump(), sort_keys=False))
