"""config.yaml schema, defaults, and loading."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ModelRef(_Strict):
    # A LangChain provider name, as in init_chat_model / init_embeddings: bedrock_converse,
    # ollama, openai, anthropic, groq, google_genai, ... Its package must be installed.
    provider: str = Field(min_length=1)
    model: str = Field(min_length=1)
    # Passed as-is to the provider's model class, e.g. region_name and max_tokens for
    # Bedrock, or num_predict and reasoning for Ollama (which ignores max_tokens). Set
    # temperature here for models that accept it; Claude Sonnet and Opus 5.5 do not.
    params: dict[str, Any] = Field(default_factory=dict)


def _llm(model: str = "gemma4:12b-mlx", num_predict: int | None = None) -> ModelRef:
    params: dict[str, Any] = {"temperature": 0, "reasoning": False}
    if num_predict:
        params["num_predict"] = num_predict
    return ModelRef(provider="ollama", model=model, params=params)


class Models(_Strict):
    answer: ModelRef = Field(default_factory=_llm)
    agent: ModelRef = Field(default_factory=_llm)
    extractor: ModelRef = Field(default_factory=lambda: _llm(num_predict=2048))
    judge: ModelRef = Field(default_factory=_llm)
    embeddings: ModelRef = Field(
        default_factory=lambda: ModelRef(provider="ollama", model="nomic-embed-text")
    )

    def roles(self) -> dict[str, ModelRef]:
        return {name: getattr(self, name) for name in type(self).model_fields}


# serve starts the API here; the API has no login, so it stays on loopback.
API_HOST = "127.0.0.1"
API_PORT = 8000
# Fixed by docker-compose.yml (NEO4J_AUTH=neo4j/${NEO4J_PASSWORD}); Community has one database.
NEO4J_USER = "neo4j"
NEO4J_PASSWORD_ENV = "NEO4J_PASSWORD"
NEO4J_DATABASE = "neo4j"


class Neo4jSettings(_Strict):
    uri: str = "bolt://127.0.0.1:7687"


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
    # None uses the AWS SDK defaults: AWS_REGION, then ~/.aws/config. AWS_PROFILE picks
    # the credentials.
    region: str | None = None


class Retrieval(_Strict):
    top_k: int = Field(8, gt=0)
    # Optional. Reorders the fused candidates before the top_k cut; without it the
    # RRF order is kept.
    reranker: RerankerRef | None = None
    # Passages each search gathers before fusion and the top_k cut.
    candidates: int = Field(50, gt=0)


class Config(_Strict):
    neo4j: Neo4jSettings = Field(default_factory=Neo4jSettings)
    models: Models = Field(default_factory=Models)
    chunking: Chunking = Field(default_factory=Chunking)
    retrieval: Retrieval = Field(default_factory=Retrieval)
    metadata: Metadata = Field(default_factory=Metadata)
    extraction: Extraction = Field(default_factory=Extraction)
    resolution: Resolution = Field(default_factory=Resolution)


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
