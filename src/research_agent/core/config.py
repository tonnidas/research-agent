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


class Models(_Strict):
    # Every role is required: config.yaml must name each model; there are no defaults.
    answer: ModelRef
    agent: ModelRef
    extractor: ModelRef
    judge: ModelRef
    embeddings: ModelRef
    # Optional. bedrock (Cohere Rerank, params: region_name) or fastembed (a local
    # cross-encoder). Reorders the fused candidates before the top_k cut; without it
    # the RRF order is kept. LangChain has no common reranker factory.
    reranker: ModelRef | None = None

    def roles(self) -> dict[str, ModelRef]:
        """Every configured role; an unset reranker is left out."""
        return {name: ref for name in type(self).model_fields if (ref := getattr(self, name))}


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


class Retrieval(_Strict):
    top_k: int = Field(8, gt=0)
    # Passages each search gathers before fusion and the top_k cut.
    candidates: int = Field(50, gt=0)


class Config(_Strict):
    neo4j: Neo4jSettings = Field(default_factory=Neo4jSettings)
    models: Models
    chunking: Chunking = Field(default_factory=Chunking)
    retrieval: Retrieval = Field(default_factory=Retrieval)
    metadata: Metadata = Field(default_factory=Metadata)
    extraction: Extraction = Field(default_factory=Extraction)
    resolution: Resolution = Field(default_factory=Resolution)


class ConfigError(Exception):
    pass


def load_config(path: Path) -> Config:
    """Load config.yaml. It must exist and name every model role."""
    if not path.exists():
        raise ConfigError(f"{path.name} not found. Restore it with `git checkout {path.name}`.")
    try:
        data = yaml.safe_load(path.read_text()) or {}
    except yaml.YAMLError as e:
        raise ConfigError(f"{path}: invalid YAML: {e}") from e
    try:
        return Config.model_validate(data)
    except ValidationError as e:
        raise ConfigError(f"{path}: {e}") from e
