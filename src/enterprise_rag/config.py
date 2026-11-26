"""Typed application configuration powered by Pydantic Settings."""

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from enterprise_rag.constants import (
    DEFAULT_ANTHROPIC_CHAT_MODEL,
    DEFAULT_CHUNK_OVERLAP_TOKENS,
    DEFAULT_CHUNK_SIZE_TOKENS,
    DEFAULT_CONTEXT_SHIELD_ENABLED,
    DEFAULT_ENCODING,
    DEFAULT_LAB_MODE,
    DEFAULT_OLLAMA_BASE_URL,
    DEFAULT_OLLAMA_CHAT_MODEL,
    DEFAULT_OLLAMA_EMBEDDING_MODEL,
    DEFAULT_OPENAI_CHAT_MODEL,
    DEFAULT_OPENAI_EMBEDDING_MODEL,
    DEFAULT_OUTPUT_ALLOWED_HOSTS,
    DEFAULT_QDRANT_COLLECTION,
    DEFAULT_QDRANT_URL,
    DEFAULT_TOP_K_CANDIDATES,
    DEFAULT_TOP_K_FINAL,
    ENV_FILE_NAME,
    PROVIDER_MOCK,
    SEMANTIC_CACHE_SIMILARITY_THRESHOLD,
    VECTOR_BACKEND_MEMORY,
    resolve_repo_root,
)


class RAGSettings(BaseSettings):
    """Centralized, environment-driven configuration for Enterprise RAG."""

    model_config = SettingsConfigDict(
        env_prefix="RAG_",
        # Anchored to the repo root so notebooks (cwd=labs/), the API, and tests all
        # read the same `.env` regardless of the current working directory.
        env_file=resolve_repo_root() / ENV_FILE_NAME,
        env_file_encoding=DEFAULT_ENCODING,
        extra="ignore",
    )

    llm_provider: str = Field(default=PROVIDER_MOCK)
    embedding_provider: str = Field(default=PROVIDER_MOCK)

    openai_api_key: str | None = Field(default=None, validation_alias="OPENAI_API_KEY")
    anthropic_api_key: str | None = Field(default=None, validation_alias="ANTHROPIC_API_KEY")

    openai_model: str = Field(default=DEFAULT_OPENAI_CHAT_MODEL)
    openai_embedding_model: str = Field(default=DEFAULT_OPENAI_EMBEDDING_MODEL)
    anthropic_model: str = Field(default=DEFAULT_ANTHROPIC_CHAT_MODEL)

    ollama_base_url: str = Field(default=DEFAULT_OLLAMA_BASE_URL)
    ollama_model: str = Field(default=DEFAULT_OLLAMA_CHAT_MODEL)
    ollama_embedding_model: str = Field(default=DEFAULT_OLLAMA_EMBEDDING_MODEL)

    vector_backend: str = Field(default=VECTOR_BACKEND_MEMORY)
    qdrant_url: str = Field(default=DEFAULT_QDRANT_URL)
    qdrant_collection: str = Field(default=DEFAULT_QDRANT_COLLECTION)

    semantic_cache_threshold: float = Field(default=SEMANTIC_CACHE_SIMILARITY_THRESHOLD)

    chunk_size_tokens: int = Field(default=DEFAULT_CHUNK_SIZE_TOKENS)
    chunk_overlap_tokens: int = Field(default=DEFAULT_CHUNK_OVERLAP_TOKENS)
    top_k_candidates: int = Field(default=DEFAULT_TOP_K_CANDIDATES)
    top_k_final: int = Field(default=DEFAULT_TOP_K_FINAL)

    # Learner sandbox: mounts /ui and /v1/lab/*. Trusts client-chosen identity headers, so it
    # must be disabled for any real deployment (RAG_LAB_MODE=false).
    lab_mode: bool = Field(default=DEFAULT_LAB_MODE)

    context_shield_enabled: bool = Field(default=DEFAULT_CONTEXT_SHIELD_ENABLED)
    # Comma-separated hosts the model's answer may link to; every other URL is stripped.
    output_allowed_hosts: str = Field(default=DEFAULT_OUTPUT_ALLOWED_HOSTS)

    @property
    def allowed_host_set(self) -> frozenset[str]:
        return frozenset(h.strip().lower() for h in self.output_allowed_hosts.split(",") if h.strip())
