"""Factory pattern resolving Embedder and LLMProvider instances from configuration."""

from enterprise_rag.config import RAGSettings
from enterprise_rag.constants import (
    PROVIDER_ANTHROPIC,
    PROVIDER_MOCK,
    PROVIDER_OLLAMA,
    PROVIDER_OPENAI,
)
from enterprise_rag.domain.protocols import Embedder, LLMProvider
from enterprise_rag.providers.embeddings import (
    DeterministicSemanticEmbedder,
    OllamaEmbedder,
    OpenAIEmbedder,
)
from enterprise_rag.providers.llm import (
    AnthropicLLM,
    CitationAwareMockLLM,
    OllamaLLM,
    OpenAILLM,
)


class ProviderFactory:
    """Centralized factory with graceful fallback when cloud credentials are absent."""

    @staticmethod
    def create_embedder(settings: RAGSettings) -> Embedder:
        provider = settings.embedding_provider.lower()
        if provider == PROVIDER_OPENAI and settings.openai_api_key:
            return OpenAIEmbedder(
                api_key=settings.openai_api_key,
                model=settings.openai_embedding_model,
            )
        if provider == PROVIDER_OLLAMA:
            return OllamaEmbedder(
                base_url=settings.ollama_base_url,
                model=settings.ollama_embedding_model,
            )
        if provider == PROVIDER_MOCK or not settings.openai_api_key:
            return DeterministicSemanticEmbedder()
        return DeterministicSemanticEmbedder()

    @staticmethod
    def create_llm(settings: RAGSettings) -> LLMProvider:
        provider = settings.llm_provider.lower()
        if provider == PROVIDER_OPENAI and settings.openai_api_key:
            return OpenAILLM(
                api_key=settings.openai_api_key,
                model=settings.openai_model,
            )
        if provider == PROVIDER_ANTHROPIC and settings.anthropic_api_key:
            return AnthropicLLM(
                api_key=settings.anthropic_api_key,
                model=settings.anthropic_model,
            )
        if provider == PROVIDER_OLLAMA:
            return OllamaLLM(
                base_url=settings.ollama_base_url,
                model=settings.ollama_model,
            )
        if provider == PROVIDER_MOCK:
            return CitationAwareMockLLM()
        return CitationAwareMockLLM()
