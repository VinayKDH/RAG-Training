"""Embedding Strategy implementations: Deterministic LSH/Concept Mock, OpenAI, and Ollama."""

import hashlib
import re
from typing import Final

import httpx
import numpy as np
from numpy.typing import NDArray

from enterprise_rag.constants import (
    CHAR_NGRAM_MAX,
    CHAR_NGRAM_MIN,
    DEFAULT_OLLAMA_BASE_URL,
    DEFAULT_OLLAMA_EMBEDDING_MODEL,
    DEFAULT_OPENAI_EMBEDDING_MODEL,
    DOMAIN_SYNONYM_CLUSTERS,
    MOCK_EMBEDDING_DIMENSION,
    OLLAMA_NOMIC_EMBEDDING_DIMENSION,
    OPENAI_SMALL_EMBEDDING_DIMENSION,
)

_TOKEN_REGEX: Final[re.Pattern[str]] = re.compile(r"[a-z0-9_\-\.\$%]+")


def _l2_normalize(matrix: NDArray[np.float32]) -> NDArray[np.float32]:
    norms = np.linalg.norm(matrix, axis=-1, keepdims=True)
    safe_norms = np.where(norms == 0.0, 1.0, norms)
    return (matrix / safe_norms).astype(np.float32)


class DeterministicSemanticEmbedder:
    """Zero-dependency feature-hashed + concept-cluster embedder for deterministic labs & CI.

    Combines signed CountSketch feature hashing over tokens and character n-grams with
    latent concept dimensions so both lexical morphology and semantic paraphrases align
    in unit-hypersphere cosine space without requiring external API keys.
    """

    def __init__(self, dimension: int = MOCK_EMBEDDING_DIMENSION) -> None:
        self._dimension = dimension
        self._synonym_lookup: dict[str, int] = {}
        for cluster_idx, cluster in enumerate(DOMAIN_SYNONYM_CLUSTERS):
            for term in cluster:
                self._synonym_lookup[term.lower()] = cluster_idx

    @property
    def dimension(self) -> int:
        return self._dimension

    def _encode_single(self, text: str) -> NDArray[np.float32]:
        vec = np.zeros(self._dimension, dtype=np.float32)
        lowered = text.lower()
        tokens = _TOKEN_REGEX.findall(lowered)
        num_clusters = len(DOMAIN_SYNONYM_CLUSTERS)
        hash_space = max(1, self._dimension - num_clusters)

        for token in tokens:
            # 1. Concept cluster boost (captures synonymy across non-overlapping words)
            if token in self._synonym_lookup:
                concept_slot = hash_space + self._synonym_lookup[token]
                if concept_slot < self._dimension:
                    vec[concept_slot] += 2.5

            # 2. Signed token hash projection
            digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
            idx = int.from_bytes(digest[:4], "little") % hash_space
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            vec[idx] += sign * 1.5

            # 3. Character n-grams for subword/morphological similarity
            if len(token) >= CHAR_NGRAM_MIN:
                for n in range(CHAR_NGRAM_MIN, CHAR_NGRAM_MAX + 1):
                    for pos in range(max(0, len(token) - n + 1)):
                        ngram = token[pos : pos + n]
                        ng_digest = hashlib.blake2b(ngram.encode("utf-8"), digest_size=6).digest()
                        ng_idx = int.from_bytes(ng_digest[:4], "little") % hash_space
                        ng_sign = 1.0 if (ng_digest[4] & 1) == 0 else -1.0
                        vec[ng_idx] += ng_sign * 0.35

        return _l2_normalize(vec)

    def embed_documents(self, texts: list[str]) -> NDArray[np.float32]:
        if not texts:
            return np.zeros((0, self._dimension), dtype=np.float32)
        stacked = np.vstack([self._encode_single(t) for t in texts])
        return stacked.astype(np.float32)

    def embed_query(self, text: str) -> NDArray[np.float32]:
        return self._encode_single(text)


class OpenAIEmbedder:
    """Production OpenAI Embeddings adapter."""

    def __init__(
        self,
        api_key: str,
        model: str = DEFAULT_OPENAI_EMBEDDING_MODEL,
        dimension: int = OPENAI_SMALL_EMBEDDING_DIMENSION,
    ) -> None:
        from openai import OpenAI

        self._client = OpenAI(api_key=api_key)
        self._model = model
        self._dimension = dimension

    @property
    def dimension(self) -> int:
        return self._dimension

    def embed_documents(self, texts: list[str]) -> NDArray[np.float32]:
        if not texts:
            return np.zeros((0, self._dimension), dtype=np.float32)
        resp = self._client.embeddings.create(model=self._model, input=texts)
        matrix = np.array([item.embedding for item in resp.data], dtype=np.float32)
        return _l2_normalize(matrix)

    def embed_query(self, text: str) -> NDArray[np.float32]:
        return self.embed_documents([text])[0]


class OllamaEmbedder:
    """Local open-weights Ollama Embeddings adapter."""

    def __init__(
        self,
        base_url: str = DEFAULT_OLLAMA_BASE_URL,
        model: str = DEFAULT_OLLAMA_EMBEDDING_MODEL,
        dimension: int = OLLAMA_NOMIC_EMBEDDING_DIMENSION,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._model = model
        self._dimension = dimension

    @property
    def dimension(self) -> int:
        return self._dimension

    def embed_documents(self, texts: list[str]) -> NDArray[np.float32]:
        if not texts:
            return np.zeros((0, self._dimension), dtype=np.float32)
        resp = httpx.post(
            f"{self._base_url}/api/embed",
            json={"model": self._model, "input": texts},
            timeout=60.0,
        )
        resp.raise_for_status()
        embeddings = np.array(resp.json()["embeddings"], dtype=np.float32)
        self._dimension = int(embeddings.shape[1])
        return _l2_normalize(embeddings)

    def embed_query(self, text: str) -> NDArray[np.float32]:
        return self.embed_documents([text])[0]
