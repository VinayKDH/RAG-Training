"""From-scratch Okapi BM25 Sparse Lexical Index with RBAC pre-filtering."""

import math
import re
from collections import Counter

from enterprise_rag.constants import BM25_B_DEFAULT, BM25_K1_DEFAULT
from enterprise_rag.domain.models import Chunk, ScoredChunk, UserPrincipal
from enterprise_rag.security.rbac import RBACPolicyEngine

_BM25_TOKENIZER = re.compile(r"[a-z0-9_\-\.\$%=]+")


def tokenize_lexical(text: str) -> list[str]:
    """Preserve technical identifiers, CLI flags, error codes, and dollar figures."""
    return _BM25_TOKENIZER.findall(text.lower())


class OkapiBM25Index:
    """Sparse lexical retrieval engine excelling on SKUs, CLI flags, and error codes."""

    def __init__(self, k1: float = BM25_K1_DEFAULT, b: float = BM25_B_DEFAULT) -> None:
        self._k1 = k1
        self._b = b
        self._chunks: dict[str, Chunk] = {}
        self._term_freqs: dict[str, Counter[str]] = {}
        self._doc_lengths: dict[str, int] = {}
        self._doc_freq: Counter[str] = Counter()
        self._avg_dl: float = 1.0

    def upsert(self, chunks: list[Chunk]) -> None:
        for chunk in chunks:
            self._forget_chunk(chunk.chunk_id)

            tokens = tokenize_lexical(chunk.contextualized_content)
            tf = Counter(tokens)
            self._chunks[chunk.chunk_id] = chunk
            self._term_freqs[chunk.chunk_id] = tf
            self._doc_lengths[chunk.chunk_id] = max(1, len(tokens))
            for unique_term in tf:
                self._doc_freq[unique_term] += 1

        self._refresh_average_length()

    def delete_document(self, doc_id: str) -> None:
        """Remove every chunk of `doc_id`, keeping document frequencies consistent."""
        stale_ids = [cid for cid, chunk in self._chunks.items() if chunk.doc_id == doc_id]
        for cid in stale_ids:
            self._forget_chunk(cid)
        if stale_ids:
            self._refresh_average_length()

    def _forget_chunk(self, chunk_id: str) -> None:
        term_freq = self._term_freqs.pop(chunk_id, None)
        if term_freq is None:
            return
        for term in term_freq:
            self._doc_freq[term] -= 1
            if self._doc_freq[term] <= 0:
                del self._doc_freq[term]
        self._chunks.pop(chunk_id, None)
        self._doc_lengths.pop(chunk_id, None)

    def _refresh_average_length(self) -> None:
        total_docs = len(self._doc_lengths)
        self._avg_dl = sum(self._doc_lengths.values()) / total_docs if total_docs > 0 else 1.0

    def search(
        self,
        query: str,
        principal: UserPrincipal,
        top_k: int,
    ) -> list[ScoredChunk]:
        query_terms = tokenize_lexical(query)
        if not query_terms or not self._chunks:
            return []

        authorized_chunks = [
            chunk
            for chunk in self._chunks.values()
            if RBACPolicyEngine.is_authorized(principal, chunk.acl)
        ]
        if not authorized_chunks:
            return []

        total_corpus_docs = len(self._chunks)
        scored: list[ScoredChunk] = []

        for chunk in authorized_chunks:
            tf_map = self._term_freqs[chunk.chunk_id]
            dl = self._doc_lengths[chunk.chunk_id]
            bm25_score = 0.0

            for term in query_terms:
                freq = tf_map.get(term, 0)
                if freq == 0:
                    continue
                df = self._doc_freq.get(term, 0)
                # Robertson-Sparck Jones smoothed IDF
                idf = math.log(1.0 + (total_corpus_docs - df + 0.5) / (df + 0.5))
                denom = freq + self._k1 * (1.0 - self._b + self._b * (dl / self._avg_dl))
                bm25_score += idf * ((freq * (self._k1 + 1.0)) / denom)

            if bm25_score > 0.0:
                scored.append(
                    ScoredChunk(
                        chunk=chunk,
                        score=bm25_score,
                        channel="sparse_bm25",
                        sparse_score=bm25_score,
                    )
                )

        scored.sort(key=lambda item: item.score, reverse=True)
        return scored[:top_k]
