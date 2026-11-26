"""Automated RAG Triad Evaluation (Context Precision, Context Recall, Faithfulness, Relevance)."""

import re

import numpy as np

from enterprise_rag.constants import INSUFFICIENT_CONTEXT_FALLBACK_MESSAGE
from enterprise_rag.domain.models import EvaluationReport, RAGResponse
from enterprise_rag.domain.protocols import Embedder
from enterprise_rag.evaluation.ir_metrics import (
    mean_reciprocal_rank,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
)
from enterprise_rag.indexing.bm25_index import tokenize_lexical

_CITATION_TAG_REGEX = re.compile(r"\[chunk_[^\]]+\]")


class RAGTriadEvaluator:
    """Computes the RAGAS/TruLens-inspired RAG Triad + IR metrics deterministically."""

    def __init__(self, embedder: Embedder) -> None:
        self._embedder = embedder

    def evaluate_response(
        self,
        case_id: str,
        response: RAGResponse,
        expected_doc_ids: list[str],
        expected_keywords: list[str],
        k: int = 5,
    ) -> EvaluationReport:
        expected_docs_set = set(expected_doc_ids)
        # Preserve rank order of distinct document IDs
        ordered_doc_ids: list[str] = []
        for item in response.retrieved_chunks:
            if item.chunk.doc_id not in ordered_doc_ids:
                ordered_doc_ids.append(item.chunk.doc_id)

        rec_k = recall_at_k(ordered_doc_ids, expected_docs_set, k=k)
        prec_k = precision_at_k(ordered_doc_ids, expected_docs_set, k=k)
        mrr = mean_reciprocal_rank(ordered_doc_ids, expected_docs_set)
        ndcg = ndcg_at_k(ordered_doc_ids, expected_docs_set, k=k)

        combined_context = " ".join(
            c.chunk.generation_text for c in response.retrieved_chunks
        ).lower()

        # Context Recall: fraction of ground-truth facts/keywords present in retrieved context
        if expected_keywords:
            ctx_hits = sum(1 for kw in expected_keywords if kw.lower() in combined_context)
            context_recall = ctx_hits / len(expected_keywords)
        else:
            context_recall = rec_k

        # Context Precision: weighted rank precision favoring relevant chunks at top ranks
        if response.retrieved_chunks:
            weighted_sum = 0.0
            rel_so_far = 0
            for rank_idx, sc in enumerate(response.retrieved_chunks[:k], start=1):
                if sc.chunk.doc_id in expected_docs_set:
                    rel_so_far += 1
                    weighted_sum += rel_so_far / rank_idx
            context_precision = weighted_sum / max(1, rel_so_far) if rel_so_far > 0 else 0.0
        else:
            context_precision = 0.0

        # Faithfulness: fraction of content tokens in the generated answer supported by context
        stripped_answer = _CITATION_TAG_REGEX.sub("", response.answer).strip()
        if stripped_answer.startswith("INSUFFICIENT_CONTEXT"):
            faithfulness = 1.0
        else:
            ans_tokens = [
                t
                for t in tokenize_lexical(stripped_answer)
                if len(t) > 2
            ]
            ctx_token_set = set(tokenize_lexical(combined_context))
            if not ans_tokens:
                faithfulness = 0.0
            else:
                supported = sum(1 for tok in ans_tokens if tok in ctx_token_set)
                faithfulness = supported / len(ans_tokens)

        # Answer Relevance: cosine similarity between question and generated answer
        if response.answer == INSUFFICIENT_CONTEXT_FALLBACK_MESSAGE:
            answer_relevance = 0.0
        else:
            q_vec = self._embedder.embed_query(response.query)
            a_vec = self._embedder.embed_query(stripped_answer)
            answer_relevance = float(np.clip(np.dot(q_vec, a_vec), 0.0, 1.0))

        # Ground-truth Keyword Coverage in final answer
        lower_ans = response.answer.lower()
        if expected_keywords:
            kw_hits = sum(1 for kw in expected_keywords if kw.lower() in lower_ans)
            keyword_coverage = kw_hits / len(expected_keywords)
        else:
            keyword_coverage = 1.0

        return EvaluationReport(
            case_id=case_id,
            question=response.query,
            recall_at_k=round(rec_k, 4),
            precision_at_k=round(prec_k, 4),
            mrr=round(mrr, 4),
            ndcg_at_k=round(ndcg, 4),
            context_precision=round(context_precision, 4),
            context_recall=round(context_recall, 4),
            faithfulness=round(faithfulness, 4),
            answer_relevance=round(answer_relevance, 4),
            keyword_coverage=round(keyword_coverage, 4),
            latency_ms=round(response.latency_ms, 2),
        )
