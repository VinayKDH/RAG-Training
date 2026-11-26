# Chapter 03 — Hybrid Retrieval, Query Transformations & Reranking

> **Hands-On Companion:** `labs/lab_03_hybrid_search_and_reranking.ipynb`  
> **Reference Implementation:** `src/enterprise_rag/indexing/bm25_index.py` & `src/enterprise_rag/retrieval/`

## 1. Sparse Lexical Search: Okapi BM25 Mechanics
Dense embeddings smooth over exact character sequences. When an SRE searches `ERR_SHARD_QUORUM_429` or `--drain-timeout=45s`, sparse lexical scoring provides exact token precision weighted by corpus rarity.

Given query $Q = \{q_1, \dots, q_m\}$ and document $D$ of length $|D|$ (with corpus average length $\text{avgdl}$):

$$\text{BM25}(Q, D) = \sum_{i=1}^{m} \text{IDF}(q_i) \cdot \frac{f(q_i, D) \cdot (k_1 + 1)}{f(q_i, D) + k_1 \cdot \left(1 - b + b \cdot \frac{|D|}{\text{avgdl}}\right)}$$

where Robertson–Sparck Jones smoothed IDF is:
$$\text{IDF}(q_i) = \ln\left(1 + \frac{N - n(q_i) + 0.5}{n(q_i) + 0.5}\right)$$

- **$k_1 \in [1.2, 2.0]$** controls term-frequency saturation (repeating a word 20 times yields diminishing credit).
- **$b \in [0.5, 0.8]$** penalizes verbose documents that match terms merely by length.
- **Tokenizer Trap:** Standard NLP tokenizers strip `-`, `_`, `$`, and `.`, turning `--drain-timeout=45s` into generic words! Notice how `tokenize_lexical()` in `bm25_index.py` explicitly preserves `[a-z0-9_\-\.\$%=]+`.

---

## 2. Rank Fusion: Why RRF Beats Raw Score Averaging
Cosine similarity lives in $[-1, 1]$ while BM25 scores are unbounded $[0, \infty)$ and vary wildly with query length. Adding raw scores (`0.5 * cosine + 0.5 * bm25`) lets BM25 completely dominate.

### Reciprocal Rank Fusion (Cormack et al.)
RRF ignores raw score scales and fuses purely on ordinal rank positions across $R$ retrieval channels:

$$\text{RRF}(d) = \sum_{r=1}^{R} \frac{1}{k + \text{rank}_r(d)}, \quad k = 60$$

- Any chunk ranked highly by **both** Dense and BM25 receives roughly double the score of a single-channel hit.
- Smoothing constant $k = 60$ prevents a noisy rank-1 outlier in one channel from overwhelming a solid rank-2 + rank-3 consensus across both channels.

---

## 3. Pre-Retrieval Query Transformations (`QueryTransformer`)
Users ask terse, ambiguous, or vocabulary-mismatched questions:
1. **Multi-Query Expansion:** Generates 3–4 lexical and semantic reformulations, runs hybrid retrieval on all variants, and merges results via RRF (effectively an ensemble retriever!).
2. **HyDE (Hypothetical Document Embeddings):** Prompts an LLM to write a hypothetical reference paragraph answering the query, then embeds that passage. Because **document-to-document** embedding similarity is often cleaner than **short-question-to-document** similarity, HyDE bridges structural asymmetry (use with caution when the LLM has zero domain familiarity).
3. **Step-Back Prompting:** Abstracts `"Why did LedgerWorker lag spike at 180s?"` into `"What is the architecture and SLA threshold of LedgerWorker?"` so foundational architecture context is retrieved alongside specific runbook steps.

---

## 4. Second-Stage Precision: Cross-Encoders & MMR Diversification
### Bi-Encoder vs. Cross-Encoder vs. Late Interaction (ColBERT)
- **Bi-Encoder:** Encodes $Q$ and $D$ independently ($\mathcal{O}(1)$ query vectors + sub-linear ANN). Fast, no token-by-token cross-attention.
- **Cross-Encoder Reranker (`bge-reranker-v2-m3`, Cohere Rerank):** Concatenates `[CLS] Q [SEP] D [SEP]` and runs full self-attention across every query-document token pair. Too slow for 10M chunks, **ideal for rescoring top 20–50 RRF candidates in ~40ms**.
- **Maximal Marginal Relevance (MMR):** Prevents stuffing 5 nearly identical chunks from the same paragraph:
  $$\text{MMR} = \arg\max_{d_i \in R \setminus S} \left[ \lambda \cdot \text{Rel}(d_i, Q) - (1 - \lambda) \cdot \max_{d_j \in S} \cos(\mathbf{e}_i, \mathbf{e}_j) \right]$$
