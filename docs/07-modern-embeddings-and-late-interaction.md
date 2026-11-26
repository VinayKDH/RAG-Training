# Chapter 07 — Modern Embeddings: Compression, Matryoshka & Late Interaction

> **Hands-on companion:** `labs/lab_07_modern_embeddings_and_late_interaction.ipynb`  
> **Reference implementation:** `src/enterprise_rag/indexing/compression.py`, `src/enterprise_rag/retrieval/late_interaction.py`  
> **Prerequisites:** Chapters 01 and 03 (vector geometry, hybrid retrieval)

## 1. Why this chapter exists

Chapters 01–06 treated "an embedding" as a fixed object: one float32 vector per chunk. In production the vector index is mostly a **memory and cost problem**:

$$\text{index size} = N_{\text{chunks}} \times D \times \text{bytes per dimension}$$

10 million chunks × 1024 dimensions × 4 bytes ≈ **38 GiB of RAM** before replicas, HNSW graph overhead, or metadata. Modern retrieval attacks this in three independent ways, and a senior engineer should be able to pick between them with numbers:

| Lever | Idea | Typical saving | Typical cost |
| :--- | :--- | :--- | :--- |
| **Fewer dimensions** | Matryoshka truncation | 2–16× | small quality loss *if the model was trained for it* |
| **Fewer bits** | int8 / binary quantization | 4× / 32× | tiny (int8) to large (binary, unless rescored) |
| **Different granularity** | Late interaction (one vector per *token*) | **−10 to −100×** (it uses *more* memory) | RAM and index time, for better precision |

## 2. Scalar and binary quantization

**int8 scalar quantization** maps each float to one of 256 levels using a single scale `s = max|x| / 127`:

$$q_i = \operatorname{round}(x_i / s), \qquad \hat{x}_i = q_i \cdot s$$

It is nearly lossless for cosine similarity because ranking depends on the *relative* order of scores, which a uniform error of at most `s/2` per dimension rarely changes. **It is the safest first optimisation.**

**Binary quantization** keeps only the sign of each dimension (1 bit). Similarity becomes the **Hamming** similarity — count of matching bits — computed with XOR and popcount, 32× smaller and very fast. It assumes each dimension is roughly centred and informative, which is a property of the *embedding model*, not of binary quantization. On our hashed offline embedder it is poor (recall@5 ≈ 0.33); on modern trained models it is far better. **Never trust someone else's benchmark; run the table on your own vectors** (Lab 07, Part 2).

### Binary search with rescoring

Lossy first-pass search is rescued by a two-stage design:

1. Retrieve `k × oversample` candidates using the cheap binary index (memory-resident).
2. **Re-score only those candidates** with full-precision vectors (read from disk or a slower tier) and keep the top `k`.

The `oversample` knob is a dial between cost and recall. In Lab 07 recall climbs 0.33 → 0.69 → 1.00 as `oversample` goes 1 → 8 → 16 (with only 74 vectors, 16× is already "scan everything"; at scale the shape of the curve is the point). Implemented as `binary_search_with_rescore`.

## 3. Matryoshka Representation Learning

Standard embedding training spreads information evenly across all dimensions, so **chopping the tail destroys signal**. *Matryoshka Representation Learning* (Kusupati et al., 2022) adds a loss at several prefix lengths (for example 64, 128, 256, … dimensions) so the **first dimensions carry the most important information**. The result: you can store, say, only the first 256 of 1024 dimensions and keep most quality. Models marketed with adjustable dimensions (OpenAI `text-embedding-3`, Nomic, Jina v3, Qwen3-Embedding and others) use this idea.

Our offline embedder was not trained that way, so Lab 07 **emulates** it: `PrefixRotation` rotates the space with PCA so that dimensions are ordered by variance. Measured recall@5 on 40 noisy queries over 74 sentence vectors:

| Dimensions | Naive truncation | Emulated Matryoshka | Compression |
| ---: | ---: | ---: | ---: |
| 128 | 0.55 | 0.88 | 2× |
| 64 | 0.43 | 0.86 | 4× |
| 32 | 0.33 | 0.78 | 8× |
| 16 | 0.27 | 0.64 | 16× |

Two honest caveats: this is an *emulation* (PCA is fitted to the corpus and must be refitted when the corpus changes), and a real Matryoshka model gives you the property for free and without a rotation step.

> **Pitfall:** truncated vectors must be **re-normalised** (`truncate_and_renormalize`), otherwise cosine and dot-product similarities are no longer equal and scores become incomparable across dimension settings.

## 4. Late interaction (ColBERT-style MaxSim)

A bi-encoder compresses a whole chunk into **one** vector. That discards detail: word order, rare tokens, and which *part* of a chunk matched. **Late interaction** (Khattab & Zaharia, ColBERT, 2020) keeps **one vector per token** and scores a query by letting every query token find its best-matching document token:

$$\operatorname{score}(q, d) = \sum_{i \in q} \max_{j \in d} \; \langle q_i, d_j \rangle \quad (\text{MaxSim})$$

```text
query tokens:   how   often   on-call   rotations   hand   off
                 |      |        |          |        |      |
                 v      v        v          v        v      v     each takes the MAX over...
doc tokens:   [ on-call  rotations  hand  off  every  Monday  at  10:00  UTC ... ]
score = sum of the six maxima
```

**Why it is attractive**

- Higher precision on queries where specific words matter.
- **Interpretable**: `LateInteractionIndex.explain()` shows which document token each query token matched (the lab prints this table). A low similarity marks a query word the chunk does *not* cover.

**What it costs.** Storage multiplies by the average tokens per chunk: in Lab 07, 25 chunks become **1,029 vectors (≈ 41×)**. ColBERTv2 mitigates this with residual compression and PLAID-style pruning; we do not implement those.

**The pragmatic deployment pattern** is to use late interaction as a **reranker on the top 50–100 candidates** from a cheap first stage (`LateInteractionReranker`). Token vectors are then computed only for the survivors, and you avoid indexing every token of the corpus.

## 5. Measured results (and what they do not prove)

Four lanes on the 14-question handbook golden set (top-5):

| Lane | recall@5 | MRR | evidence_mrr | context_recall |
| :--- | ---: | ---: | ---: | ---: |
| dense | 1.000 | 1.000 | 0.895 | 1.000 |
| hybrid | 1.000 | 1.000 | 0.875 | 0.929 |
| late_interaction | 1.000 | 0.964 | 0.881 | 1.000 |
| hybrid + late rerank | 1.000 | 1.000 | **0.917** | 1.000 |

Read this table carefully:

- **Recall is saturated**, as it is for any retriever on 25 chunks. The differences are only visible in the evidence-level metrics (Chapter 10 explains why).
- **Hybrid is *not* better than dense here.** "Hybrid always wins" is a hypothesis, not a law; on a tiny corpus fusion and MMR can demote the best chunk.
- The late-interaction gain is **modest on 25 chunks**. The large improvements reported for ColBERT-family models are on large corpora with many near-duplicates.

## 6. Security: every index is a new leak surface

A new index means a new place to forget access control. The late-interaction index filters by **tenant, role and classification before scoring**, exactly like the dense and BM25 indexes (Chapter 05). Lab 07, Part 6 proves an engineer's search never returns the restricted compensation document while an admin's does. **Rule:** any new index or cache you add must be covered by a test that proves a low-privilege user cannot read through it.

## 7. Decision guide

| Situation | Choice |
| :--- | :--- |
| Index fits in RAM and latency is fine | Do nothing. Complexity must pay rent. |
| Need ~4× cheaper with no risk | **int8** |
| Need to trade cost for quality with one model | **Matryoshka** truncation (model must support it) |
| Very large corpus, full vectors on disk | **Binary + rescoring**, tune `oversample` |
| Precision-critical queries | **Late-interaction reranker** on top-k candidates first |

## 8. Common mistakes

1. Benchmarking compression on a different embedding model than the one you deploy.
2. Truncating without re-normalising.
3. Using binary quantization **without** rescoring.
4. Indexing every token (full ColBERT) before trying it as a reranker.
5. Adding an index without an access-control test.

## 9. Further reading

Kusupati et al., *Matryoshka Representation Learning* (2022). Khattab & Zaharia, *ColBERT* (2020) and Santhanam et al., *ColBERTv2* (2021). Vendor documentation on binary and scalar quantization for your vector database (Qdrant, Weaviate, pgvector, Elasticsearch).

**Next:** Chapter 08 — hierarchical retrieval and context engineering.
