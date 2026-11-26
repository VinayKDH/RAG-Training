# Chapter 02 — Enterprise Data Ingestion, Chunking & ANN Indexing

> **Hands-On Companion:** `labs/lab_02_chunking_and_ingestion.ipynb`  
> **Reference Implementation:** `src/enterprise_rag/ingestion/` & `infra/postgres/init_pgvector.sql`

## 1. Ingestion Engineering: Idempotency & Lineage
Production knowledge bases mutate continuously. Re-ingesting 50,000 Confluence pages nightly without change detection wastes thousands of dollars in embedding API calls and creates duplicate orphan chunks when documents shrink.

### Production Ingestion Checklist
- **Content-Addressed Deduplication:** Compute `SHA-256(normalized_content)` per document (`IngestionPipeline` in `src/enterprise_rag/ingestion/pipeline.py`). Skip unchanged documents; atomically delete stale chunk IDs for modified `doc_id`s before upserting new chunks.
- **Pre-Embedding PII Scrubbing:** Redact SSNs, PANs, and API secrets *before* calling the embedding API—vectors can be partially inverted via embedding inversion attacks!
- **Rich Governance Metadata:** Attach `tenant_id`, `classification`, `allowed_roles`, `section_path`, `owner_team`, and `version` to every chunk payload.

---

## 2. Comparing the 4 Core Chunking Architectures

### Strategy A: Fixed-Window Token Chunking (`FixedTokenChunker`)
Splits every $W$ tokens with $O$ token overlap (typically 10–20% overlap).
- **Pros:** Fast, deterministic, zero parser complexity.
- **Failure Mode:** Cuts Markdown/HTML tables in half—row `| Enterprise Scale | 1500 RPS | 3000 RPS |` loses its column header `| Plan Tier | Sustained RPS | Burst RPS |`, making numerical answers ambiguous or wrong.

### Strategy B: Structure- & Table-Aware Chunking (`MarkdownStructureChunker`)
Parses heading AST (`# H1 > ## H2 > ### H3`) and repeats table column headers onto every split row batch.
- **Pros:** Preserves structural integrity of tables, code blocks, and runbook procedures.

### Strategy C: Semantic Breakpoint Chunking (`SemanticBreakpointChunker`)
Embeds individual sentences $s_1, \dots, s_m$, computes adjacent cosine divergence $d_i = 1 - \cos(\mathbf{e}_i, \mathbf{e}_{i+1})$, and splits wherever $d_i > \text{Percentile}_{p}(d)$ (e.g., $p = 75$).
- **Pros:** Adapts dynamically to topic shifts in unstructured transcripts or essays.
- **Cons:** Requires sentence-level embedding pass during ingestion.

### Strategy D: Parent-Child ("Small-to-Big") + Contextual Retrieval (`ParentChildChunker`)
1. **Small Child Chunks (60–100 tokens)** are embedded for surgical vector alignment.
2. **Contextual Prefix Enrichment** prepends `[Document: {title} | Section: {section_path} | Classification: {classification}]` prior to embedding and BM25 indexing (Anthropic's *Contextual Retrieval* technique reduces retrieval failure rates by ~35–49%).
3. **Parent Context Substitution:** At synthesis time, `chunk.generation_text` swaps the child snippet for its full 300–500 token parent section (deduplicated by `parent_chunk_id`) so the LLM sees complete surrounding caveats and CLI flags.

---

## 3. Approximate Nearest Neighbor (ANN) Index Internals & Memory Sizing

### HNSW (Hierarchical Navigable Small World)
Used by Qdrant, pgvector (`USING hnsw`), Weaviate, and OpenSearch:
- Builds multi-layer proximity graphs; search starts at sparse top layer and greedily descends to layer 0.
- **`M` (max edges per node, default 16–32):** Higher `M` improves recall on high-dimensional data at linear RAM cost.
- **`ef_construction` (default 128–256):** Build-time candidate beam width.
- **`ef_search` (query-time beam width):** Tune dynamically per tenant SLA (e.g., `ef_search=64` for <10ms latency; `ef_search=256` for compliance audits).

### Vector RAM Capacity Planning Formula
For $N$ vectors of dimension $d$:
- **Float32 (`4 bytes`):** $\text{RAM}_{\text{fp32}} \approx N \times d \times 4 \times 1.35\text{ (HNSW graph overhead)}$
  - *Example:* $10\text{M chunks} \times 1536\text{ dims} \times 4\text{ B} \times 1.35 \approx \mathbf{82.9\text{ GB RAM}}$.
- **Scalar Quantization (`int8`, `1 byte`):** $\approx \mathbf{20.7\text{ GB RAM}}$ (75% savings, <0.6% Recall@10 loss).
- **Binary Quantization (`1 bit`) + Oversampling Rescore:** $\approx \mathbf{2.6\text{ GB RAM}}$ (32x compression; oversample $4\times$ in Hamming space and rescore fp32 vectors from disk/mmap).
