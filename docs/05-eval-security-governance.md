# Chapter 05 — Enterprise Evaluation, Zero-Trust RBAC & Guardrails

> **Hands-On Companion:** `labs/lab_05_evaluation_rbac_guardrails.ipynb`  
> **Reference Implementation:** `src/enterprise_rag/evaluation/` & `src/enterprise_rag/security/`

## 1. Dual-Layer Evaluation: Classical IR + The RAG Triad
Never evaluate RAG end-to-end as a black box. When an answer is wrong, you must immediately isolate whether **Retrieval failed** or **Generation failed**.

### Layer 1: Deterministic Information Retrieval Metrics (`ir_metrics.py`)
Evaluated against a curated `golden_eval_dataset.json` on every pull request in CI:
- **$\text{Recall}@K$:** Fraction of ground-truth relevant documents present in top-$K$. Primary metric for chunking + hybrid search tuning.
- **$\text{MRR}$ (Mean Reciprocal Rank):** $\frac{1}{|Q|}\sum \frac{1}{\text{rank}_1}$. Measures how high the *first* relevant document appears.
- **$\text{NDCG}@K$ (Normalized Discounted Cumulative Gain):**
  $$\text{DCG}@K = \sum_{i=1}^{K} \frac{\text{rel}_i}{\log_2(i + 1)}, \qquad \text{NDCG}@K = \frac{\text{DCG}@K}{\text{IDCG}@K}$$
  Primary metric for **Reranker** evaluation because it rewards placing relevant chunks at rank 1 over rank 5.

### Layer 2: The RAG Triad (`RAGTriadEvaluator` in `rag_triad.py`)
1. **Context Recall & Context Precision (Query $\leftrightarrow$ Context):** Did we retrieve all needed facts and rank signal above noise?
2. **Faithfulness / Groundedness (Context $\leftrightarrow$ Answer):** Can every claim/fact in the generated answer be verified directly from the retrieved context chunks? ($< 0.95$ indicates hallucination!)
3. **Answer Relevance (Query $\leftrightarrow$ Answer):** Does the answer directly address the user's question without evasive tangents?

---

## 2. Zero-Trust Document-Level RBAC / ABAC Architecture
In enterprise RAG, **an LLM cannot enforce access control in its system prompt**. Telling an LLM *"Do not reveal salaries to non-HR users"* while passing HR chunks in the context window is trivially defeated by indirect or direct prompt injection.

### Non-Negotiable Security Invariants
1. **Pre-Retrieval Metadata Filtering (`SEC-RAG-04`):**
   - Qdrant: `Filter(must=[FieldCondition(key="tenant_id", ...), FieldCondition(key="allowed_roles", match=MatchAny(...))])` using indexed HNSW payload filters (`filterable HNSW`).
   - PostgreSQL `pgvector`: Composite B-Tree/GIN indexes + PostgreSQL **Row-Level Security (`ENABLE ROW LEVEL SECURITY`)** bound to `app.current_tenant` (`infra/postgres/init_pgvector.sql`).
2. **ACL Sync Latency SLA:** When a user is removed from `finance_analyst` in Okta/Entra ID or a Google Drive doc is unshared, ACL metadata on indexed chunks must update via webhook/CDC without requiring re-embedding!
3. **Defense-in-Depth Guardrails (`EnterpriseGuardrails`):**
   - **Input Firewall:** Detects instruction-override, system-prompt exfiltration, and RBAC-bypass jailbreak signatures before hitting retrieval or LLM spend.
   - **PII Redaction:** Strips SSNs, payment card PANs, emails, and cloud API secrets (`sk-...`, `AKIA...`) at both ingestion and query boundaries.
