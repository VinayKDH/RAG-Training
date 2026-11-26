# Enterprise RAG Masterclass & Production Lab Suite

A complete **Basic-to-Principal AI Architect** curriculum, clean-architecture Python reference framework, 6 executable Jupyter Labs, and a multi-tenant FastAPI production service for **Enterprise Retrieval-Augmented Generation (RAG)**.

---

## Curriculum & Hands-On Lab Map

| Module | Architect Textbook Chapter | Interactive Jupyter Lab | Core Engineering Capabilities |
| :--- | :--- | :--- | :--- |
| **00** | [`docs/00-architecture-blueprint.md`](docs/00-architecture-blueprint.md) | — | Reference topology, 7 Naive RAG failure modes, ADR trade-off matrix |
| **01** | [`docs/01-foundations-vector-math.md`](docs/01-foundations-vector-math.md) | [`labs/lab_01_naive_rag_from_scratch.ipynb`](labs/lab_01_naive_rag_from_scratch.ipynb) | L2-normalized cosine/dot geometry, zero-framework Naive RAG, failure mode diagnosis |
| **02** | [`docs/02-ingestion-and-chunking.md`](docs/02-ingestion-and-chunking.md) | [`labs/lab_02_chunking_and_ingestion.ipynb`](labs/lab_02_chunking_and_ingestion.ipynb) | Fixed vs. Table-Aware vs. Semantic Breakpoint vs. Parent-Child Contextual Chunking, SHA-256 idempotent ingestion |
| **03** | [`docs/03-hybrid-retrieval-reranking.md`](docs/03-hybrid-retrieval-reranking.md) | [`labs/lab_03_hybrid_search_and_reranking.ipynb`](labs/lab_03_hybrid_search_and_reranking.ipynb) | Okapi BM25 from scratch, Reciprocal Rank Fusion (RRF), Multi-Query/HyDE/Step-Back, Cross-Interaction Reranker + MMR |
| **04** | [`docs/04-agentic-and-graph-rag.md`](docs/04-agentic-and-graph-rag.md) | [`labs/lab_04_agentic_crag_and_graphrag.ipynb`](labs/lab_04_agentic_crag_and_graphrag.ipynb) | Entity-Relation GraphRAG + Personalized PageRank (PPR), Corrective RAG (CRAG) self-healing state machine |
| **05** | [`docs/05-eval-security-governance.md`](docs/05-eval-security-governance.md) | [`labs/lab_05_evaluation_rbac_guardrails.ipynb`](labs/lab_05_evaluation_rbac_guardrails.ipynb) | Recall@K, MRR, NDCG@K, RAG Triad (Precision, Recall, Faithfulness, Relevance), Zero-Trust RBAC pre-filtering, PII & Injection Guardrails |
| **06** | [`docs/06-production-llmops-scale.md`](docs/06-production-llmops-scale.md) | [`labs/lab_06_production_caching_observability.ipynb`](labs/lab_06_production_caching_observability.ipynb) | Tenant-isolated Semantic Cache, Span Tracing & Cost FinOps, FastAPI SSE Citation Streaming |

---

## Architectural Highlights (`src/enterprise_rag/`)
- **Clean Hexagonal Design:** Strict separation between `domain/` (immutable models + `Protocol` ports), `constants/` (centralized hyperparameters, model IDs, prompts, security patterns), and pluggable strategy implementations.
- **Zero-Friction Offline Execution + Cloud/Local Ready:** Runs 100% deterministically out-of-the-box with `DeterministicSemanticEmbedder` and `CitationAwareMockLLM` (no API keys required to execute every lab and test!), and switches seamlessly to **OpenAI**, **Anthropic**, **Ollama**, and **Qdrant** via `.env`.
- **Enterprise Security by Construction:** Pre-retrieval `RBACPolicyEngine`, tenant- and role-partitioned `TenantIsolatedSemanticCache`, PII redaction, and Prompt Injection firewall.

---

## Quickstart

### 1. Install Environment (via `uv`)
```bash
uv sync --extra labs --extra dev
```

### 2. Run Automated Verification Suite
```bash
uv run pytest
```

### 3. Launch Interactive Jupyter Labs
```bash
uv run jupyter lab labs/
```

### 4. (Optional) Spin Up Production Infrastructure (Qdrant, Postgres/pgvector, Redis, Arize Phoenix)
```bash
cp .env.example .env
docker compose -f infra/docker-compose.yml up -d
```

### 5. Run Capstone Enterprise FastAPI Service
```bash
uv run uvicorn apps.api.main:app --reload --port 8000
```

Test RBAC-enforced query & SSE streaming:
```bash
# SRE Principal querying SEV-1 Runbook
curl -s http://localhost:8000/v1/query \
  -H "Content-Type: application/json" \
  -H "X-Tenant-ID: acme_corp" \
  -H "X-User-Roles: sre" \
  -d '{"question": "What exact CLI command drains a Raft leader during ERR_SHARD_QUORUM_429?"}' | python3 -m json.tool
```
