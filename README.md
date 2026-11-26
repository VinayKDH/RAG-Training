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

> **Full step-by-step instructions, expected output, exercises, and troubleshooting:
> [`docs/LAB-GUIDE.md`](docs/LAB-GUIDE.md).**

No API keys, Docker, or GPU are needed. Requires Python 3.11–3.13 (or [uv](https://docs.astral.sh/uv/), which installs it for you).

```bash
git clone https://github.com/VinayKDH/RAG-Training.git
cd RAG-Training

uv sync --extra labs --extra dev   # 1. install
uv run pytest                      # 2. verify: expect "63 passed"
make labs                          # 3. open the six Jupyter labs
make api                           # 4. (optional) run the API, then open http://localhost:8000/ui/
```

Not using uv? Run `python3.12 -m venv .venv && source .venv/bin/activate && pip install -e ".[labs,dev]"` instead.

## What is and is not implemented

| Capability | Status |
| :--- | :--- |
| Offline mock embedder + LLM, all labs, all tests | Working |
| Qdrant vector store | Working (adapter tested in-process; not yet against the Docker container) |
| OpenAI / Anthropic / Ollama adapters | Code present, not yet run against a real service |
| Interactive web UI (`/ui`) | Working, vanilla JS, no build step. Sandbox only: see `RAG_LAB_MODE` in the lab guide |
| Redis semantic cache, OpenTelemetry/Phoenix export | **Not implemented** (the cache is in-memory and spans are returned in API responses only) |
| PostgreSQL `pgvector` | Reference schema only (`infra/postgres/init_pgvector.sql`) |

`make infra-up` starts Qdrant, Postgres, Redis, and Phoenix, but only Qdrant is currently used by the code.
