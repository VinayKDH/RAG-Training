# Enterprise RAG Masterclass & Production Lab Suite

A complete **Basic-to-Principal AI Architect** curriculum, clean-architecture Python reference framework, 12 executable Jupyter Labs, and a multi-tenant FastAPI production service for **Enterprise Retrieval-Augmented Generation (RAG)**.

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

| **07** | [`docs/07-modern-embeddings-and-late-interaction.md`](docs/07-modern-embeddings-and-late-interaction.md) | [`labs/lab_07_modern_embeddings_and_late_interaction.ipynb`](labs/lab_07_modern_embeddings_and_late_interaction.ipynb) | int8 / binary quantization + rescoring, Matryoshka truncation, ColBERT-style late interaction (MaxSim) |
| **08** | [`docs/08-hierarchical-retrieval-and-context-engineering.md`](docs/08-hierarchical-retrieval-and-context-engineering.md) | [`labs/lab_08_raptor_and_context_engineering.ipynb`](labs/lab_08_raptor_and_context_engineering.ipynb) | ACL-safe RAPTOR summary trees, token-budget compression, lost-in-the-middle ordering, citation verification |
| **09** | [`docs/09-agentic-rag-and-conversation.md`](docs/09-agentic-rag-and-conversation.md) | [`labs/lab_09_agentic_rag_and_conversation.ipynb`](labs/lab_09_agentic_rag_and_conversation.ipynb) | Query routing, decomposition, budgeted tool-using agent, Self-RAG reflection gate, conversational rewriting, identity-bound sessions |
| **10** | [`docs/10-evaluation-at-scale-and-adaptation.md`](docs/10-evaluation-at-scale-and-adaptation.md) | [`labs/lab_10_evaluation_at_scale_and_adaptation.ipynb`](labs/lab_10_evaluation_at_scale_and_adaptation.ipynb) | Synthetic test sets, ablations, CI regression gate, learned query adapter, freshness / supersession |
| **11** | [`docs/11-security-deep-dive.md`](docs/11-security-deep-dive.md) | [`labs/lab_11_security_deep_dive.ipynb`](labs/lab_11_security_deep_dive.ipynb) | Indirect prompt injection, context shield, output exfiltration filter, blast-radius analysis |
| **12** | [`docs/12-capstone-and-decision-guide.md`](docs/12-capstone-and-decision-guide.md) | [`labs/lab_12_capstone_design_review.ipynb`](labs/lab_12_capstone_design_review.ipynb) | Architecture comparison, decision rule, generated ADR, production-readiness drills |
| **13** | [`docs/13-the-wider-landscape.md`](docs/13-the-wider-landscape.md) | — | Concept-only guide: long context / CAG, multimodal, learned sparse, text-to-SQL, fine-tuning vs RAG, vector DB choice (**not implemented**) |

Also: [`docs/GLOSSARY.md`](docs/GLOSSARY.md) · [`docs/LAB-GUIDE.md`](docs/LAB-GUIDE.md) (step-by-step instructions).

---

## Architectural Highlights (`src/enterprise_rag/`)
- **Clean Hexagonal Design:** Strict separation between `domain/` (immutable models + `Protocol` ports), `constants/` (centralized hyperparameters, model IDs, prompts, security patterns), and pluggable strategy implementations.
- **Zero-Friction Offline Execution + Cloud/Local Ready:** Runs 100% deterministically out-of-the-box with `DeterministicSemanticEmbedder` and `CitationAwareMockLLM` (no API keys required to execute every lab and test!), and switches seamlessly to **OpenAI**, **Anthropic**, **Ollama**, and **Qdrant** via `.env`.
- **Enterprise Security by Construction:** Pre-retrieval `RBACPolicyEngine`, tenant- and role-partitioned `TenantIsolatedSemanticCache`, PII redaction, a Prompt Injection firewall, and a context shield (quarantine + output allow-list) against *indirect* injection.
- **Measurement First:** every advanced technique ships with an ablation, an evidence-level metric and (where relevant) an access-control test; several labs report honest *negative* results.

---

## Quickstart

> **Full step-by-step instructions, expected output, exercises, and troubleshooting:
> [`docs/LAB-GUIDE.md`](docs/LAB-GUIDE.md).**

No API keys, Docker, or GPU are needed. Requires Python 3.11–3.13 (or [uv](https://docs.astral.sh/uv/), which installs it for you).

```bash
git clone https://github.com/VinayKDH/RAG-Training.git
cd RAG-Training

uv sync --extra labs --extra dev   # 1. install
uv run pytest                      # 2. verify: expect "171 passed"
make labs                          # 3. open the twelve Jupyter labs
make api                           # 4. (optional) run the API, then open http://localhost:8000/ui/
```

Not using uv? Run `python3.12 -m venv .venv && source .venv/bin/activate && pip install -e ".[labs,dev]"` instead.

## What is and is not implemented

| Capability | Status |
| :--- | :--- |
| Offline mock embedder + LLM, all labs, all tests | Working |
| Qdrant vector store | Working: unit tests in-process; ingest and RBAC verified against the pinned Docker container (`qdrant-client` 1.11 matches server 1.11.3) |
| OpenAI / Anthropic / Ollama adapters | Code present, not yet run against a real service |
| Interactive web UI (`/ui`) | Working, vanilla JS, no build step, 15 pages covering labs 01–12. Sandbox only: see `RAG_LAB_MODE` in the lab guide |
| Advanced modules (late interaction, RAPTOR, agentic RAG, conversation, adapter, freshness, context shield) | Working and tested offline; the LLM-based variants (`LLMSummarizer`, `LLMQuestionWriter`) and all heuristics have **not** been run against a real LLM |
| Web UI pages for the advanced modules | Working: late interaction, context, RAPTOR, agentic, conversational, ablation gate, freshness, injection lab, capstone |
| Chapter 13 techniques (CAG, multimodal retrieval, SPLADE, text-to-SQL, ...) | **Concept-only**; not implemented or measured |
| Redis semantic cache, OpenTelemetry/Phoenix export | **Not implemented** (the cache is in-memory and spans are returned in API responses only) |
| PostgreSQL `pgvector` | Reference schema only (`infra/postgres/init_pgvector.sql`) |

`make infra-up` starts Qdrant, Postgres, Redis, and Phoenix, but only Qdrant is currently used by the code.

## License

MIT. See [`LICENSE`](LICENSE).
