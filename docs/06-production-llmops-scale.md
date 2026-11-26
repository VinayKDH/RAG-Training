# Chapter 06 — Production Architecture, Semantic Caching & LLMOps

> **Hands-On Companion:** `labs/lab_06_production_caching_observability.ipynb`  
> **Reference Implementation:** `src/enterprise_rag/ops/` & `apps/api/`

## 1. Tenant-Isolated Semantic Caching (`TenantIsolatedSemanticCache`)
In internal enterprise copilots (IT Helpdesk, SRE Runbooks, HR Policy), 30–45% of queries cluster around recurring incidents and seasonal events (*"How do I drain a Raft leader?"* vs. *"CLI command for Raft leader failover drain"*).

### The Cross-Role Cache Poisoning Vulnerability (And Fix)
A naive semantic cache stores `(query_embedding -> answer)` globally.
- **Attack / Bug:** A `finance_analyst` asks *"What were Q3 margins?"* $\rightarrow$ answer (`78.4%`) is cached. Ten seconds later, an `intern` (`public` role) asks *"Tell me Q3 gross margins"* $\rightarrow$ cosine similarity is `0.96` $\rightarrow$ naive cache serves confidential financials to an unauthorized user!
- **Enterprise Solution (`src/enterprise_rag/ops/semantic_cache.py`):** Partition cache namespaces strictly by `f"{principal.tenant_id}::{sorted_roles_csv}"` (or validate cached `citation.doc_id` ACLs against caller principal on read) and enforce TTL eviction on document re-ingestion.

---

## 2. Streaming UX & Latency Budgets (P50 / P95 Engineering)
Users perceive an application as instantaneous if **Time-To-First-Token (TTFT) < 600 ms**, even if full generation takes 3 seconds.

### Recommended Enterprise Latency Budget (P95 = 1,800 ms)
| Pipeline Stage | P50 Budget | P95 Budget | Optimization Lever |
| :--- | :--- | :--- | :--- |
| Input Guardrails + Auth | 2 ms | 5 ms | Compiled regex + in-process JWT verification |
| Query Embedding | 18 ms | 45 ms | Local ONNX/vLLM embedding server or batched HTTP/2 keep-alive |
| Semantic Cache Lookup | 3 ms | 8 ms | Redis HNSW / Partitioned cosine scan |
| Hybrid Dense + BM25 + Graph | 15 ms | 40 ms | Parallel `asyncio.gather` across Qdrant + BM25 + Graph |
| Cross-Encoder Rerank (Top 20) | 35 ms | 90 ms | FP16 TensorRT / ONNX quantized reranker |
| LLM TTFT + SSE Citations | 320 ms | 650 ms | Emit `event: citations` **immediately** before first LLM token! |

Notice in `apps/api/main.py` (`/v1/query/stream`), our FastAPI SSE endpoint emits verified `citations` metadata **first** so the UI renders source cards within ~80ms while tokens stream progressively!

---

## 3. OpenTelemetry Observability & Drift Monitoring
Every query in `EnterpriseRAGOrchestrator` emits structured `TraceSpanRecord` spans (`guardrails`, `cache.lookup`, `crag`, `llm.generation`) shaped like OpenTelemetry spans, so they can be exported to **Arize Phoenix** or **Langfuse**. (This repository collects them in memory and returns them in API responses; the exporter is left as an exercise.)
- **Alert on Abstention Rate Spikes:** If `crag.status == "insufficient_evidence"` jumps from 6% to 25%, users are asking about a newly launched product or outage whose docs haven't been ingested yet (**Knowledge Gap Detection**).
- **Alert on Zero-Citation / Faithfulness Drop:** Signals prompt drift or model provider regressions.
- **Cost Attribution by Tenant:** Track `rag.cost.usd` per `X-Tenant-ID` header to enforce FinOps chargebacks and tiered rate limits.
