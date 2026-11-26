# Chapter 04 — Modular, Agentic Corrective RAG (CRAG) & GraphRAG

> **Hands-On Companion:** `labs/lab_04_agentic_crag_and_graphrag.ipynb`  
> **Reference Implementation:** `src/enterprise_rag/advanced/agentic_crag.py` & `src/enterprise_rag/advanced/graph_rag.py`

## 1. Beyond Linear Pipelines: Stateful Agentic RAG
Linear "Retrieve-Read" pipelines execute blindly: if retrieval returns irrelevant chunks, the generator still tries to weave an answer. **Agentic / Corrective RAG (CRAG)** models retrieval as a **closed-loop control system** with explicit state transitions:

```mermaid
stateDiagram-v2
    [*] --> RetrieveHybridAndGraph
    RetrieveHybridAndGraph --> GradeEvidence
    GradeEvidence --> SynthesizeGrounded : Top Score >= PASS_THRESHOLD
    GradeEvidence --> RewriteAndExpandQuery : Score < PASS_THRESHOLD & Attempts < Max
    RewriteAndExpandQuery --> RetrieveHybridAndGraph
    GradeEvidence --> SafeAbstain : Attempts Exhausted & Score < AMBIGUOUS_THRESHOLD
    SynthesizeGrounded --> [*]
    SafeAbstain --> [*]
```

### Key Architectural Patterns in Agentic RAG
1. **Query Router:** Classifies incoming requests into `vector_docs`, `structured_sql_metrics`, `multi_hop_graph`, or `direct_refusal` before spending retrieval compute.
2. **Evidence Grader (CRAG):** Evaluates whether retrieved chunks actually address the entities and predicates in the query (`CRAG_RELEVANCE_PASS_THRESHOLD`).
3. **Self-RAG Reflection Critique:** Verifies that every generated sentence entails from its cited `[chunk_id]` (`ISREL`, `ISSUP`, `ISUSE` critique tokens or post-generation NLI check).
4. **Deterministic Abstention:** Returning `"INSUFFICIENT_CONTEXT"` when evidence is absent is a **first-class product feature** in enterprise AI—it builds executive trust.

---

## 2. Enterprise GraphRAG: Solving Multi-Hop & Global Queries
Consider the question:
> *"If `BillingGateway` suffers a settlement lag incident, which Kafka cluster is involved, which team owns it, and what PagerDuty policy pages them?"*

In vector space:
- Chunk A mentions `BillingGateway -> ledger-events`.
- Chunk B mentions `CorePayments owns BillingGateway ... escalates to PD-FIN-01`.
A dense embedding of `"BillingGateway PagerDuty policy"` may retrieve Chunk A strongly while ranking Chunk B below irrelevant PagerDuty runbooks!

### How `EnterpriseGraphRAG` Solves Multi-Hop Retrieval
1. **Entity & Typed Relation Extraction:** During ingestion, extracts technical entities (`BillingGateway`, `ledger-events`, `CorePayments`, `PD-FIN-01`) and relation edges (`DEPENDS_ON`, `OWNS`, `ESCALATES_TO`, `CO_OCCURS_WITH`) into a property graph $G = (V, E, W)$.
2. **Personalized PageRank (PPR) Anchored on Seed Entities:**
   Given seed entity set $S \subset V$ matched in the query, PPR solves the stationary distribution:
   $$\boldsymbol{\pi} = (1 - \alpha)\mathbf{v}_S + \alpha \mathbf{P}^T \boldsymbol{\pi}, \quad \alpha = 0.85$$
   where $\mathbf{v}_S$ concentrates teleportation probability uniformly on $S$. Unlike naive BFS, PPR naturally penalizes "hub" nodes (like `acme_corp`) that connect to everything, while surfacing tightly coupled 2-hop neighbors!
3. **RBAC-Filtered Provenance Lookup + RRF Fusion:** Graph nodes map back to underlying `Chunk` objects, **filtered through `RBACPolicyEngine.is_authorized(principal, chunk.acl)`** so graph traversal can never leak unauthorized edges across security boundaries, and fused with Hybrid retrieval via RRF.
