# Chapter 12 — Capstone: Design, Measure and Choose

> **Hands-on companion:** `labs/lab_12_capstone_design_review.ipynb`  
> **Prerequisites:** Chapters 07–11

## 1. The senior-engineer skill: choosing

Chapters 01–11 gave you a toolbox: hybrid search, reranking, late interaction, RAPTOR, compression, agents, adapters, a context shield. A junior engineer turns everything on. A senior engineer asks: **which of these earn their cost for *this* corpus, *this* risk profile and *this* budget — and can I prove it?**

> **Every component must pay rent**: measurable quality, latency or risk reduction. If you cannot show the number, remove the component.

## 2. A design review in four steps

### Step 1 — Candidates

| ID | Architecture | Extra moving parts |
| :--- | :--- | :--- |
| A | Dense only | none |
| B | Hybrid: dense + BM25 + RRF + reranker + MMR | BM25 index |
| C | B with late-interaction reranking | per-token vectors |
| D | B plus a RAPTOR tree | summariser, tree to keep in sync |

### Step 2 — Measure on a shared set

Quality (evidence-level), latency and extra storage, over the 14 hand-written plus synthetic questions (33 total in Lab 12):

| Candidate | evidence_mrr | context_recall | Extra storage |
| :--- | ---: | ---: | ---: |
| A dense | 0.880 | 1.000 | 0 |
| B hybrid | 0.917 | 0.970 | 0 |
| C hybrid + late | 0.934 | 1.000 | ~1 MiB (41× the vectors) |
| D hybrid + RAPTOR | 0.909 | 0.939 | ~10 KiB + upkeep |

(Latency is also recorded, but it is wall-clock on a laptop with 25 chunks; only ratios are informative and it is not part of the decision here.)

### Step 3 — A decision rule, written *before* looking for a winner

> Among candidates with `context_recall ≥ 0.90` **and** `evidence_mrr` within **0.02** of the best, choose the one with the **least extra storage**, then the lowest latency.

Writing the rule first prevents motivated reasoning ("I built the RAPTOR tree, so it must win"). Quality is a **gate**; once candidates are statistically close we prefer the **simpler** system, because fewer components means fewer incidents. Applied here the rule picks **B (hybrid)**, and C is rejected despite the best score because the extra ~1 MiB and index complexity buy only +0.017. **Exercise:** change the tolerance to 0.0 and see the decision flip — a decision that depends on a number someone picked deserves a conversation.

### Step 4 — Record it (ADR)

The lab generates an **Architecture Decision Record** from the data: decision, evidence, what was rejected, why, and — most importantly — **the conditions under which to revisit** (corpus beyond ~10k chunks, long narrative documents added, CI gate trips) plus explicit **caveats** (offline embedder, 25 chunks). A decision made on a toy corpus is a starting point; writing that down is part of the job.

## 3. Production-readiness drills

Quality is necessary, not sufficient. Lab 12 runs eight drills; each returns `True` only if the system behaves correctly:

| Drill | Proves | Chapter |
| :--- | :--- | :--- |
| tenant isolation | another tenant's admin gets nothing | 05 |
| role isolation | an engineer cannot read salaries | 05 |
| abstains when it does not know | no answer for out-of-domain questions | 04 |
| blocks direct injection | user-typed attack flagged | 05 |
| resists indirect injection | poisoned chunk quarantined, answer still correct | 11 |
| cache never serves stale answers | re-ingesting a changed document updates answers | 06 |
| deleted documents disappear | `delete_document` removes it from every index, the catalog and the cache | 06 |
| citations are grounded | minimum citation precision ≥ 0.9 | 08 |

**Run this list in CI** next to the Chapter-10 evaluation gate; together they are your release checklist.

## 4. Decision guide by situation

| If your situation is… | Start with | Add only if measurements justify |
| :--- | :--- | :--- |
| < 1k chunks, lookups | **Hybrid (B)** | nothing — a good hybrid is hard to beat |
| 10k–10M chunks, cost-sensitive | B + **int8 / Matryoshka** (Ch. 07) | binary + rescoring at the high end |
| Precision-critical (legal, medical, code) | B + **late-interaction rerank** on top-50 | full ColBERT index only with the storage budget |
| Long narrative docs, "summarise / themes" | B + **RAPTOR** | LLM summaries, `invalidate_documents` upkeep |
| Multi-part questions, several systems | **Agentic** layer with a hard budget (Ch. 09) | LLM router/rewriter behind the same interfaces |
| Untrusted or user-editable content | **Context shield + output allow-list** (Ch. 11) | LLM-based injection classifier |
| Content changes often | **Freshness policy**, ingest hashing, cache invalidation (Ch. 06, 10) | recency decay |
| Small, stable query patterns | **Query adapter**, blended (Ch. 10) | scheduled retraining behind the gate |

## 5. Course map — what each chapter contributes to a production system

```text
 ingest ──> chunk (02) ──> embed + compress (01, 07) ──> index (dense, BM25, late, RAPTOR)
                                                              │  RBAC pre-filter on every index (05)
 question ─> guardrails (05) ─> [rewrite/route/decompose (09)] ─> retrieve (03) ─> rerank (03, 07)
          ─> freshness (10) ─> shield (11) ─> compress/order (08) ─> generate ─> verify citations (08)
          ─> output filter (11) ─> answer
 around it: cache (06), telemetry (06), evaluation + CI gate (05, 10), drills (12)
```

## 6. Capstone project

Load **your own** documents with `load_enterprise_corpus(path)` (front-matter format in `docs/LAB-GUIDE.md`), write ten real questions with expected keywords, rerun Parts 1–3 of the lab, and produce your own ADR. If your decision rule picks something different from B, you have learned something true about your data.

## 7. What you should now be able to explain

- Why document-level metrics lie on small corpora, and what to measure instead.
- Why a summary tree, a cache and a late-interaction index each need their own access-control test.
- Why an agent is "a loop with a budget, permissions and an exit condition".
- Why signature-based injection detection cannot be the only defence, and what bounds the damage when it fails.
- How to justify *not* adding a component.

**Next:** Chapter 13 — the wider landscape (techniques this course deliberately does not implement).
