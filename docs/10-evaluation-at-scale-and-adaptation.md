# Chapter 10 — Evaluation at Scale, Regression Gates, Adaptation & Freshness

> **Hands-on companion:** `labs/lab_10_evaluation_at_scale_and_adaptation.ipynb`  
> **Reference implementation:** `src/enterprise_rag/evaluation/` (`synthetic.py`, `ablation.py`, `regression_gate.py`), `src/enterprise_rag/training/`, `src/enterprise_rag/retrieval/freshness.py`  
> **Prerequisites:** Chapter 05 (IR metrics, RAG triad)

> *If you cannot measure it, every change is a guess — and most "improvements" to a RAG system make something else worse.*

## 1. From five test questions to an evaluation system

Chapter 05 evaluated a hand-written golden set. A real team needs:

1. **Breadth** — hundreds of questions, kept current (→ synthetic test sets).
2. **Diagnosis** — which component earns its keep (→ ablation).
3. **Enforcement** — a CI gate that blocks regressions (→ regression gate).
4. **Honest tuning** — know what an optimisation *costs* (→ adapter, seen vs unseen).
5. **Knowledge hygiene** — stale and superseded content (→ freshness).

## 2. Synthetic test sets

Ask a model (here: templates; in production `LLMQuestionWriter`) to write a question from each of your own chunks. Every case then has a **known source chunk and known answer**. Three design decisions matter more than the generator:

| Decision | Why | Implementation |
| :--- | :--- | :--- |
| **Run as a role that may read the source** | A restricted chunk asked about as `admin` tests a user who does not exist | `SyntheticCase.roles` ⊆ the chunk's `allowed_roles`; `admin` only when it is the only reader |
| **Record `source_chunk_id`** | A failure then names the missed chunk | field on every case |
| **Filter leakage** | A question that copies its answer sentence measures nothing | `copy_ratio` > `SYNTHETIC_MAX_COPY_RATIO` (0.6) drops the case |

The Lab 10 demo: a leaky question has copy ratio 0.78, a genuinely rephrased one 0.22, and a deliberately lazy writer that echoes the answer produces **zero** cases.

**Limits.** Synthetic questions are templated and mostly single-fact, so they **disagree with the hand-written set about which lane is best** (the golden set favours dense retrieval, the synthetic set sparse/hybrid in Lab 10). Neither is "right". Use synthetic data for **breadth and regression detection**, keep a small hand-written set for **realism**, and never tune on the synthetic set alone.

## 3. Two families of metrics

| Family | Metrics | Question | Weakness |
| :--- | :--- | :--- | :--- |
| **Document level** | recall@k, MRR, NDCG@k | Did we find the right *file*? | **Saturates** on small corpora and hides weak retrievers |
| **Evidence level** | `evidence_mrr`, `context_recall` | Did the retrieved *text* contain the facts? | Needs expected keywords per case |

`evidence_mrr` is the reciprocal rank of the first chunk containing **every** expected fact; `context_recall` is the share of facts present anywhere in the top-k. In Lab 10 every lane has recall@5 = 1.0 — yet the evidence metrics clearly separate them.

## 4. Ablation

An `AblationRunner` executes each strategy over the same questions, **each as the role the question was written for**, and reports comparable rows plus a per-category breakdown. A strategy is any function `(query, principal, top_k) → ranked chunks` (`StrategyRunner`), which is how late interaction (Chapter 07), RAPTOR (Chapter 08) and your own experiments plug in with no changes.

## 5. The regression gate

A gate compares a candidate to a stored baseline and fails if any metric drops by more than `tolerance` (default 0.02):

```python
gate = RegressionGate(tolerance=0.02)
result = gate.check(baseline_metrics, candidate_metrics)   # GateResult(passed, failures, deltas)
```

Design rules, each enforced by a test:

1. **Fail closed.** A metric missing from the candidate fails the gate; otherwise deleting a metric bypasses it.
2. **Baselines live in git** (`RegressionGate.save_baseline` writes JSON) and change only in a **reviewed** pull request.
3. **Gate on evidence-level metrics.**

### The result that matters most

A realistic regression: someone "optimises" chunking to 12-word chunks.

| Metric | Baseline | 12-word chunks |
| :--- | ---: | ---: |
| recall@5 / MRR / NDCG | 1.000 | 1.000 |
| evidence_mrr | 0.875 | **0.482** |
| context_recall | 0.929 | **0.750** |

A gate on document metrics **passes** this change (every document is still found) while users receive fragments that no longer contain whole answers. The evidence-level gate fails it. *A gate that cannot see the regression is worse than no gate: it manufactures confidence.*

Sketch of the CI step (the notebook exercises the same functions):

```yaml
- run: uv run pytest                       # unit tests + notebooks
- run: uv run python scripts/eval_gate.py  # load baseline JSON, run AblationRunner, RegressionGate.check
```

(The `scripts/eval_gate.py` entry point is left to you as an exercise; it is ~15 lines using the APIs above.)

## 6. Adapting retrieval from query logs

A `LinearQueryAdapter` learns a small matrix `W` so that `W·q` is closer to its relevant chunk and farther from **hard negatives** (chunks that currently look relevant but are not), using an InfoNCE-style contrastive loss:

$$\mathcal{L} = -\log \frac{e^{s(Wq, d^+)/\tau}}{e^{s(Wq, d^+)/\tau} + \sum_{d^-} e^{s(Wq, d^-)/\tau}} + \lambda \lVert W - I \rVert^2$$

Documents are **not** re-embedded, so the index is untouched and rollback is one line. The `λ` term pulls `W` toward the identity ("do nothing"), and `transform(q, blend)` mixes adapted and original vectors.

### The trade-off nobody puts in the tutorial

MRR on held-out queries (Lab 10):

| Test set | No adapter | Adapter | Adapter, blend 0.3 |
| :--- | ---: | ---: | ---: |
| Seen topics (new phrasings) | 0.385 | **0.836** | 0.610 |
| **Unseen topics** | 0.489 | **0.351** | 0.388 |

Training loss falls 2.07 → 0.07 (it always does). The honest question is whether it helps what it has **not** seen — and here it **hurts**. Fine-tuning specialises. Mitigations, in order: blend, regularise toward identity, **evaluate on unseen topics before shipping**, retrain on a schedule behind the Chapter-10 gate. Choose this over full embedding fine-tuning when you have little data, no GPU, and need a one-line rollback.

**Caveat.** 16 training queries on 25 chunks is a toy; the *shape* of the trade-off is the lesson, not the numbers.

## 7. Freshness and supersession

Documents age: a superseded policy still ranks beside its replacement (the Lab 08 answer cited both "45 minutes" and "20 minutes"), and old documents can outrank new ones. Documents declare `effective_date` and `supersedes` in front-matter; `FreshnessPolicy` hides superseded documents and optionally applies a recency half-life.

### Supersession is per reader

Hiding `old` whenever *any* document supersedes it is wrong twice over:

- If the replacement is **restricted** and the reader cannot see it, hiding the old policy leaves them with no answer **and proves a hidden document exists** (an information leak).
- Correct behaviour: compute supersession **only from documents this reader is authorised to see** (`FreshnessPolicy.from_authorized_chunks`). If they cannot see the new one, the old one stays.

Lab 10 proves both directions with a two-document corpus (employee sees `old`; admin sees `new`).

## 8. Common mistakes

1. Reporting only document-level metrics.
2. Tuning on the synthetic set and reporting its score.
3. Gates that skip missing metrics, or whose baselines update automatically.
4. Shipping an adapter after measuring only topics it trained on.
5. Computing "newest document wins" globally instead of per reader.
6. LLM-as-judge scores with no human-labelled sample to calibrate them.

## 9. Further reading

Es et al., *RAGAS* (2023). Saad-Falcon et al., *ARES* (2023). The BEIR and MTEB benchmark papers for why generic leaderboards must not replace your own evaluation.

**Next:** Chapter 11 — security deep dive.
