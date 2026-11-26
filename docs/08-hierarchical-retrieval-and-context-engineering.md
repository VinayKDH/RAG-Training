# Chapter 08 — Hierarchical Retrieval (RAPTOR) & Context Engineering

> **Hands-on companion:** `labs/lab_08_raptor_and_context_engineering.ipynb`  
> **Reference implementation:** `src/enterprise_rag/advanced/raptor.py`, `src/enterprise_rag/context/`  
> **Prerequisites:** Chapters 02–03 (chunking, hybrid retrieval), Chapter 05 (RBAC)

## 1. Two problems retrieval alone does not solve

1. **Abstraction.** *"What are our engineering reliability practices overall?"* is answered by no single chunk. A flat index of small chunks can only return fragments.
2. **The last mile.** Once you have good evidence: what exactly goes into the prompt, in what order, in how many tokens — and how do you *check* the model used it honestly?

The first is addressed by **hierarchical retrieval (RAPTOR)**; the second by **context engineering** and **citation verification**.

## 2. RAPTOR: a tree of summaries

RAPTOR (Sarthi et al., 2024 — *Recursive Abstractive Processing for Tree-Organized Retrieval*) builds a tree bottom-up:

```text
Level 2        [ summary of summaries ]
                 /                \
Level 1   [ summary A ]       [ summary B ]        cluster similar chunks, summarise each cluster
            /   |   \            /     \
Level 0   c1   c2   c3         c4      c5          your ordinary chunks (leaves)
```

Algorithm (see `RaptorTreeBuilder.build`):

1. Embed the current level's chunks.
2. **Cluster** them (k-means with `k = ⌈n / branching_factor⌉`; deterministic initialisation so builds are reproducible).
3. **Summarise** each cluster (`ExtractiveSummarizer` offline; `LLMSummarizer` in production).
4. The summaries become the next level. Repeat until fewer than two nodes remain or no compression happens.

At query time all nodes of all levels are searched in one **collapsed tree** pool, so a broad question can match a high-level summary while a precise one still matches a leaf (`RaptorIndex.search_with_leaves` fuses both with RRF).

### 2.1 The security trap

If one cluster mixes a public chunk and a restricted salary chunk, the summary contains salary facts and **you have just widened access**. Most tutorials never mention this.

The defence is structural: **cluster only among chunks that share an identical ACL**, so a summary inherits exactly the ACL of its children and can never be more permissive than any of them. `RaptorIndex.acl_violations()` independently re-checks every node against its sources, and Lab 08 asserts it returns an empty list and that an engineer's search never returns the restricted summary.

Provenance matters too: every node records `source_doc_ids` and `child_ids`, so when a document changes you can call `invalidate_documents()` to drop exactly the stale summaries. **Summaries are derived data; they inherit security and freshness obligations from their sources.**

### 2.2 An honest negative result

| Retriever | evidence_mrr | context_recall |
| :--- | ---: | ---: |
| hybrid (leaves only) | 0.875 | 0.929 |
| hybrid + RAPTOR | 0.857 | 0.857 |
| RAPTOR only | 0.514 | 0.607 |

RAPTOR does **not** help on this corpus, and that is the expected result: 25 chunks in short reference documents leave little to summarise, summaries compete with their own children for the top-k, and the golden questions are detail lookups that summaries blur. RAPTOR's published gains are on **long narrative documents** and **thematic questions**.

| Use RAPTOR when | Skip it when |
| :--- | :--- |
| Long reports, books, transcripts | Short reference docs |
| "Summarise / compare / themes" questions | Fact lookups |
| You can afford a build step + LLM cost | You need instant, cheap re-indexing |

## 3. Context engineering

Context is a **budget**, not a bucket. Longer prompts cost more, run slower, and can be *less* accurate. Three levers:

### 3.1 Budget and compression

**Truncation** keeps whole chunks in rank order until tokens run out. It is cheap but blind: the rank-1 chunk is often long and mostly irrelevant.

**Extractive compression** (`ExtractiveCompressor`) splits chunks into sentences, scores each by similarity to the question, and keeps the best sentences that fit the budget — preserving original chunk ids so citations still resolve. It can never invent text.

Share of expected answer facts surviving a token budget, averaged over 14 questions (raw context ≈ 307 tokens):

| Budget (tokens) | Truncation | Compression |
| ---: | ---: | ---: |
| 40 | 0.21 | **0.71** |
| 70 | 0.50 | **0.79** |
| 100 | 0.71 | 0.86 |
| 150 | 0.86 | 0.93 |
| 250 | 0.93 | 0.93 |

At tight budgets compression keeps far more of the answer; as the budget grows they converge. **Risk:** an extractive compressor can still drop a qualifier ("except for Tier 1"). Always evaluate with and without it (Chapter 10).

### 3.2 Ordering: lost in the middle

Liu et al. (2023, *Lost in the Middle*) found LLM accuracy is highest when the relevant passage is at the **start or end** of the context and lowest in the **middle**. The cheap mitigation interleaves the ranking so the best chunks occupy the edges (`reorder_for_attention`):

```text
retrieval order: 1 2 3 4 5   ->   prompt order: 1 3 5 4 2    (weakest evidence sits in the middle)
```

> **We cannot demonstrate the effect offline.** The mock LLM extracts by keyword and has no attention to fool. The tests prove the reordering is *correct*; whether it helps depends on your model. Newer long-context models show a weaker effect. Measure with your own model before relying on it.

## 4. Citation verification: grounding is not truth

A citation is a *claim*. `CitationVerifier` classifies every answer sentence:

| Status | Meaning |
| :--- | :--- |
| `supported` | the cited chunk really contains the claim |
| `miscited` | the claim is in the evidence, but not in the chunk it cites |
| `uncited` | no citation |
| `unsupported` | cites something that does not support it, **or an id that does not exist** |

Reported as `citation_precision` (of citations made, how many are right) and `citation_recall` (of sentences, how many are properly supported). Invented ids count as failures, so a fabricated source cannot inflate precision.

**What it does not prove.** The genuine answer in Lab 08 contains both "45 minutes" (current policy) and "20 minutes" (superseded policy), and both sentences are `supported`, because both *are* in the evidence. **Verification proves grounding, not correctness**; stale content needs the freshness policy (Chapter 10). Its matching is also lexical: a sentence with a changed number may still pass. Production systems add an NLI model or an LLM judge on top.

## 5. Common mistakes

1. Mixing ACLs inside a summary cluster.
2. Adopting RAPTOR for lookup questions and never measuring it.
3. Truncating the tail and assuming the answer is in the first chunk.
4. Reordering for "attention" without ever testing on your model.
5. Treating "all citations are supported" as "the answer is correct".

## 6. Further reading

Sarthi et al., *RAPTOR* (2024). Liu et al., *Lost in the Middle* (2023). Jiang et al., *LLMLingua* (2023) for learned prompt compression (not implemented here).

**Next:** Chapter 09 — agentic RAG and conversational memory.
