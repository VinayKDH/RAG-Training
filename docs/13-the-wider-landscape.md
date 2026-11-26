# Chapter 13 — The Wider Landscape (Concept Guide)

> **Status: concept-only.** Nothing in this chapter is implemented in the reference code, and none of it was run or measured for this course. It is a map of techniques you will meet, with the question each one answers and **how you would evaluate it using the harness from Chapters 10 and 12**.
>
> **This field moves quickly.** The summaries below reflect widely documented work; check current papers and vendor documentation before making a decision, and treat any specific model or product name as an example, not a recommendation.

## How to use this chapter

For each technique, ask the Chapter-12 questions: *What does it improve? What does it cost? How would I measure it on my data? What new security surface does it add?* If you cannot answer the third, do not adopt it.

## 1. Long context vs RAG vs cache-augmented generation (CAG)

| Approach | Idea | Strong when | Weak when |
| :--- | :--- | :--- | :--- |
| **RAG** | Retrieve a few relevant chunks per question | Large or changing corpora, per-user access control, citations required | Questions needing the *whole* document; poor retrieval |
| **Long context** | Put the whole corpus in the prompt | Small stable corpus, one-off analysis | Cost and latency per call; accuracy can degrade in the middle (Chapter 08); **no per-user ACL** — everything in the prompt is visible |
| **CAG** | Pre-load a small static corpus into the model's KV cache and reuse it | Small, static, single-audience knowledge base; very low latency | Corpus changes, large corpora, multi-tenant access control |

**Key point for enterprises:** long context and CAG put *everything* in one context, so they cannot enforce Chapter-05 access control. They suit public or single-audience knowledge. **Evaluate:** run the same golden set through each and compare accuracy, cost and latency; add an access-control drill.

## 2. Multimodal and document-image retrieval

Real enterprise knowledge lives in PDFs with tables, charts and scans. The classic route is OCR/layout parsing → text chunks. Newer **vision-language retrievers** (the ColPali line of work) embed *page images* directly, using late interaction over image patches, which can preserve tables and figures that OCR mangles.

- **Costs:** large token-vector storage (Chapter 07's multiplier, worse), GPU inference, new evaluation data.
- **Security:** images can carry hidden instructions or low-contrast text (indirect injection, Chapter 11); sanitise and allow-list outputs as before.
- **Evaluate:** build a test set of questions whose answers live in tables/figures; compare OCR-text RAG vs image retrieval on `context_recall`.

## 3. Learned sparse retrieval (SPLADE and relatives)

BM25 matches exact words. **Learned sparse** models predict *weighted term expansions* (adding related words the text never contained) while keeping an inverted-index architecture. They sit between BM25 and dense search: better vocabulary mismatch handling than BM25, easier to serve than dense vectors in some stacks. **Evaluate:** add it as another `StrategyRunner` in the ablation (Chapter 10) next to `sparse` and `dense`.

## 4. Contextual retrieval and late chunking

Two ways to stop chunks from losing their surroundings:

- **Contextual retrieval:** have an LLM prepend a short "where this chunk sits in the document" blurb to each chunk before embedding/BM25. (Our `contextualized_content` field and the parent-child chunker in Chapter 02 implement the *plumbing and a deterministic heading-based version*, not the LLM-generated blurb.)
- **Late chunking:** run a long-context embedding model over the whole document first, then pool token embeddings into chunk vectors, so each chunk vector "knows" its context.

**Evaluate:** both change what is embedded, so measure `evidence_mrr` and `context_recall` per category, and watch indexing cost (an LLM call per chunk).

## 5. Learned rerankers and the retrieval stack

Production stacks usually add a **cross-encoder reranker** (a model reading query and passage together) after cheap first-stage retrieval. Our `CrossInteractionReranker` is a deterministic stand-in, and the late-interaction reranker (Chapter 07) is another option. **Evaluate:** swap the reranker behind the `Reranker` protocol and compare `evidence_mrr` and p95 latency; rerankers are often the best quality-per-cost upgrade.

## 6. GraphRAG at scale

Chapter 04 builds an entity graph with Personalized PageRank. Large-scale GraphRAG approaches additionally **detect communities and pre-summarise them** to answer corpus-wide questions ("what are the main themes?"), an idea related to RAPTOR (Chapter 08) built on a graph instead of clusters. **Costs:** heavy LLM extraction at index time, graph maintenance. **Security:** extracted entities and summaries inherit ACL obligations (Chapter 08, 2.1) — a point worth testing explicitly, as we did for RAPTOR.

## 7. Tool and protocol ecosystems (including MCP)

Agents increasingly discover tools through standard protocols (the Model Context Protocol is one). Retrieval then includes **tool retrieval**: picking which of hundreds of tools to offer a model. **Security:** every connected tool is attack surface (Chapter 09); tool descriptions and outputs are untrusted text and can carry injection (Chapter 11). Run tools with the **user's** identity, narrow scopes, and a hard budget.

## 8. Structured data: text-to-SQL and hybrid answers

Questions like "total ARR by region last quarter" are better answered by **querying a database** than by retrieving text. Approaches generate SQL from a schema and execute it, then explain the result. **Risks:** a model writing SQL is a code-execution surface — use read-only connections, row-level security bound to the caller's identity, query cost limits and an allow-list of tables. **Evaluate:** execution accuracy on a labelled set of question→result pairs, not text similarity.

## 9. Fine-tuning vs RAG

| Goal | Better tool |
| :--- | :--- |
| Inject **facts** that change, with citations and per-user access | **RAG** |
| Change **style, format or behaviour** | Fine-tuning |
| Improve **retrieval** for your domain vocabulary | Fine-tune the **embedding/reranker** (Chapter 10's adapter is the lightweight cousin) |

They are complementary: RAG for knowledge, fine-tuning for behaviour. Fine-tuning a model on confidential documents also **bakes them into the weights**, where Chapter-05 access control no longer applies.

## 10. Evaluation tooling and LLM judges

Frameworks exist for RAG evaluation (RAGAS and ARES are well-known examples) and for tracing and experiment tracking. Most rely on an **LLM as judge**, which brings its own failure modes: position bias, self-preference, verbosity bias and run-to-run variance. **Always calibrate a judge against a human-labelled sample** and report agreement before trusting its scores in a gate (Chapter 10). Our heuristic faithfulness and citation checks are deliberately simple and deterministic so they can serve as a baseline.

## 11. Vector databases and index choice

Choose with measurements, not marketing. Questions to answer for your workload: filtered-search performance **with your ACL filters** (pre-filtering must not collapse recall), update/delete cost, quantization support (Chapter 07), hybrid search support, multi-tenancy model, operational maturity, and cost at your target scale. The repo includes an in-memory store and a Qdrant adapter; `pgvector` is a schema only. **Evaluate:** replay your query log against two candidates and compare recall at fixed latency, with the access-control drill running against both.

## 12. A reading list to keep current

- Surveys of retrieval-augmented generation and agentic RAG.
- The benchmark papers behind your embedding choice (BEIR, MTEB) — and why you still need your own test set.
- Security guidance for LLM applications (OWASP LLM Top 10) and your model provider's prompt-injection guidance.
- Release notes of your vector database and embedding provider; defaults change.

## 13. A final checklist before adopting anything new

1. What question does it answer that my current system cannot?
2. What is the cheapest experiment that could prove it helps *my* data? (A new `StrategyRunner` plus the ablation, Chapter 10.)
3. What does it cost in storage, latency, money and operational complexity?
4. What new attack surface or access-control obligation does it add — and which drill proves it is closed?
5. Under what measured conditions would I remove it again?

---

**You have reached the end of the course map.** Return to the [README](../README.md) for the curriculum table, or to [`docs/12-capstone-and-decision-guide.md`](12-capstone-and-decision-guide.md) to rerun the design review on your own data.
