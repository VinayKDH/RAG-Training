# Glossary

Terms in alphabetical order, each with the chapter that teaches it.

| Term | Meaning | Chapter |
| :--- | :--- | :--- |
| **ACL (access control list)** | Tenant, classification and allowed roles attached to every document and chunk; enforced *before* retrieval | 05 |
| **Ablation** | Running every retrieval strategy over the same questions to learn what each component contributes | 10 |
| **ADR (architecture decision record)** | Short document recording a decision, its evidence, rejected options and revisit conditions | 12 |
| **Agentic RAG** | A loop that routes, decomposes, calls tools and checks its own work under a budget and the user's permissions | 09 |
| **Binary quantization** | Keeping one bit (the sign) per vector dimension; compared with Hamming similarity; 32× smaller | 07 |
| **Blast radius** | What an attacker can reach if a defence fails; bounded by least privilege | 11 |
| **BM25** | Classic keyword ranking function over an inverted index | 03 |
| **CAG (cache-augmented generation)** | Pre-loading a small static corpus into the model's cache instead of retrieving | 13 |
| **Citation verification** | Checking each answer sentence against the chunk it cites (supported / miscited / uncited / unsupported) | 08 |
| **Collapsed tree** | Searching all RAPTOR levels as one pool | 08 |
| **Context engineering** | Choosing what evidence reaches the model: selection, compression, ordering, budget | 08 |
| **Context recall (evidence level)** | Share of expected answer facts present anywhere in the retrieved chunks | 10 |
| **Context shield** | Quarantine of instruction-bearing chunks, hardened prompt and output URL filter | 11 |
| **CRAG (corrective RAG)** | Grading retrieval and falling back (rewrite, graph, abstain) when it is poor | 04 |
| **Decomposition** | Splitting a multi-part question into self-contained sub-questions | 09 |
| **Embedding** | A vector representing meaning (or, in our offline embedder, hashed n-grams) | 01 |
| **Evidence MRR** | 1 / rank of the first retrieved chunk containing *every* expected fact | 10 |
| **Exfiltration** | Leaking data through output, e.g. a markdown image whose URL carries secrets | 11 |
| **Freshness policy** | Hides superseded documents (per reader) and applies recency decay | 10 |
| **Golden set** | Hand-written questions with expected documents and facts | 05 |
| **Hard negative** | A chunk that currently looks relevant to a query but is not | 10 |
| **Hybrid retrieval** | Dense + sparse retrieval fused (RRF), reranked and diversified (MMR) | 03 |
| **Indirect prompt injection** | Instructions planted in retrieved content rather than typed by the user | 11 |
| **int8 quantization** | Storing each dimension in one byte; ≈ lossless, 4× smaller | 07 |
| **Late interaction (ColBERT / MaxSim)** | One vector per token; each query token takes its best document token | 07 |
| **Leakage (test set)** | A synthetic question that copies its answer, making evaluation trivially easy | 10 |
| **Lost in the middle** | LLMs use evidence at the start or end of the context better than in the middle | 08 |
| **Matryoshka (MRL)** | Embeddings trained so the first dimensions carry the most information, enabling truncation | 07 |
| **MMR** | Maximal Marginal Relevance: diversifies results | 03 |
| **MRR / NDCG / recall@k** | Document-level ranking metrics | 05 |
| **Oversampling** | Fetching `k × factor` candidates from a lossy index to rescore with exact vectors | 07 |
| **PPR (Personalized PageRank)** | Graph ranking from seed entities, used in GraphRAG | 04 |
| **Query adapter** | Small learned matrix transforming query vectors toward relevant chunks, leaving the index untouched | 10 |
| **RAG triad** | Context relevance, faithfulness and answer relevance | 05 |
| **RAPTOR** | Recursive cluster-and-summarise tree for multi-level retrieval | 08 |
| **RBAC / ABAC** | Role-based / attribute-based access control | 05 |
| **Reflection tokens (Self-RAG)** | Retrieve / IsRel / IsSup / IsUse judgements on retrieval and answer | 09 |
| **Regression gate** | CI check failing when metrics drop below a stored baseline minus tolerance | 10 |
| **Rerank** | Re-scoring a short candidate list with a more expensive model | 03 |
| **RRF (reciprocal rank fusion)** | Merging ranked lists by summing `1/(k+rank)` | 03 |
| **Router** | Chooses the cheapest adequate strategy for a question | 09 |
| **Supersession** | A newer document replacing an older one; must be computed from what the reader can see | 10 |
| **Synthetic test set** | Questions generated from your own chunks, with known source and answer | 10 |
| **Session (conversation)** | Identity-bound memory of previous turns; a bearer secret | 09 |
| **Tool budget** | Hard cap on the number of tool calls an agent may make | 09 |
