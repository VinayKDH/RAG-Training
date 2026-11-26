# Chapter 01 — Mathematical Foundations of Embeddings & Naive RAG

> **Hands-On Companion:** `labs/lab_01_naive_rag_from_scratch.ipynb`

## 1. Dense Representation Spaces & Similarity Geometry
An embedding model $f_\theta: \mathcal{V}^* \rightarrow \mathbb{R}^d$ maps variable-length token sequences into a $d$-dimensional continuous vector space where semantic proximity corresponds to geometric alignment.

### Distance & Similarity Metrics
Given query vector $\mathbf{q} \in \mathbb{R}^d$ and document vector $\mathbf{x} \in \mathbb{R}^d$:

1. **Cosine Similarity:**
   $$\text{sim}_{\cos}(\mathbf{q}, \mathbf{x}) = \frac{\mathbf{q} \cdot \mathbf{x}}{\|\mathbf{q}\|_2 \|\mathbf{x}\|_2}$$
2. **Inner (Dot) Product:**
   $$\text{sim}_{\text{dot}}(\mathbf{q}, \mathbf{x}) = \sum_{i=1}^d q_i x_i$$
3. **Squared Euclidean ($L_2$) Distance:**
   $$\|\mathbf{q} - \mathbf{x}\|_2^2 = \|\mathbf{q}\|_2^2 + \|\mathbf{x}\|_2^2 - 2(\mathbf{q} \cdot \mathbf{x})$$

**Architect's Insight:** When vectors are **$L_2$-normalized** ($\|\mathbf{q}\|_2 = \|\mathbf{x}\|_2 = 1$) at ingestion and query time—as enforced in `src/enterprise_rag/providers/embeddings.py`—all three metrics become monotonically equivalent:
$$\|\mathbf{q} - \mathbf{x}\|_2^2 = 2 - 2\cos(\mathbf{q}, \mathbf{x})$$
Pre-normalizing vectors allows production vector engines to execute raw SIMD dot products (`matrix @ query_vector`), reducing CPU/AVX-512 instruction cycles by ~35%.

---

## 2. Bi-Encoder Capacity Bottlenecks & Anisotropy
Transformer bi-encoders pool $L$ token hidden states into a single vector $\mathbf{x} \in \mathbb{R}^d$. Two fundamental phenomena limit single-vector retrieval:

1. **Information Bottleneck:** A 512-token chunk containing 4 distinct topics averages their representations toward a centroid vector that partially matches everything and strongly matches nothing.
2. **Anisotropy ("Narrow Cone Effect"):** Pretrained transformer embeddings occupy an elongated cone in $\mathbb{R}^d$, causing even unrelated passages to exhibit baseline cosine scores of $0.55\text{–}0.75$ (for models like `text-embedding-ada-002` or uncalibrated BERTs). Never hardcode a cosine threshold (e.g., `score > 0.75`) without profiling the empirical score distribution of your exact embedding model!

---

## 3. Anatomy of the Naive RAG Pipeline
Naive RAG consists of three linear steps:
1. **Index:** Split text into fixed $N$-token windows $\rightarrow$ embed $\rightarrow$ store $(\mathbf{x}_i, c_i)$.
2. **Retrieve:** Embed user query $\mathbf{q} = f_\theta(q) \rightarrow \text{arg top-}k_i (\mathbf{x}_i \cdot \mathbf{q})$.
3. **Generate:** Format top-$k$ chunks into a prompt $\rightarrow$ sample answer from $p_{\text{LLM}}(a \mid q, C_k)$.

### Why "Lost in the Middle" Breaks Large-$K$ Naive Stuffing
Increasing $k$ from 5 to 50 to compensate for weak retrieval triggers **attention dilution** ("Lost in the Middle", Liu et al.):
- Accuracy peaks when relevant facts appear at the **very beginning** or **very end** of the retrieved context window, dropping 15–30% when buried at ranks 15–35.
- Input token cost and Time-To-First-Token (TTFT) scale linearly—or quadratically for long-context prefill—with $k$.

**Enterprise Rule of Thumb:** Retrieve broadly ($K_{\text{candidates}} = 20\text{–}50$) across cheap lexical + dense indexes, then **rerank and diversify down to $K_{\text{final}} = 4\text{–}8$** high-signal chunks for the LLM prompt.
