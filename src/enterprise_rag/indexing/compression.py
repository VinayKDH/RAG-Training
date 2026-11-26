"""Vector compression for cheaper retrieval: Matryoshka truncation, int8 and binary quantization.

Every function works on L2-normalised float32 matrices (the library-wide embedding contract)
and is pure NumPy, so the memory/recall trade-offs can be measured offline.
"""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from enterprise_rag.constants import (
    BITS_PER_BYTE,
    BYTES_PER_FLOAT32,
    COMPRESSION_BINARY_OVERSAMPLE,
    COMPRESSION_INT8_MAX,
    COMPRESSION_SCHEME_BINARY,
    COMPRESSION_SCHEME_BINARY_RESCORE,
    COMPRESSION_SCHEME_FLOAT32,
    COMPRESSION_SCHEME_INT8,
    COMPRESSION_SCHEME_MATRYOSHKA,
    COMPRESSION_SCHEME_TRUNCATE,
)

FloatMatrix = NDArray[np.float32]
Int8Matrix = NDArray[np.int8]
PackedBits = NDArray[np.uint8]


def truncate_and_renormalize(vectors: FloatMatrix, dimensions: int) -> FloatMatrix:
    """Keep the first `dimensions` coordinates, then re-normalise to unit length.

    This is the *query-time* half of Matryoshka Representation Learning: models trained
    with that objective front-load information, so a prefix is still a good embedding.
    """
    if dimensions <= 0 or dimensions > vectors.shape[-1]:
        raise ValueError(f"dimensions must be in 1..{vectors.shape[-1]}, got {dimensions}")
    prefix = vectors[..., :dimensions]
    norms = np.linalg.norm(prefix, axis=-1, keepdims=True)
    return (prefix / np.where(norms == 0.0, 1.0, norms)).astype(np.float32)


@dataclass(frozen=True)
class PrefixRotation:
    """Re-orders embedding coordinates so the leading ones carry the most variance (PCA).

    Matryoshka-trained models learn this property during training; applying a PCA rotation
    to an ordinary embedding model *emulates* it, which makes prefix truncation viable. It is
    an approximation for teaching and for models that were not trained with MRL.
    """

    mean: NDArray[np.float32]
    basis: NDArray[np.float32]

    @classmethod
    def fit(cls, vectors: FloatMatrix) -> "PrefixRotation":
        mean = vectors.mean(axis=0)
        _, _, components = np.linalg.svd(vectors - mean, full_matrices=False)
        dimension = vectors.shape[1]
        basis = np.zeros((dimension, dimension), dtype=np.float32)
        basis[:, : components.shape[0]] = components.T
        return cls(mean.astype(np.float32), basis)

    def apply(self, vectors: FloatMatrix) -> FloatMatrix:
        return ((vectors - self.mean) @ self.basis).astype(np.float32)


def quantize_int8(vectors: FloatMatrix) -> tuple[Int8Matrix, float]:
    """Symmetric scalar quantization to int8. Returns the codes and the dequantisation scale."""
    max_abs = float(np.max(np.abs(vectors))) if vectors.size else 1.0
    scale = (max_abs or 1.0) / COMPRESSION_INT8_MAX
    codes = np.clip(
        np.round(vectors / scale), -COMPRESSION_INT8_MAX, COMPRESSION_INT8_MAX
    ).astype(np.int8)
    return codes, scale


def dequantize_int8(codes: Int8Matrix, scale: float) -> FloatMatrix:
    return (codes.astype(np.float32) * scale).astype(np.float32)


def quantize_binary(vectors: FloatMatrix) -> PackedBits:
    """One bit per dimension (sign), packed 8 per byte: 32x smaller than float32."""
    return np.packbits(vectors > 0.0, axis=-1)


def hamming_similarity(query_bits: PackedBits, doc_bits: PackedBits) -> NDArray[np.float32]:
    """Similarity in [0, 1] = fraction of agreeing bits between one query and N documents."""
    total_bits = doc_bits.shape[-1] * BITS_PER_BYTE
    differing = np.unpackbits(np.bitwise_xor(doc_bits, query_bits), axis=-1).sum(axis=-1)
    return (1.0 - differing / total_bits).astype(np.float32)


def top_k_indices(scores: NDArray[np.float32], k: int) -> list[int]:
    return [int(i) for i in np.argsort(-scores, kind="stable")[:k]]


def binary_search_with_rescore(
    query: FloatMatrix,
    doc_vectors: FloatMatrix,
    doc_bits: PackedBits,
    k: int,
    oversample: int = COMPRESSION_BINARY_OVERSAMPLE,
) -> list[int]:
    """Production pattern: cheap binary scan for `k * oversample` candidates, exact rescore.

    The full-precision vectors are only touched for the shortlist (in production they live
    on disk or in a slower tier), so memory in the hot path stays at 1 bit per dimension.
    """
    candidates = top_k_indices(hamming_similarity(quantize_binary(query), doc_bits), k * oversample)
    exact = doc_vectors[candidates] @ query
    order = np.argsort(-exact, kind="stable")[:k]
    return [candidates[int(i)] for i in order]


@dataclass(frozen=True)
class CompressionResult:
    """Memory and fidelity of one compression scheme against exact float32 search."""

    scheme: str
    dimensions: int
    bytes_per_vector: float
    compression_ratio: float
    recall_at_k: float


def _overlap(reference: list[int], candidate: list[int]) -> float:
    return len(set(reference) & set(candidate)) / max(1, len(reference))


def evaluate_compression(
    doc_vectors: FloatMatrix,
    query_vectors: FloatMatrix,
    k: int,
    matryoshka_dimensions: tuple[int, ...],
    prefix_rotation: PrefixRotation | None = None,
) -> list[CompressionResult]:
    """Measure recall@k of each scheme against the exact float32 top-k (higher is better).

    Plain prefix truncation is always reported. When a `prefix_rotation` is supplied the
    Matryoshka-emulated variant is reported next to it.
    """
    full_dim = doc_vectors.shape[1]
    full_bytes = full_dim * BYTES_PER_FLOAT32
    exact_top = [top_k_indices(doc_vectors @ q, k) for q in query_vectors]

    def result(scheme: str, dims: int, size: float, retrieved: list[list[int]]) -> CompressionResult:
        recall = float(np.mean([_overlap(e, r) for e, r in zip(exact_top, retrieved, strict=True)]))
        return CompressionResult(scheme, dims, size, round(full_bytes / size, 2), round(recall, 4))

    results = [result(COMPRESSION_SCHEME_FLOAT32, full_dim, full_bytes, exact_top)]

    variants = [(COMPRESSION_SCHEME_TRUNCATE, doc_vectors, query_vectors)]
    if prefix_rotation is not None:
        variants.append(
            (
                COMPRESSION_SCHEME_MATRYOSHKA,
                prefix_rotation.apply(doc_vectors),
                prefix_rotation.apply(query_vectors),
            )
        )
    for scheme, docs_source, queries_source in variants:
        for dims in matryoshka_dimensions:
            if dims >= full_dim:
                continue
            docs_small = truncate_and_renormalize(docs_source, dims)
            retrieved = [
                top_k_indices(docs_small @ truncate_and_renormalize(q, dims), k)
                for q in queries_source
            ]
            results.append(result(f"{scheme}_{dims}", dims, dims * BYTES_PER_FLOAT32, retrieved))

    codes, scale = quantize_int8(doc_vectors)
    restored = dequantize_int8(codes, scale)
    results.append(
        result(
            COMPRESSION_SCHEME_INT8,
            full_dim,
            float(full_dim),
            [top_k_indices(restored @ q, k) for q in query_vectors],
        )
    )

    bits = quantize_binary(doc_vectors)
    binary_bytes = full_dim / BITS_PER_BYTE
    results.append(
        result(
            COMPRESSION_SCHEME_BINARY,
            full_dim,
            binary_bytes,
            [top_k_indices(hamming_similarity(quantize_binary(q), bits), k) for q in query_vectors],
        )
    )
    results.append(
        result(
            COMPRESSION_SCHEME_BINARY_RESCORE,
            full_dim,
            binary_bytes,
            [binary_search_with_rescore(q, doc_vectors, bits, k) for q in query_vectors],
        )
    )
    return results
