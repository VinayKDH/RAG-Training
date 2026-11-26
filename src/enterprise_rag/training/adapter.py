"""Linear query adapter: fine-tune retrieval WITHOUT touching the embedding model.

Instead of re-training a (possibly closed, API-only) embedding model, learn a small matrix W
that maps a query embedding to where its relevant chunks live:  q' = q @ W. Documents keep
their original vectors, so the existing index needs no re-embedding, and W can be rolled back
by deleting a file. Training uses a contrastive (InfoNCE) loss with *hard negatives*: wrong
chunks that currently score highest, which carry the most learning signal.

The adapter starts as the identity and is pulled back toward it by a regulariser, so with
little data it degrades gracefully instead of wrecking retrieval.
"""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from enterprise_rag.constants import (
    ADAPTER_DEFAULT_EPOCHS,
    ADAPTER_DEFAULT_HARD_NEGATIVES,
    ADAPTER_DEFAULT_LEARNING_RATE,
    ADAPTER_DEFAULT_REGULARIZATION,
    ADAPTER_DEFAULT_TEMPERATURE,
)

Matrix = NDArray[np.float32]


def mine_hard_negatives(
    queries: Matrix, corpus: Matrix, positives: list[int], count: int
) -> list[list[int]]:
    """For each query, the `count` highest-scoring corpus rows that are NOT its positive."""
    scores = queries @ corpus.T
    negatives: list[list[int]] = []
    for row, positive in zip(scores, positives, strict=True):
        ranked = [int(i) for i in np.argsort(-row, kind="stable") if int(i) != positive]
        negatives.append(ranked[:count])
    return negatives


@dataclass(frozen=True)
class AdapterTrainingReport:
    epochs: int
    initial_loss: float
    final_loss: float
    deviation_from_identity: float


class LinearQueryAdapter:
    def __init__(self, dimension: int) -> None:
        self.weights: Matrix = np.eye(dimension, dtype=np.float32)

    def transform(self, queries: Matrix, blend: float = 1.0) -> Matrix:
        """Adapt and re-normalise.

        `blend` interpolates between the original query (0.0) and the fully adapted one
        (1.0). Values below 1 trade some gain for safety on topics the adapter never saw.
        """
        adapted = blend * (queries @ self.weights) + (1.0 - blend) * queries
        norms = np.linalg.norm(adapted, axis=-1, keepdims=True)
        return (adapted / np.where(norms == 0.0, 1.0, norms)).astype(np.float32)

    def _loss_and_gradient(
        self,
        queries: Matrix,
        corpus: Matrix,
        positives: list[int],
        negatives: list[list[int]],
        temperature: float,
        regularization: float,
    ) -> tuple[float, Matrix]:
        gradient = np.zeros_like(self.weights)
        total_loss = 0.0
        for query, positive, hard in zip(queries, positives, negatives, strict=True):
            candidates = [positive, *hard]
            logits = (query @ self.weights) @ corpus[candidates].T / temperature
            logits = logits - logits.max()
            probabilities = np.exp(logits) / np.exp(logits).sum()
            total_loss -= float(np.log(probabilities[0] + 1e-12))
            error = probabilities.copy()
            error[0] -= 1.0
            gradient += np.outer(query, error @ corpus[candidates]) / temperature
        count = len(positives)
        identity_gap = self.weights - np.eye(self.weights.shape[0], dtype=np.float32)
        loss = total_loss / count + regularization * float((identity_gap**2).sum())
        gradient = gradient / count + 2.0 * regularization * identity_gap
        return loss, gradient.astype(np.float32)

    def fit(
        self,
        queries: Matrix,
        corpus: Matrix,
        positives: list[int],
        epochs: int = ADAPTER_DEFAULT_EPOCHS,
        learning_rate: float = ADAPTER_DEFAULT_LEARNING_RATE,
        temperature: float = ADAPTER_DEFAULT_TEMPERATURE,
        regularization: float = ADAPTER_DEFAULT_REGULARIZATION,
        hard_negatives: int = ADAPTER_DEFAULT_HARD_NEGATIVES,
    ) -> AdapterTrainingReport:
        negatives = mine_hard_negatives(queries, corpus, positives, hard_negatives)
        initial_loss = final_loss = 0.0
        for epoch in range(epochs):
            loss, gradient = self._loss_and_gradient(
                queries, corpus, positives, negatives, temperature, regularization
            )
            if epoch == 0:
                initial_loss = loss
            final_loss = loss
            self.weights = (self.weights - learning_rate * gradient).astype(np.float32)
        deviation = float(
            np.linalg.norm(self.weights - np.eye(self.weights.shape[0], dtype=np.float32))
        )
        return AdapterTrainingReport(epochs, round(initial_loss, 4), round(final_loss, 4), round(deviation, 4))
