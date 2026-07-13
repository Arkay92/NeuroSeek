from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass(slots=True)
class ConfidenceCalibrator:
    """Dependency-free Platt scaling for held-out confidence labels."""

    slope: float = 1.0
    intercept: float = 0.0

    def fit(self, scores: list[float], labels: list[int], *, learning_rate: float = 0.1,
            iterations: int = 500) -> "ConfidenceCalibrator":
        x = np.asarray(scores, dtype=np.float64)
        y = np.asarray(labels, dtype=np.float64)
        if x.size != y.size or not x.size:
            raise ValueError("scores and labels must be non-empty and equally sized")
        for _ in range(iterations):
            prediction = 1.0 / (1.0 + np.exp(-np.clip(self.slope * x + self.intercept, -30, 30)))
            error = prediction - y
            self.slope -= learning_rate * float(np.mean(error * x))
            self.intercept -= learning_rate * float(np.mean(error))
        return self

    def predict(self, score: float) -> float:
        value = np.clip(self.slope * score + self.intercept, -30, 30)
        return float(1.0 / (1.0 + np.exp(-value)))


def fit_fusion_weights(features: np.ndarray, labels: np.ndarray, *, learning_rate: float = 0.1,
                       iterations: int = 1_000) -> np.ndarray:
    """Fit non-negative normalized fusion weights using logistic regression."""
    matrix = np.asarray(features, dtype=np.float64)
    targets = np.asarray(labels, dtype=np.float64)
    if matrix.ndim != 2 or targets.shape != (matrix.shape[0],):
        raise ValueError("features must be 2D and labels must contain one value per row")
    weights = np.full(matrix.shape[1], 1.0 / matrix.shape[1])
    for _ in range(iterations):
        prediction = 1.0 / (1.0 + np.exp(-np.clip(matrix @ weights, -30, 30)))
        weights -= learning_rate * (matrix.T @ (prediction - targets)) / matrix.shape[0]
        weights = np.maximum(weights, 0.0)
        weights /= max(weights.sum(), 1e-12)
    return weights.astype(np.float32)
