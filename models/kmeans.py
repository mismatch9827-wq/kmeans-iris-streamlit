"""K-Means clustering implementation from scratch."""

from __future__ import annotations

import numpy as np


class KMeansScratch:
    """Simple K-Means implementation using NumPy."""

    def __init__(self, n_clusters: int = 3, max_iter: int = 100, tol: float = 1e-4, random_state: int | None = 42):
        self.n_clusters = n_clusters
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state
        self.centroids_: np.ndarray | None = None
        self.labels_: np.ndarray | None = None
        self.inertia_: float | None = None

    def _initialize_centroids(self, X: np.ndarray) -> np.ndarray:
        rng = np.random.default_rng(self.random_state)
        indices = rng.choice(X.shape[0], size=self.n_clusters, replace=False)
        return X[indices].copy()

    @staticmethod
    def _compute_distances(X: np.ndarray, centroids: np.ndarray) -> np.ndarray:
        return np.linalg.norm(X[:, np.newaxis, :] - centroids[np.newaxis, :, :], axis=2)

    def fit(self, X: np.ndarray) -> "KMeansScratch":
        centroids = self._initialize_centroids(X)

        for _ in range(self.max_iter):
            distances = self._compute_distances(X, centroids)
            labels = np.argmin(distances, axis=1)

            new_centroids = np.zeros_like(centroids)
            for i in range(self.n_clusters):
                cluster_points = X[labels == i]
                if cluster_points.size == 0:
                    new_centroids[i] = centroids[i]
                else:
                    new_centroids[i] = cluster_points.mean(axis=0)

            shift = np.linalg.norm(new_centroids - centroids)
            centroids = new_centroids

            if shift < self.tol:
                break

        self.centroids_ = centroids
        self.labels_ = np.argmin(self._compute_distances(X, centroids), axis=1)
        self.inertia_ = float(np.sum((X - centroids[self.labels_]) ** 2))
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.centroids_ is None:
            raise ValueError("Model is not fitted yet.")
        distances = self._compute_distances(X, self.centroids_)
        return np.argmin(distances, axis=1)

    def fit_predict(self, X: np.ndarray) -> np.ndarray:
        self.fit(X)
        if self.labels_ is None:
            raise ValueError("Failed to compute labels.")
        return self.labels_
