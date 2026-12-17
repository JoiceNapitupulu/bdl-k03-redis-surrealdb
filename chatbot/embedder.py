"""Lightweight 128-dimensional L2-normalized semantic embedder (scikit-learn TF-IDF + SVD)."""

from __future__ import annotations

import pickle
from pathlib import Path
import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

VECTOR_DIM = 128


def _l2_normalize(mat: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return (mat / norms).astype(np.float32)


class SemanticEmbedder:
    """Fast CPU-only 128-dim text embedder aligned with the benchmark HNSW dimension."""

    def __init__(self, dim: int = VECTOR_DIM):
        self.dim = dim
        self.vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            sublinear_tf=True,
            max_features=12_000,
            stop_words="english",
        )
        self.svd: TruncatedSVD | None = None

    def fit_transform(self, texts: list[str]) -> np.ndarray:
        tfidf = self.vectorizer.fit_transform(texts)
        n_comp = min(self.dim, max(2, tfidf.shape[1] - 1), max(2, tfidf.shape[0] - 1))
        self.svd = TruncatedSVD(n_components=n_comp, random_state=42)
        reduced = self.svd.fit_transform(tfidf).astype(np.float32)
        if reduced.shape[1] < self.dim:
            pad = np.zeros((reduced.shape[0], self.dim - reduced.shape[1]), dtype=np.float32)
            reduced = np.hstack([reduced, pad])
        return _l2_normalize(reduced)

    def encode(self, text: str) -> np.ndarray:
        if self.svd is None:
            raise RuntimeError("Embedder has not been fitted yet.")
        tfidf = self.vectorizer.transform([text])
        reduced = self.svd.transform(tfidf).astype(np.float32)
        if reduced.shape[1] < self.dim:
            pad = np.zeros((1, self.dim - reduced.shape[1]), dtype=np.float32)
            reduced = np.hstack([reduced, pad])
        return _l2_normalize(reduced)[0]

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @classmethod
    def load(cls, path: Path) -> "SemanticEmbedder":
        with open(path, "rb") as f:
            obj = pickle.load(f)
        if not isinstance(obj, cls):
            raise TypeError(f"Unexpected embedder type in {path}: {type(obj)}")
        return obj
