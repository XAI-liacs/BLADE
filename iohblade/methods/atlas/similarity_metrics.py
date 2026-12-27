# Ported from ATLAS, framework/similarity_metrics.py (torch -> numpy)
# Copyright (c) 2026 Danial Yazdani, MIT License (see LICENSE in this folder)
"""Cosine similarity between embeddings, in single precision as in ATLAS."""

from __future__ import annotations

import numpy as np


def _normalise(vectors: np.ndarray) -> np.ndarray:
    vectors = np.atleast_2d(np.asarray(vectors, dtype=np.float32))
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.maximum(norms, 1e-12)


def similarity_to_pool(seed: np.ndarray, pool: np.ndarray) -> np.ndarray:
    """Similarity of one embedding to each row of ``pool``."""
    return (_normalise(seed) @ _normalise(pool).T)[0]


def pairwise_similarity_matrix(embeddings: np.ndarray) -> np.ndarray:
    normalised = _normalise(embeddings)
    return normalised @ normalised.T
