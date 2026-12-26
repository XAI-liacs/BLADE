# Ported from ATLAS, framework/archive_clustering.py
# Copyright (c) 2026 Danial Yazdani, MIT License (see LICENSE in this folder)
"""K-medoids clustering with the number of clusters chosen by silhouette."""

from __future__ import annotations

import numpy as np

from .core_models import CandidateAlgorithm
from .similarity_metrics import pairwise_similarity_matrix, similarity_to_pool

KMEDOIDS_SEED = 42


def _fit_kmedoids(
    distances: np.ndarray, k: int, n_init: int, max_iter: int
) -> np.ndarray:
    """Labels of the best of ``n_init`` FasterPAM runs with BUILD medoids."""
    import kmedoids

    best = None
    for run in range(n_init):
        result = kmedoids.fasterpam(
            diss=distances,
            medoids=k,
            max_iter=max_iter,
            init="build",
            random_state=KMEDOIDS_SEED + run,
            n_cpu=1,
        )
        if best is None or result.loss < best.loss:
            best = result
    return np.array(best.labels, dtype=int)


def kmedoids_auto_clustering(
    algorithms: list[CandidateAlgorithm],
    embeddings: np.ndarray,
    min_k: int,
    max_k: int,
    min_cluster_size: int,
    n_init: int,
    max_iter: int,
) -> tuple[list[CandidateAlgorithm], list[list[CandidateAlgorithm]]]:
    """Cluster the archive.

    Every ``k`` from ``min_k`` to ``min(max_k, sqrt(n))`` (but at least
    ``min_k + 1``) is tried; the highest silhouette score wins, the smallest
    ``k`` on ties. Clusters smaller than ``min_cluster_size`` are merged into
    the most similar larger cluster.

    Returns:
        tuple: The best algorithm of each cluster, and the members of each
        cluster, best first. Both are empty for an archive that is too small
        to cluster (3 algorithms or fewer with the default ``min_k``), where
        ATLAS raises an error.
    """
    from sklearn.metrics import silhouette_score

    n = len(algorithms)
    if n < min_k:
        min_k = max(2, n)
    max_k = max(min_k, min(max_k, max(min_k + 1, int(np.sqrt(n)))))
    distances = np.clip(1 - pairwise_similarity_matrix(embeddings), 0, None)

    best_labels, best_silhouette = None, -1.0
    for k in range(min_k, max_k + 1):
        if k > n - 1:  # the silhouette needs 2 <= k <= n - 1
            break
        try:
            labels = _fit_kmedoids(distances, k, n_init, max_iter)
            score = silhouette_score(distances, labels, metric="precomputed")
        except ValueError:  # e.g. identical embeddings: fewer labels than k
            continue
        if score > best_silhouette:
            best_silhouette, best_labels = score, labels
    if best_labels is None:
        return [], []

    clusters: dict[int, list[int]] = {}
    for i, label in enumerate(best_labels):
        clusters.setdefault(int(label), []).append(i)
    large = [c for c in clusters.values() if len(c) >= min_cluster_size]
    small = [i for c in clusters.values() if len(c) < min_cluster_size for i in c]
    if large:
        for i in small:
            similarities = [
                float(np.mean(similarity_to_pool(embeddings[i], embeddings[c])))
                for c in large
            ]
            large[int(np.argmax(similarities))].append(i)

    members = [
        sorted((algorithms[i] for i in cluster), key=lambda a: a.objective_value)
        for cluster in large
    ]
    return [cluster[0] for cluster in members], members
