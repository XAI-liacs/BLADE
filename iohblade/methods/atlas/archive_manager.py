# Ported from ATLAS, framework/archive_manager.py
# Copyright (c) 2026 Danial Yazdani, MIT License (see LICENSE in this folder)
"""The archive: near-duplicate removal and similarity-based pruning."""

from __future__ import annotations

import numpy as np

from .core_models import CandidateAlgorithm, code_sha256
from .similarity_metrics import pairwise_similarity_matrix


class Archive:
    """Valid algorithms, without near-duplicates."""

    def __init__(self, max_size: int):
        self.algorithms: list[CandidateAlgorithm] = []
        self.max_size = max_size

    def __len__(self):
        return len(self.algorithms)

    def __iter__(self):
        return iter(self.algorithms)

    def add(self, candidate: CandidateAlgorithm) -> bool:
        """Append a valid algorithm; failed ones are skipped."""
        if not candidate.is_valid:
            return False
        self.algorithms.append(candidate)
        return True

    def embeddings(self) -> np.ndarray:
        return np.array([a.embedding for a in self.algorithms])

    def remove_duplicates(
        self,
        similarity_threshold_strict: float,
        similarity_threshold_moderate: float,
        obj_val_threshold: float,
    ) -> int:
        """Remove near-duplicates; the better algorithm of a pair stays.

        A pair is a duplicate if its similarity is at least the strict
        threshold, or at least the moderate threshold with objective values
        that differ by at most ``obj_val_threshold``.

        Returns:
            int: Number of removed algorithms.
        """
        n = len(self.algorithms)
        if n <= 1:
            return 0
        similarity = pairwise_similarity_matrix(self.embeddings())
        removed: set[int] = set()
        for i in range(n):
            if i in removed:
                continue
            for j in range(i + 1, n):
                if j in removed:
                    continue
                sim = similarity[i, j]
                if sim < similarity_threshold_moderate:
                    continue
                a, b = self.algorithms[i], self.algorithms[j]
                difference = abs(a.objective_value - b.objective_value)
                if sim < similarity_threshold_strict and difference > obj_val_threshold:
                    continue
                if a.objective_value < b.objective_value:
                    inferior = j
                elif a.objective_value > b.objective_value:
                    inferior = i
                else:  # a tie does not depend on a random choice
                    inferior = j if _tie_key(a) <= _tie_key(b) else i
                # As in ATLAS, the row of a removed ``i`` is still finished.
                removed.add(inferior)
        self._remove(removed)
        return len(removed)

    def prune_by_similarity(self, elite_group_indices: list[int]) -> int:
        """Shrink the archive to ``max_size``.

        Goes through the pairs from most to least similar and removes the
        worse algorithm of each, except members of the elite group. If that
        is not enough, the worst other algorithms are removed.

        Returns:
            int: Number of removed algorithms.
        """
        n = len(self.algorithms)
        target = n - self.max_size
        if target <= 0:
            return 0
        similarity = pairwise_similarity_matrix(self.embeddings())
        pairs = [
            (i, j, float(similarity[i, j])) for i in range(n) for j in range(i + 1, n)
        ]
        pairs.sort(key=lambda pair: pair[2], reverse=True)

        removed: set[int] = set()
        elite = set(elite_group_indices)
        for i, j, _ in pairs:
            if len(removed) >= target:
                break
            if i in removed or j in removed:
                continue
            worse_i = (
                self.algorithms[i].objective_value > self.algorithms[j].objective_value
            )
            inferior = i if worse_i else j
            if inferior not in elite:
                removed.add(inferior)

        if len(removed) < target:
            others = [i for i in range(n) if i not in removed and i not in elite]
            others.sort(key=lambda i: self.algorithms[i].objective_value, reverse=True)
            removed.update(others[: target - len(removed)])
        self._remove(removed)
        return len(removed)

    def _remove(self, indices: set[int]) -> None:
        self.algorithms = [a for i, a in enumerate(self.algorithms) if i not in indices]

    def get_best(self) -> CandidateAlgorithm | None:
        if not self.algorithms:
            return None
        return min(self.algorithms, key=lambda a: (a.objective_value, *_tie_key(a)))


def _tie_key(candidate: CandidateAlgorithm) -> tuple[str, str]:
    return code_sha256(candidate.python_code), candidate.get_id()
