# Ported from ATLAS, framework/core_models.py
# Copyright (c) 2026 Danial Yazdani, MIT License (see LICENSE in this folder)
"""The algorithm stored in ATLAS's archive."""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field

import numpy as np

from ...solution import Solution


@dataclass(eq=False)
class CandidateAlgorithm:
    """One algorithm with its evaluation result and embedding.

    ``objective_value`` is always minimised (lower is better) and ``inf`` for
    a failed evaluation. ``solution`` is the BLADE solution it wraps.
    """

    algorithm_name: str
    description: str
    python_code: str
    solution: Solution
    objective_value: float = math.inf
    error_message: str | None = None
    error_traceback: str | None = None
    is_timeout: bool = False
    is_memory_limit: bool = False
    is_harness_error: bool = False
    operation: str | None = None
    iteration: int = 0
    reference_ids: list[str] = field(default_factory=list)
    embedding: np.ndarray | None = None

    def get_id(self) -> str:
        return self.solution.id

    @property
    def is_valid(self) -> bool:
        return math.isfinite(self.objective_value)


def code_sha256(code: str) -> str:
    return hashlib.sha256(code.encode("utf-8")).hexdigest()
