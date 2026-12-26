"""A scripted LLM, evaluator and embedding for the ATLAS parity test.

Everything is a function of ``n``, the number of the LLM call, so the
original ATLAS and BLADE's port see the same responses, results and
embeddings as long as they make the same decisions. Imports numpy only: the
module is used by ``generate_trace.py`` in the original's environment too.
"""

import re

import numpy as np

# (seed, evaluation budget) of the recorded runs.
RUNS = ((42, 170), (7, 170), (3, 170))
MAX_ARCHIVE_SIZE = 30

ERRORS = (
    "Timeout: exceeded the time limit",
    "IndexError: list index out of range",
    "MemoryError",
    "Invalid solution: job 3 appears multiple times",
)


def is_invalid_reply(n: int) -> bool:
    """Replies without a usable algorithm (never evaluated)."""
    return n % 13 == 5


def algorithm(n: int) -> dict:
    """The fields of the LLM's ``n``-th reply."""
    if is_invalid_reply(n):
        return {
            "python_code": "",
            "algorithm_name": f"Algo{n}",
            "description": f"d{n}",
        }
    code = (
        f"class Algo{n}:\n"
        "    def solve_fssp(self, n_jobs, n_machines, processing_times):\n"
        "        return list(range(n_jobs))"
    )
    return {
        "python_code": code,
        "algorithm_name": f"Algo{n}",
        "description": f"d{n}",
    }


def number(text: str) -> int:
    return int(re.search(r"Algo(\d+)", text).group(1))


def error(n: int) -> str | None:
    """The error of algorithm ``n``, or None if it is valid."""
    return ERRORS[n // 7 % len(ERRORS)] if n % 7 == 3 else None


def objective(n: int) -> float:
    """Minimised, distinct for every ``n``, often within 0.01 of another."""
    return 1.0 + (n * 7919 % 997) / 2000 + n * 1e-7


def embedding(n: int) -> np.ndarray:
    """One of six directions plus noise: similarities on both sides of the
    0.90 and 0.95 deduplication thresholds."""
    centre = np.random.RandomState(1000 + n % 6).normal(size=24)
    noise = np.random.RandomState(n).normal(size=24)
    vector = centre + (0.15 + 0.5 * (n % 5) / 4) * noise
    return vector / np.linalg.norm(vector)
