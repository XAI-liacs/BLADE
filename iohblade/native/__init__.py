"""Native (C++, Rust, Go) candidates for BBOB / SBOX-COST (Linux only).

A C++ driver around IOHexperimenter loads a compiled candidate (a shared
library exporting ``blade_optimize``, see ``sources/blade_native.h``) and
scores it exactly like :class:`~iohblade.benchmarks.BBOB_SBOX` scores
Python code (AOCC of ``aoc_logger`` + ``correct_aoc``), with the CPU and
wall-clock time of each run.

Typical use::

    from iohblade.native import evaluate_bbob
    result = evaluate_bbob(code, "rust", [(1, 1, 5), (15, 1, 5)])
    result.ok, result.feedback, [r["aocc"] for r in result.runs]

Setup (toolchains, IOH, library sets) happens once, on first use or with
``iohblade native setup``; see :mod:`iohblade.native.cache`.
"""

from .build import BuildResult, build_candidate
from .cache import (
    DEFAULT_IOH_VERSION,
    NativeEnv,
    clear,
    ensure_language,
    ioh_version_from,
    native_root,
    status,
)
from .evaluate import NativeEvaluation, build_feedback, evaluate_bbob, run_feedback
from .prompt import api_description, example_solution
from .run import DriverResult, run_bbob, run_seed
from .toolchains import ENV_PASSTHROUGH, NativeSetupError, Toolchain, find_toolchain

__all__ = [
    "BuildResult",
    "DEFAULT_IOH_VERSION",
    "DriverResult",
    "ENV_PASSTHROUGH",
    "NativeEnv",
    "NativeEvaluation",
    "NativeSetupError",
    "Toolchain",
    "api_description",
    "build_candidate",
    "build_feedback",
    "clear",
    "ensure_language",
    "evaluate_bbob",
    "example_solution",
    "find_toolchain",
    "ioh_version_from",
    "native_root",
    "run_bbob",
    "run_feedback",
    "run_seed",
    "status",
]
