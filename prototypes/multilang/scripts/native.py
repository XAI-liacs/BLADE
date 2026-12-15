"""Phase 0 scripts on top of :mod:`iohblade.native` (Phase 1).

The driver, the preludes and the build code moved into the package
(``iohblade/native``); this module keeps the small interface the Phase 0
scripts (parity.py, errors.py, bench.py) use.
"""

from __future__ import annotations

from pathlib import Path

from iohblade.native import build_candidate, ensure_language, run_bbob

HERE = Path(__file__).resolve().parent.parent


def build(language: str, code: str, use_cache: bool = True):
    """Build ``code``; returns an :class:`iohblade.native.BuildResult`."""
    return build_candidate(code, ensure_language(language), use_cache=use_cache)


def run_driver(
    library: Path,
    runs: list[tuple[int, int, int]],
    problem_class: str = "BBOB",
    budget_factor: int = 2000,
    seed: int = 0,
    profile: bool = False,
    timeout: float = 600,
) -> dict:
    """Run the driver; returns {"returncode", "events", "stdout", "stderr"}."""
    driver = ensure_language("cpp").driver
    result = run_bbob(
        driver,
        library,
        runs,
        problem_class,
        budget_factor,
        seed=seed,
        timeout=timeout,
        profile=profile,
    )
    return {
        "returncode": result.returncode,
        "events": result.events,
        "stdout": result.stdout,
        "stderr": result.stderr,
    }
