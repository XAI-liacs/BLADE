"""Evaluate native code on BBOB / SBOX-COST and describe the outcome."""

from __future__ import annotations

from dataclasses import dataclass, field

from ..languages import get_language
from .build import BuildResult, build_candidate
from .cache import DEFAULT_IOH_VERSION, ensure_language
from .run import DriverResult, run_bbob

_SIGNALS = {
    "SIGSEGV": "segmentation fault: invalid memory access, e.g. an index out "
    "of range or a dangling pointer",
    "SIGBUS": "bus error: invalid memory access",
    "SIGFPE": "arithmetic error, e.g. integer division by zero",
    "SIGABRT": "aborted",
    "SIGILL": "illegal instruction",
    "SIGKILL": "killed, possibly for using too much memory",
}

_REGISTRATION = {
    "cpp": "End the code with BLADE_REGISTER(YourAlgorithmClass).",
    "rust": "End the code with crate::blade_register!(YourAlgorithmType);.",
    "go": "Define func NewAlgorithm(budget, dim int) Optimizer.",
}

# The library set of each language, and how a compiler reports a library
# outside it.
LIBRARIES = {
    "cpp": "the C++17 standard library and Eigen 3.4 (#include <Eigen/Dense>)",
    "rust": "the Rust standard library and the crates rand 0.8, rand_distr 0.4 "
    "and nalgebra 0.33",
    "go": "the Go standard library and gonum (gonum.org/v1/gonum/...)",
}
_MISSING_LIBRARY = {
    "cpp": ("No such file or directory",),
    "rust": ("can't find crate", "unresolved import", "use of undeclared crate"),
    "go": ("cannot find module providing package", "is not in std"),
}

STDERR_LINES = 15


@dataclass
class NativeEvaluation:
    """Result of evaluating native code on a list of runs.

    Attributes:
        ok: Whether every run finished (``done`` or ``stopped``).
        feedback: For the LLM: what went wrong ("" when ``ok``).
        runs: The driver's ``run`` events (AOCC, evaluations, timing).
        build: The build of the candidate.
        driver: The driver's result (None when the build failed).
    """

    ok: bool
    feedback: str
    runs: list[dict] = field(default_factory=list)
    build: BuildResult | None = None
    driver: DriverResult | None = None


def _stderr_tail(text: str) -> str:
    lines = [line for line in text.strip().splitlines() if line.strip()]
    return "\n".join(lines[-STDERR_LINES:])


def build_feedback(build: BuildResult) -> str:
    """Feedback for a candidate that did not compile."""
    spec = get_language(build.language)
    text = f"The {spec.display_name} code did not compile:\n{build.log}"
    if any(marker in build.log for marker in _MISSING_LIBRARY[spec.name]):
        text += f"\nOnly these libraries are available: {LIBRARIES[spec.name]}."
    return text


def run_feedback(language: str, result: DriverResult) -> str:
    """Feedback for a driver result ("" when every run finished).

    Like the Python evaluation, it does not tell on which function a
    problem occurred.
    """
    for event in result.events:
        if event.get("event") == "load_error":
            message = event.get("message", "")
            if "blade_optimize" in message:
                return (
                    "The algorithm was not registered, so it could not be run. "
                    + _REGISTRATION[get_language(language).name]
                )
            return f"The compiled algorithm could not be loaded: {message}"
    for run in result.runs:
        status = run.get("status")
        if status in ("done", "stopped"):
            continue
        if status == "failed":
            return f"The algorithm raised an error: {run.get('message', '')}".strip()
        if status == "ignored_budget":
            return (
                "The algorithm was stopped: it kept evaluating after the budget "
                "was used up. Do not catch the exception (or panic) that ends "
                "the run when the budget is used up."
            )
        return f"The algorithm ended with an unexpected status {status!r}."
    if result.timed_out:
        return f"The evaluation timed out after {result.timeout} seconds."
    if result.returncode not in (0, None) or result.unfinished is not None:
        if result.signal_name:
            what = _SIGNALS.get(result.signal_name, result.signal_name)
            text = f"The algorithm crashed ({what})."
        else:
            text = (
                f"The algorithm stopped the process (exit status {result.returncode})."
            )
        tail = _stderr_tail(result.stderr)
        return text + (f"\nError output:\n{tail}" if tail else "")
    return ""


def evaluate_bbob(
    code: str,
    language: str,
    runs: list[tuple[int, int, int]],
    problem_class: str = "BBOB",
    budget_factor: int = 2000,
    ioh_version: str = DEFAULT_IOH_VERSION,
    timeout: float | None = None,
    seed: int = 0,
    use_cache: bool = True,
) -> NativeEvaluation:
    """Build ``code`` and run it on BBOB or SBOX-COST.

    Args:
        code: The algorithm (see the preludes in ``iohblade/native/sources``).
        language: ``"cpp"``, ``"rust"`` or ``"go"`` (or an alias).
        runs: (function id, instance id, dimension) per run.
        problem_class: ``"BBOB"`` or ``"SBOX"``.
        budget_factor: Budget per run is ``budget_factor * dim``.
        ioh_version: IOH version of the driver; use the version of the
            Python evaluation (``ioh_version_from(problem.dependencies)``).
        timeout: Seconds for all runs together (None: no limit).
        seed: Evaluation seed; each run's ``BlackBox`` seed is derived from
            it (:func:`~iohblade.native.run.run_seed`).
        use_cache: Reuse a cached build of the same code.

    Raises:
        NativeSetupError: When the toolchain, IOH or the library set is not
            available: a harness error, raised before the code is used.
    """
    env = ensure_language(language, ioh_version)
    build = build_candidate(code, env, use_cache=use_cache)
    if not build.ok:
        return NativeEvaluation(False, build_feedback(build), build=build)
    result = run_bbob(
        env.driver,
        build.library,
        runs,
        problem_class,
        budget_factor,
        seed=seed,
        timeout=timeout,
    )
    feedback = run_feedback(env.language, result)
    complete = len(result.runs) == len(runs)
    if not feedback and not complete:
        feedback = "The evaluation stopped before all runs were done."
    return NativeEvaluation(not feedback, feedback, result.runs, build, result)
