"""The example solution in every built-in problem's prompt must work.

The example is shown to the LLM as a model answer, and `iohblade check`
evaluates it as the reference solution, so a broken example misleads both.
The examples are evaluated in-process here (no virtualenv), which keeps the
test fast; `iohblade check` covers the isolated evaluation. With `use_best`,
the example returns the best known configuration unchanged, so it must
score the best known value. Every problem's `get_config()` must also give the
keys the experiment log needs.
"""

import math
import re

import pytest

from iohblade.experiment import Experiment
from iohblade.registry import registry
from iohblade.solution import Solution
from iohblade.utils import first_class_name

CODE = re.compile(r"```(?:python)?\n(.*?)\n```", re.S)

# Problems that need network data, GPUs or optional dependency groups.
SKIPPED = {"automl", "kerneltuner", "photonics"}

# Default suites (iohblade.benchmarks.suites) combine problems covered
# elsewhere; tests/unit/test_suites.py checks their contents.
DEFAULT_SUITES = {
    "bbob_groups",
    "bbob",
    "ma_bbob",
    "continuous_bbo",
    "alphaevolve_math",
    "combinatorial",
    "default",
    "quick",
    "full",
}

# Multi-objective suites take budget_factor and runs (not use_best); a small budget
# keeps the test fast.
MO_SUITES = {"mo_quick", "mo_zdt", "mo_dtlz", "mo_wfg", "mo_bbob_biobj"}

# Cases that need an optional package (skipped without it).
NEEDS = {"suite:mo_bbob_biobj": "cocoex"}


def _problem_instances():
    cases = {
        "circle_packing": lambda: [registry.resolve("problem", "circle_packing")()],
        "tsp": lambda: [registry.resolve("problem", "tsp")("A-n53-k7")],
        "vrp": lambda: [registry.resolve("problem", "vrp")("A-n53-k7")],
        "graph_coloring": lambda: [registry.resolve("problem", "graph_coloring")("1")],
        "euclidian_steiner_tree": lambda: [
            registry.resolve("problem", "euclidian_steiner_tree")(20)
        ],
        "spherical_code": lambda: [registry.resolve("problem", "spherical_code")()],
        "toy_multiobjective": lambda: [
            registry.resolve("problem", "toy_multiobjective")()
        ],
        "multiobjective": lambda: [
            registry.resolve("problem", "multiobjective")(budget_factor=5, runs=1)
        ],
        "rectangle_packing": lambda: [
            registry.resolve("problem", "rectangle_packing")()
        ],
        "bbob_sbox": lambda: [
            registry.resolve("problem", "bbob_sbox")(
                dims=[2], training_instances=[(1, 1)], test_instances=[(1, 2)]
            )
        ],
        "ma_bbob": lambda: [
            registry.resolve("problem", "ma_bbob")(
                dims=[2], training_instances=[1], test_instances=[2]
            )
        ],
    }
    for suite in registry.keys("suite"):
        if suite in DEFAULT_SUITES:
            continue
        if suite in MO_SUITES:
            cases[f"suite:{suite}"] = lambda s=suite: registry.resolve("suite", s)(
                budget_factor=5, runs=1
            )
            continue
        if suite == "matrix_multiplication":
            cases[f"suite:{suite}"] = lambda s=suite: [
                registry.resolve("suite", s)()[i] for i in (0, 27, 53)
            ]
            continue
        for best in (False, True):
            cases[f"suite:{suite}:best={best}"] = (
                lambda s=suite, b=best: registry.resolve("suite", s)(use_best=b)
            )
    return cases


CASES = _problem_instances()

CONFIG_KEYS = {"tags", "name", "prompt", "minimisation", "evaluator", "config"}

# Seeds (AlphaEvolve's configurations) that are clearly below the best
# known value, with the score they reach.
SEED_SCORES = {"kissing_number_11d": 593, "auto_corr_ineq_2": 0.8962799}


def test_every_builtin_problem_is_covered():
    covered = set()
    for key, make in CASES.items():
        if key.startswith("suite:"):
            continue
        covered.add(key)
    problems_from_suites = set()
    for suite in registry.keys("suite"):
        if suite in DEFAULT_SUITES:
            continue
        for problem in registry.resolve("suite", suite)():
            problems_from_suites.add(type(problem).__name__)
    missing = []
    for key in registry.keys("problem"):
        if key in SKIPPED or key in covered:
            continue
        cls = registry.resolve("problem", key)
        if cls.__name__ not in problems_from_suites:
            missing.append(key)
    assert not missing, f"Add these problems to CASES: {missing}"


@pytest.mark.parametrize("key", sorted(CASES))
def test_example_in_prompt_evaluates(key):
    if key in NEEDS:
        pytest.importorskip(NEEDS[key])
    for problem in CASES[key]():
        match = CODE.search(problem.example_prompt or "")
        assert match, f"{problem.name}: no ```python block in example_prompt"
        code = match.group(1)
        name = first_class_name(code)
        assert name, f"{problem.name}: no class in the example"
        result = problem.evaluate(Solution(code=code, name=name))
        assert not result.error, f"{problem.name}: {result.error}"
        try:
            values = [float(result.fitness)]
        except TypeError:  # multi-objective
            values = [float(v) for v in result.fitness.values().values()]
        assert all(
            math.isfinite(v) for v in values
        ), f"{problem.name}: fitness {result.fitness} ({result.feedback})"
        best_known = getattr(problem, "best_known", None)
        if key.endswith("best=True") and best_known is not None:
            expected = SEED_SCORES.get(problem.name, best_known)
            assert values[0] == pytest.approx(
                float(expected), rel=2e-3
            ), f"{problem.name}: {values[0]} vs best known {expected}"
        assert CONFIG_KEYS <= set(problem.get_config()), problem.name


def test_get_config_of_problems_without_example_check():
    from iohblade.benchmarks.kerneltuner.kerneltuner import Kerneltuner

    configs = [Kerneltuner().get_config()]
    try:
        from iohblade.benchmarks.photonics.photonics import Photonics

        configs.append(Photonics(None).get_config())
    except ImportError:  # needs the extraproblems dependency group (PyMoosh)
        pass
    for config in configs:
        assert CONFIG_KEYS <= set(config)
        # Experiment._log_data hashes this config when every run finishes.
        assert Experiment._get_hash(None, config)
