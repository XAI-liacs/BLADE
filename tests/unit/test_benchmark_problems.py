"""Details of single benchmark problems: how they run the generated code,
their configuration and their feedback.

Tests of open issues state the intended behaviour and are marked
``xfail(strict=True)``: a fix turns them into an unexpected pass, and the
marker should then be removed.
"""

import copy
import types
from pathlib import PurePath

import numpy as np
import pytest

import iohblade.problem as problem_module
from iohblade.solution import Solution

# The AutoML fixture stubs optional modules (openml, smac) that may be
# missing or broken in this environment.
from .test_benchmark_scores_bbob import automl_module  # noqa: F401

# --------------------------------------------------------------------------
# Generated code runs as a module
# --------------------------------------------------------------------------

# Generated code often defines a helper or imports a name at module level
# and uses it inside the class. Run as a module, this is valid Python.
HELPER_OPTIMISER = """
import numpy as np
from numpy.random import default_rng

def clip(x, lb, ub):
    return np.minimum(np.maximum(x, lb), ub)

class Probe:
    def __init__(self, budget, dim):
        self.budget, self.dim = budget, dim

    def __call__(self, func):
        rng = default_rng(0)
        best = np.inf
        for _ in range(min(self.budget, 20)):
            x = clip(rng.uniform(-5, 5, self.dim), func.bounds.lb, func.bounds.ub)
            best = min(best, func(x))
        return best, None
"""

HELPER_PACKING = """
import numpy as np

def grid(n):
    g = int(np.ceil(np.sqrt(n)))
    r = 0.5 / g
    return np.array([[(i % g + 0.5) / g, (i // g + 0.5) / g, r] for i in range(n)])

class Probe:
    def __init__(self, n_circles=26):
        self.n = n_circles

    def __call__(self):
        return grid(self.n)
"""


def _mabbob():
    from iohblade.benchmarks import MA_BBOB

    return MA_BBOB(dims=[2], training_instances=[0], budget_factor=20)


def _packing():
    from iohblade.benchmarks.packing.unit_square_packing import UnitSquarePacking

    return UnitSquarePacking(26)


# The two ways benchmarks build the namespace: code_namespace() (BBOB,
# photonics, AutoML) and prepare_namespace() + compile (the others).
@pytest.mark.parametrize(
    "make, code",
    [(_mabbob, HELPER_OPTIMISER), (_packing, HELPER_PACKING)],
    ids=["mabbob", "unit-square-packing"],
)
def test_generated_code_runs_as_a_module(make, code):
    solution = make().evaluate(Solution(code=code, name="Probe"))
    assert np.isfinite(solution.fitness), solution.feedback


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="Photonics first runs the code on a 2-D BBOB function, which "
    "rejects code written for the structure of the photonic problem",
)
def test_photonics_has_no_2d_test_run():
    pytest.importorskip("PyMoosh")
    from iohblade.benchmarks.photonics.photonics import Photonics

    problem = Photonics(None, problem_type="bragg", seeds=1, budget_factor=2)
    code = HELPER_OPTIMISER.replace(
        "self.budget, self.dim = budget, dim",
        "self.budget, self.dim = budget, dim\n"
        "        assert dim % 2 == 0 and dim >= 10  # layer pairs of the stack",
    )
    solution = problem.evaluate(Solution(code=code, name="Probe"))
    assert np.isfinite(solution.fitness)


def test_bbob_problems_keep_imports():
    from iohblade.benchmarks.BBOB.bbob_sboxcost import BBOB_SBOX
    from iohblade.benchmarks.BBOB.mabbob import MA_BBOB

    for cls in (BBOB_SBOX, MA_BBOB):
        assert cls(imports="import scipy\n").imports == "import scipy\n"
        assert "import ioh" in cls().imports  # the benchmark's own default


# --------------------------------------------------------------------------
# Kerneltuner, AutoML, TSP
# --------------------------------------------------------------------------


def test_kerneltuner_test_and_cache_dir(monkeypatch, tmp_path):
    from iohblade.benchmarks.kerneltuner import kerneltuner as kt_module

    captured = {}

    def fake_generate(name, path, strategies, applications, gpus, **kwargs):
        captured["override"] = kwargs["override"]
        return path / "experiment.json"

    monkeypatch.setattr(kt_module, "generate_experiment_file", fake_generate)
    monkeypatch.setattr(
        kt_module, "get_strategy_scores", lambda path: {"s": {"score": 0.75}}
    )
    cache_dir = str(tmp_path / "cache") + "/"
    problem = kt_module.Kerneltuner(
        gpus=["A100"], kernels=["gemm"], cache_dir=cache_dir
    )
    problem.logger_dir = str(tmp_path)
    sol = Solution(
        code="class MyTuner:\n    def __init__(self):\n        pass\n",
        name="MyTuner",
    )
    assert problem.test(sol).fitness == 0.75
    regex = captured["override"]["experimental_groups_defaults"][
        "pattern_for_full_search_space_filenames"
    ]["regex"]
    # "/" separators on every platform: the value is a regular expression.
    assert regex == (
        PurePath(cache_dir).as_posix().rstrip("/")
        + "/cachefiles/${applications}/${gpus}_T4.json"
    )


def test_automl_get_config(automl_module):  # noqa: F811
    problem = automl_module.AutoML(openml_task_id=None)
    config = problem.get_config()
    assert config["config"]["task_id"] is None
    assert config["config"]["task_type"] is None

    problem.task = types.SimpleNamespace(
        task_type="Supervised Classification", class_labels=["a", "b"]
    )
    config = problem.get_config()
    assert config["config"]["task_type"] == "classification"
    assert config["tags"][-2:] == ["a", "b"]


_TSP_SOLVER = """
class Solver:
    def __init__(self, customers):
        self.customers = customers

    def __call__(self):
        return [c[0] for c in self.customers]
"""


def test_tsp_best_known_distance_in_feedback():
    from iohblade.benchmarks.logistics import TravelingSalesmanProblem

    tsp = TravelingSalesmanProblem("A-n53-k7")
    bad = tsp.evaluate(Solution(code="x = 1", name="Solver"))
    assert bad.fitness == float("inf")
    assert tsp.best_known == float("inf")
    assert "inf" not in bad.feedback.replace("info", "")  # unknown: omitted

    sol = tsp.evaluate(Solution(code=_TSP_SOLVER, name="Solver"))
    assert np.isfinite(sol.fitness)
    assert tsp.best_known == sol.fitness
    assert f"best known distance is {sol.fitness}" in sol.feedback


def test_tsp_best_known_survives_subprocess_evaluation(monkeypatch):
    from iohblade.benchmarks.logistics import TravelingSalesmanProblem

    fitnesses = iter([120.0, float("inf"), 100.0, 130.0])

    def fake_call(self, solution, logger=None):
        # Like the real evaluation: the subprocess works on a copy.
        result = copy.deepcopy(solution)
        result.set_scores(next(fitnesses), "")
        return result

    monkeypatch.setattr(problem_module.Problem, "__call__", fake_call)
    tsp = TravelingSalesmanProblem("A-n53-k7")
    seen = []
    for _ in range(4):
        tsp(Solution())
        seen.append(tsp.best_known)
    assert seen == [120.0, 120.0, 100.0, 100.0]
