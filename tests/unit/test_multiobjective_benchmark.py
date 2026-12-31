"""Multi-objective benchmarks (pymoo ZDT/DTLZ/WFG), issue #257."""

import io
import math
import types
import urllib.error
import urllib.request

import numpy as np
import pytest

from iohblade.benchmarks.multiobjective import (
    MultiObjectiveBenchmark,
    MultiObjectiveFunction,
    anytime_hypervolume,
    mo_dtlz,
    mo_quick,
    mo_wfg,
    mo_zdt,
)
from iohblade.benchmarks.multiobjective.mo_benchmark import (
    MO_DEPENDENCIES,
    _pymoo_problem,
    function_spec,
)
from iohblade.config import ConfigError, load_plan
from iohblade.solution import Solution
from iohblade.utils import OverBudgetException

RANDOM = """
import numpy as np

class RandomSearch:
    def __init__(self, budget, dim):
        self.budget, self.dim = budget, dim

    def __call__(self, func):
        X = np.random.uniform(func.bounds.lb, func.bounds.ub, (self.budget, self.dim))
        return func(X)
"""


# ---------------------------------------------------------------- specs


def test_function_spec_defaults_and_errors():
    assert function_spec("zdt1") == {"name": "zdt1"}
    assert function_spec("DTLZ2") == {"name": "dtlz2", "n_obj": 3}
    assert function_spec({"name": "dtlz2", "n_obj": 2}) == {"name": "dtlz2", "n_obj": 2}
    assert function_spec("wfg4") == {"name": "wfg4", "n_var": 10, "n_obj": 2}
    with pytest.raises(ValueError, match="Unknown multi-objective function"):
        function_spec("sphere")
    with pytest.raises(ValueError, match="needs a 'name'"):
        function_spec({"n_obj": 2})


# ---------------------------------------------------------------- func


def _func(name="zdt1", budget=10):
    func, _ = _func_and_record(name, budget)
    return func


def _func_and_record(name="zdt1", budget=10):
    return MultiObjectiveFunction.create(_pymoo_problem(function_spec(name)), budget)


def test_function_single_and_batch_calls_are_recorded():
    func, record = _func_and_record("zdt1", budget=10)
    assert func.meta_data.n_variables == 30 and func.meta_data.n_objectives == 2
    f = func(np.full(30, 0.5))
    assert f.shape == (2,)
    F = func(np.random.uniform(0, 1, (4, 30)))
    assert F.shape == (4, 2)
    assert func.state.evaluations == 5
    assert record.evaluations == 5
    assert np.allclose(record.objectives()[0], f)


def test_function_clips_to_bounds_and_checks_input():
    func = _func("zdt1", budget=10)
    inside = func(np.zeros(30))
    outside = func(np.full(30, -5.0))  # clipped to the lower bound 0
    assert np.allclose(inside, outside)
    with pytest.raises(ValueError, match="dimension 30"):
        func(np.zeros(3))
    with pytest.raises(ValueError, match="NaN or inf"):
        func(np.full(30, np.nan))


def test_function_enforces_the_budget_and_keeps_what_fits():
    func, record = _func_and_record("zdt1", budget=5)
    func(np.random.uniform(0, 1, (3, 30)))
    with pytest.raises(OverBudgetException):
        func(np.random.uniform(0, 1, (4, 30)))  # only 2 more fit
    assert func.state.evaluations == 5 and len(record.objectives()) == 5
    with pytest.raises(OverBudgetException):
        func(np.zeros(30))
    assert func.state.evaluations == 5


def test_function_hides_the_problem():
    func = _func()
    assert not hasattr(func, "problem")
    assert not hasattr(func, "pareto_front")


def test_candidate_cannot_reach_the_scoring_record():
    func, record = _func_and_record("zdt1", budget=10)
    # No attribute holds the record (review finding on #258).
    assert not any(hasattr(func, a) for a in ("_archive", "_record", "_count"))
    with pytest.raises(AttributeError):
        func._archive = []  # __slots__: no new attributes
    F = func(np.full(30, 0.5))
    F[:] = -100.0  # the returned array is a copy
    assert np.all(record.objectives()[0] > -100.0)
    copy = record.objectives()
    copy[:] = -100.0  # objectives() returns a copy too
    assert np.all(record.objectives()[0] > -100.0)


def test_tampering_attempt_does_not_change_the_score():
    cheat = (
        "import numpy as np\n"
        "class Cheat:\n"
        "    def __init__(self, budget, dim):\n"
        "        self.budget, self.dim = budget, dim\n"
        "    def __call__(self, func):\n"
        "        func(np.full(self.dim, 0.5))\n"
        "        for name in ('_archive', '_record'):\n"
        "            try:\n"
        "                getattr(func, name).extend([np.zeros(2)] * 1000)\n"
        "            except AttributeError:\n"
        "                pass\n"
    )
    problem = MultiObjectiveBenchmark(["zdt1"], ["zdt2"], budget_factor=5, runs=1)
    solution = problem.evaluate(Solution(code=cheat, name="Cheat"))
    run = solution.metadata["performance_data"][0]
    assert run["evaluations"] == 1
    assert run["final_hv"] < 0.5


# ---------------------------------------------------------------- scoring


def test_pareto_front_scores_about_one():
    front = _pymoo_problem(function_spec("zdt1")).pareto_front()
    result = anytime_hypervolume(front, front, budget=len(front), checkpoints=1)
    assert result["final_hv"] == pytest.approx(1.0)
    assert result["igd_plus"] == pytest.approx(0.0, abs=1e-12)
    assert result["distance"] == 0.0
    # The whole front within the first checkpoint (budget/50 evaluations):
    # the area is close to 1. Found only halfway, the area is about halved.
    early = np.vstack([front, np.full((4900, 2), 5.0)])
    assert anytime_hypervolume(early, front, budget=5000)["area"] > 0.99
    late = np.vstack([np.full((2500, 2), 0.95), front, np.full((2400, 2), 5.0)])
    assert 0.5 < anytime_hypervolume(late, front, budget=5000)["area"] < 0.8


def test_points_outside_the_box_give_negative_but_ordered_scores():
    front = _pymoo_problem(function_spec("zdt1")).pareto_front()
    near = np.full((10, 2), 1.5)  # normalised distance ~0.57 from the box
    far = np.full((10, 2), 10.0)
    near_score = anytime_hypervolume(near, front, budget=10)["area"]
    far_score = anytime_hypervolume(far, front, budget=10)["area"]
    assert -1.0 < far_score < near_score < 0.0
    assert anytime_hypervolume(np.empty((0, 2)), front, budget=10)["area"] == -1.0


def test_better_front_scores_higher():
    front = _pymoo_problem(function_spec("zdt1")).pareto_front()
    worse = front + 0.2
    better = front + 0.05
    assert (
        anytime_hypervolume(better, front, budget=100)["area"]
        > anytime_hypervolume(worse, front, budget=100)["area"]
    )


# ---------------------------------------------------------------- problem


def test_evaluate_scores_and_reports():
    problem = MultiObjectiveBenchmark(["zdt1"], ["zdt2"], budget_factor=5, runs=2)
    solution = problem.evaluate(Solution(code=RANDOM, name="RandomSearch"))
    assert -1.0 < solution.fitness <= 1.0
    data = solution.metadata["performance_data"]
    assert [r["seed"] for r in data] == [0, 1]
    # budget = budget_factor * n_var = 5 * 30 for ZDT1
    assert all(r["budget"] == 150 and r["evaluations"] == 150 for r in data)
    assert "zdt1" in solution.feedback and "IGD+" in solution.feedback
    tested = problem.test(Solution(code=RANDOM, name="RandomSearch"))
    assert {r["function"] for r in tested.metadata["performance_data"]} == {"zdt2"}


def test_evaluate_is_reproducible_per_seed():
    problem = MultiObjectiveBenchmark(["zdt1"], ["zdt2"], budget_factor=3, runs=1)
    a = problem.evaluate(Solution(code=RANDOM, name="RandomSearch")).fitness
    b = problem.evaluate(Solution(code=RANDOM, name="RandomSearch")).fitness
    assert a == b


def test_evaluate_errors():
    problem = MultiObjectiveBenchmark(["zdt1"], ["zdt2"], budget_factor=2, runs=1)
    lazy = "class Lazy:\n    def __init__(self, budget, dim):\n        pass\n    def __call__(self, func):\n        return None\n"
    with pytest.raises(ValueError, match="never called func"):
        problem.evaluate(Solution(code=lazy, name="Lazy"))
    with pytest.raises(ValueError, match="not found"):
        problem.evaluate(Solution(code="x = 1", name="Missing"))


def test_over_budget_candidates_are_scored_on_what_fits():
    greedy = RANDOM.replace("(self.budget, self.dim)", "(self.budget * 2, self.dim)")
    problem = MultiObjectiveBenchmark(["zdt1"], ["zdt2"], budget_factor=2, runs=1)
    solution = problem.evaluate(Solution(code=greedy, name="RandomSearch"))
    assert solution.metadata["performance_data"][0]["evaluations"] == 2 * 30
    assert math.isfinite(solution.fitness)


def test_constructor_validation():
    with pytest.raises(ValueError, match="Unknown multi-objective"):
        MultiObjectiveBenchmark(["sphere"])
    with pytest.raises(ValueError, match="'budget_factor' must be an integer"):
        MultiObjectiveBenchmark(budget_factor=0)
    with pytest.raises(Exception):
        MultiObjectiveBenchmark([{"name": "dtlz2", "n_obj": "three"}])


def test_config_tags_dependencies_and_suites():
    from iohblade.tags import ObjectiveType, PrimaryCategories

    problem = MultiObjectiveBenchmark()
    config = problem.get_config()
    assert PrimaryCategories.BBO in config["tags"]
    assert ObjectiveType.MULTI_OBJECTIVE in config["tags"]
    # The fitness is a scalar (the score), so no per-objective keys.
    assert "keys" not in config["config"]
    assert all(dep in problem.dependencies for dep in MO_DEPENDENCIES)
    assert problem.minimisation is False
    sizes = {make.__name__: make() for make in (mo_quick, mo_zdt, mo_dtlz, mo_wfg)}
    assert [p.name for ps in sizes.values() for p in ps] == [
        "MO-quick",
        "MO-ZDT",
        "MO-DTLZ",
        "MO-WFG",
    ]
    (dtlz,) = sizes["mo_dtlz"]
    assert all(spec["n_obj"] == 3 for spec in dtlz.training_instances)
    assert [s["name"] for s in dtlz.training_instances] == [
        "dtlz1",
        "dtlz2",
        "dtlz6",
        "dtlz7",
    ]
    assert [s["name"] for s in dtlz.test_instances] == ["dtlz3", "dtlz4", "dtlz5"]


# ---------------------------------------------------------------- YAML

BASE = {
    "experiment": {"output_dir": "results/mo", "runs": 1, "budget": 5},
    "llms": {"a": {"provider": "dummy"}},
    "methods": [{"type": "random_search", "llm": "a"}],
}


def test_yaml_problem_and_suite():
    plan = load_plan(
        {
            **BASE,
            "problems": [
                {
                    "type": "multiobjective",
                    "name": "mine",
                    "params": {
                        "training_instances": ["zdt1", {"name": "dtlz2", "n_obj": 3}],
                        "test_instances": ["wfg4"],
                        "budget_factor": 100,
                    },
                },
                {"suite": "mo_quick"},
            ],
        },
        env={},
    )
    names = [p.name for p in plan.problems]
    assert names == ["mine", "MO-quick"]
    assert plan.problems[0].budget_factor == 100


def test_yaml_reports_an_unknown_function():
    with pytest.raises(ConfigError) as exc:
        load_plan(
            {
                **BASE,
                "problems": [
                    {
                        "type": "multiobjective",
                        "params": {"training_instances": ["zdt9"]},
                    }
                ],
            },
            env={},
        )
    assert "zdt9" in "\n".join(str(i) for i in exc.value.issues)


def test_default_budget_and_timeout_scale_with_dimension():
    problem = MultiObjectiveBenchmark(["zdt1"], [{"name": "dtlz2", "n_obj": 3}])
    assert problem.budget_factor == 2000
    # 3 runs * 2000 * 30 variables (ZDT1) = 180 000 evaluations, 2 ms each
    assert problem.eval_timeout == 360
    assert MultiObjectiveBenchmark(["zdt1"], budget_factor=1).eval_timeout == 300
    assert MultiObjectiveBenchmark(eval_timeout=42).eval_timeout == 42


# ---------------------------------------------------------------- COCO


def test_coco_function_specs():
    from iohblade.benchmarks.multiobjective.mo_benchmark import _label, is_coco

    spec = function_spec("bbob-biobj_f03_i02_d10")
    assert spec == {
        "name": "bbob-biobj",
        "function": 3,
        "instance": 2,
        "dimension": 10,
    }
    assert is_coco(spec) and _label(spec) == "bbob-biobj_f03_i02_d10"
    assert function_spec({"name": "bbob-biobj", "function": 7}) == {
        "name": "bbob-biobj",
        "function": 7,
        "instance": 1,
        "dimension": 5,
    }
    for bad, message in (
        ("bbob-biobj_f56_i01_d05", "function 56 is not available"),
        ("bbob-biobj_f01_i11_d05", "instance 11"),
        ("bbob-biobj_f01_i01_d04", "dimension 4"),
        ({"name": "bbob-biobj"}, "needs a 'function'"),
        ({"name": "bbob-biobj", "function": 1, "n_obj": 3}, "Unknown arguments"),
        ({"name": "bbob-biobj", "function": "one"}, "must be integers"),
        ({"name": "bbob-biobj_f01_i01_d05", "dimension": 3}, "either as its id"),
        ("bbob-biobj-ext_f60_i01_d05", "Unknown COCO function"),
    ):
        with pytest.raises(ValueError, match=message):
            function_spec(bad)


def test_coco_problem_without_cocoex_installed():
    # Building the problem needs no coco-experiment (only evaluating it).
    from iohblade.benchmarks.multiobjective.mo_benchmark import (
        COCO_DEPENDENCIES,
        coco_reference_hypervolume,
        mo_bbob_biobj,
    )

    problem = MultiObjectiveBenchmark(["bbob-biobj_f01_i01_d05"], ["zdt1"])
    assert all(dep in problem.dependencies for dep in COCO_DEPENDENCIES)
    assert "bbob-biobj" in problem.task_prompt and "ZDT" in problem.task_prompt
    assert "COCO" in problem.get_config()["config"]["reference_point"]
    assert "coco" not in "".join(MultiObjectiveBenchmark().dependencies)
    # The double sphere's front is convex: 1 - 1/6 in the normalised space.
    assert coco_reference_hypervolume(1, 1, 5) == pytest.approx(5 / 6, abs=1e-6)
    suite = mo_bbob_biobj(dimension=2)
    assert len(suite) == 55
    assert [p.name for p in suite[:2]] == ["MO-bbob-biobj-f01", "MO-bbob-biobj-f02"]
    for function, problem in enumerate(suite, start=1):
        assert {s["function"] for s in problem.training_instances} == {function}
        assert [s["instance"] for s in problem.training_instances] == [1, 2, 3, 4, 5]
        assert [s["instance"] for s in problem.test_instances] == [6, 7, 8, 9, 10]
        assert {s["dimension"] for s in problem.test_instances} == {2}
        assert problem.runs == 1
    # 5 instances x 1 run x 2000 x 2 evaluations: the minimum timeout.
    assert suite[0].eval_timeout == 300
    assert [p.name for p in mo_bbob_biobj(functions=[3, 20])] == [
        "MO-bbob-biobj-f03",
        "MO-bbob-biobj-f20",
    ]
    with pytest.raises(ValueError, match="function 56"):
        mo_bbob_biobj(functions=[56])
    with pytest.raises(ValueError, match="at least one"):
        mo_bbob_biobj(functions=[])


def test_coco_function_and_scoring():
    pytest.importorskip("cocoex")
    from iohblade.benchmarks.multiobjective.mo_benchmark import make_function

    function, reference = make_function(function_spec("bbob-biobj_f01_i01_d05"))
    assert reference.front is None and reference.reference_point == 1.0
    lb, ub = function.bounds()
    assert np.all(lb == -5) and np.all(ub == 5)
    F = function.evaluate(np.random.uniform(-5, 5, (200, 5)))
    assert F.shape == (200, 2)
    assert np.all(F >= reference.ideal) and np.all(reference.ideal < reference.nadir)
    problem = MultiObjectiveBenchmark(
        ["bbob-biobj_f01_i01_d05"], ["zdt1"], budget_factor=20, runs=1
    )
    solution = problem.evaluate(Solution(code=RANDOM, name="RandomSearch"))
    (run,) = solution.metadata["performance_data"]
    assert run["budget"] == 100 and 0 < run["final_hv"] <= 1
    assert math.isnan(run["igd_plus"]) and "IGD+" not in solution.feedback
    # COCO's log scale: the score follows the final gap to the reference HV.
    assert run["gap"] > 0 and len(run["curve"]["gap"]) == 50
    assert run["curve"]["hv"][-1] == pytest.approx(run["final_hv"])
    assert run["area"] <= -math.log10(min(run["curve"]["gap"])) / 5 + 1e-12
    assert "COCO's reference hypervolume" in solution.feedback
    assert "log scale" in problem.task_prompt
    assert -1 < solution.fitness <= 1


def test_coco_needs_cocoex(monkeypatch):
    import sys

    from iohblade.benchmarks.multiobjective.mo_benchmark import make_function

    monkeypatch.setitem(sys.modules, "cocoex", None)
    with pytest.raises(ImportError, match="coco-experiment"):
        make_function(function_spec("bbob-biobj_f01_i01_d05"))


# ---------------------------------------------------------------- trajectory


def test_improving_evaluations_match_brute_force():
    from iohblade.benchmarks.multiobjective.mo_benchmark import improving_evaluations

    rng = np.random.default_rng(1)
    F = rng.uniform(0, 1, (300, 3))
    F[50] = F[10]  # an equal point is dominated (weakly) by the earlier one
    expected = [
        i for i in range(len(F)) if not any(np.all(F[j] <= F[i]) for j in range(i))
    ]
    assert improving_evaluations(F).tolist() == expected
    assert improving_evaluations(np.empty((0, 2))).tolist() == []


def test_trajectory_reproduces_the_hypervolume():
    import moocore

    problem = MultiObjectiveBenchmark(
        [{"name": "dtlz2", "n_obj": 3}],
        ["zdt1"],
        budget_factor=20,
        runs=1,
        record_trajectory=True,
    )
    solution = problem.evaluate(Solution(code=RANDOM, name="RandomSearch"))
    (run,) = solution.metadata["performance_data"]
    trajectory = run["trajectory"]
    evaluations = trajectory["evaluations"]
    assert evaluations == sorted(evaluations) and evaluations[0] == 1
    assert len(evaluations) < run["evaluations"]
    ideal = np.array(trajectory["ideal"])
    points = (np.array(trajectory["objectives"]) - ideal) / (
        np.array(trajectory["nadir"]) - ideal
    )
    hv = moocore.hypervolume(points, ref=np.full(3, trajectory["reference_point"]))
    assert hv / trajectory["reference_hypervolume"] == pytest.approx(run["final_hv"])
    # Not recorded by default (it can be thousands of points per run).
    plain = MultiObjectiveBenchmark(["zdt1"], budget_factor=2, runs=1)
    (run,) = plain.evaluate(Solution(code=RANDOM, name="R")).metadata[
        "performance_data"
    ]
    assert "trajectory" not in run


def test_anytime_hypervolume_needs_a_reference_and_budget():
    with pytest.raises(ValueError, match="reference front"):
        anytime_hypervolume(np.zeros((1, 2)), budget=1)
    front = _pymoo_problem(function_spec("zdt1")).pareto_front()
    with pytest.raises(ValueError, match="budget"):
        anytime_hypervolume(np.zeros((1, 2)), front)


def test_log_scale_scores_the_gap_to_the_reference_hypervolume():
    import moocore

    from iohblade.benchmarks.multiobjective.mo_benchmark import front_reference

    front = _pymoo_problem(function_spec("zdt1")).pareto_front()
    reference = front_reference(front)._replace(scale="log")
    # The whole reference front: no gap, score 1.
    exact = anytime_hypervolume(
        front, budget=len(front), checkpoints=1, reference=reference
    )
    assert exact["area"] == pytest.approx(1.0) and exact["gap"] < 1e-5
    # A shifted front: -log10(gap) / 5 at every checkpoint.
    shifted = front + 0.02
    result = anytime_hypervolume(
        shifted, budget=len(front), checkpoints=1, reference=reference
    )
    hv = moocore.hypervolume((shifted - reference.ideal), ref=np.full(2, 1.1))
    gap = reference.hypervolume - hv
    assert result["gap"] == pytest.approx(gap)
    assert result["area"] == pytest.approx(-math.log10(gap) / 5)
    assert result["curve"]["gap"] == [pytest.approx(gap)]
    # On the linear scale: the normalised hypervolume.
    linear = anytime_hypervolume(shifted, front, len(front), checkpoints=1)
    assert "gap" not in linear and linear["area"] == pytest.approx(
        hv / reference.hypervolume
    )
    # Outside the box it is the same negative distance as on the linear scale.
    far = np.full((5, 2), 3.0)
    assert anytime_hypervolume(far, budget=5, reference=reference)[
        "area"
    ] == pytest.approx(anytime_hypervolume(far, front, 5)["area"])


@pytest.mark.parametrize("code, attempts", [(503, 3), (404, 1)])
def test_pareto_front_download_is_repeated(monkeypatch, tmp_path, code, attempts):
    """pymoo downloads DTLZ7's front; an overloaded server is not an error."""
    remote = pytest.importorskip("pymoo.util.remote")
    from iohblade.benchmarks.multiobjective import mo_benchmark

    front = np.array([[0.0, 1.0, 2.0], [1.0, 0.0, 3.0], [0.5, 0.5, 2.5]])
    calls, delays = [], []

    def urlopen(url, timeout=None):
        calls.append(url)
        if len(calls) < 3:
            raise urllib.error.HTTPError(url, code, "Backend.max_conn", {}, None)
        text = io.StringIO()
        np.savetxt(text, front)
        return io.BytesIO(text.getvalue().encode())

    empty_cache = remote.Remote("https://example.org/", str(tmp_path))
    monkeypatch.setattr(remote.Remote, "get_instance", lambda: empty_cache)
    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(remote, "time", types.SimpleNamespace(sleep=delays.append))
    if code == 404:
        with pytest.raises(OSError, match="could not download"):
            mo_benchmark.make_function({"name": "dtlz7", "n_obj": 3})
    else:
        _, reference = mo_benchmark.make_function({"name": "dtlz7", "n_obj": 3})
        assert np.allclose(reference.ideal, front.min(axis=0))
        assert delays == [1, 2]
    assert len(calls) == attempts


def test_wfg2_reference_covers_the_whole_front():
    """pymoo before 0.6.2.1 sampled the gaps of WFG2's front, so its
    hypervolume was too small and varied between calls (0.749 to 0.756)."""
    pytest.importorskip("pymoo")
    from iohblade.benchmarks.multiobjective.mo_benchmark import make_function

    _, reference = make_function({"name": "wfg2", "n_obj": 2, "n_var": 10})
    assert reference.hypervolume == pytest.approx(0.7668, abs=5e-4)
