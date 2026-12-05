"""Tests for the bi-objective BBOB_Pair problem."""

import pickle

import pytest

from iohblade.benchmarks.BBOB.bbob_pair import OBJECTIVES, BBOB_Pair, run_seed
from iohblade.fitness import Fitness
from iohblade.methods.llamea import mo_unsupported_reason, objective_keys
from iohblade.registry import registry
from iohblade.solution import Solution

SEEDED_RANDOM_SEARCH = """
import numpy as np

class SeededRandomSearch:
    def __init__(self, budget=100, dim=2):
        self.budget = budget
        self.dim = dim

    def __call__(self, func):
        f_opt, x_opt = np.inf, None
        for _ in range(self.budget):
            x = np.random.uniform(func.bounds.lb, func.bounds.ub)
            f = func(x)
            if f < f_opt:
                f_opt, x_opt = f, x
        return f_opt, x_opt
"""


def small_problem(**kwargs):
    defaults = dict(
        fid_a=1,
        fid_b=15,
        dims=[2],
        budget_factor=50,
        training_iids_a=[1, 2],
        test_iids_a=[3],
    )
    defaults.update(kwargs)
    return BBOB_Pair(**defaults)


def solution():
    return Solution(code=SEEDED_RANDOM_SEARCH, name="SeededRandomSearch")


def test_default_instances_are_ten_train_and_ten_test():
    problem = BBOB_Pair(fid_a=10, fid_b=21)
    assert problem.training_iids_a == list(range(1, 11))
    assert problem.test_iids_a == list(range(11, 21))
    assert problem.training_iids_b == problem.training_iids_a
    assert problem.test_iids_b == problem.test_iids_a
    assert problem.training_instances[:2] == [(10, 1), (10, 2)]
    assert (21, 10) in problem.training_instances
    assert len(problem.test_instances) == 20
    assert problem.name == "BBOB_Pair_f10_f21"


def test_identity_pair_uses_disjoint_instances():
    problem = BBOB_Pair(fid_a=10, fid_b=10)
    assert problem.training_iids_b == list(range(21, 31))
    assert problem.test_iids_b == list(range(31, 41))
    with pytest.raises(ValueError, match="disjoint"):
        BBOB_Pair(fid_a=10, fid_b=10, training_iids_b=[1, 2])


@pytest.mark.parametrize("fid", [0, 25])
def test_invalid_function_id(fid):
    with pytest.raises(ValueError, match="1-24"):
        BBOB_Pair(fid_a=fid)


def test_evaluate_gives_two_objectives_and_metadata():
    problem = small_problem()
    result = problem.evaluate(solution())
    assert isinstance(result.fitness, Fitness)
    assert sorted(result.fitness.keys()) == list(OBJECTIVES)
    for key in OBJECTIVES:
        assert 0.0 <= result.fitness[key] <= 1.0
    # the sphere is easier than Rastrigin
    assert result.fitness["obj_a"] > result.fitness["obj_b"]
    assert len(result.metadata["aucs_a"]) == 2
    assert len(result.metadata["aucs_b"]) == 2
    data = result.metadata["performance_data"]
    assert {(d["objective"], d["fid"], d["iid"]) for d in data} == {
        ("obj_a", 1, 1),
        ("obj_a", 1, 2),
        ("obj_b", 15, 1),
        ("obj_b", 15, 2),
    }
    assert "family A" in result.feedback and "family B" in result.feedback


def test_runs_are_seeded_common_random_numbers():
    problem = small_problem()
    first = problem.evaluate(solution()).fitness
    second = problem.evaluate(solution()).fitness
    assert first == second
    other = small_problem(seed=1).evaluate(solution()).fitness
    assert other != first


def test_run_seed_differs_per_run():
    seeds = {run_seed(0, f, i, d) for f in (1, 2) for i in (1, 2) for d in (2, 5)}
    assert len(seeds) == 8


def test_test_instances_are_used_for_test():
    problem = small_problem()
    result = problem.test(solution())
    iids = {d["iid"] for d in result.metadata["performance_data"]}
    assert iids == {3}


def test_test_runs_are_logged_with_an_ioh_dir(tmp_path):
    problem = small_problem(ioh_dir=str(tmp_path))
    sol = solution()
    problem.test(sol)
    assert any(tmp_path.rglob("*.json"))


def test_broken_code_raises_for_the_harness():
    problem = small_problem()
    broken = Solution(
        code="class Broken:\n    def __init__(self, budget, dim):\n        pass\n"
        "    def __call__(self, func):\n        raise RuntimeError('boom')\n",
        name="Broken",
    )
    with pytest.raises(RuntimeError, match="boom"):
        problem.evaluate(broken)


def test_prompt_hides_function_names_unless_revealed():
    hidden = BBOB_Pair(fid_a=10, fid_b=21)
    assert "Ellipsoidal" not in hidden.get_prompt()
    assert "Gallagher" not in hidden.get_prompt()
    assert "two different families" in hidden.get_prompt()
    revealed = BBOB_Pair(fid_a=10, fid_b=21, reveal_functions=True)
    assert "Ellipsoidal function (family A)" in revealed.get_prompt()
    assert "Gallagher" in revealed.get_prompt()


def test_config_declares_multi_objective():
    problem = BBOB_Pair(fid_a=10, fid_b=21, dims=[10])
    config = problem.get_config()
    assert config["config"]["keys"] == list(OBJECTIVES)
    assert config["config"]["fid_a"] == 10
    assert config["config"]["dims"] == [10]
    assert config["minimisation"] is False
    assert objective_keys(problem) == list(OBJECTIVES)
    assert mo_unsupported_reason(problem) is None


def test_to_dict_and_pickle_roundtrip():
    problem = BBOB_Pair(fid_a=3, fid_b=8, seed=4)
    clone = pickle.loads(pickle.dumps(problem))
    assert clone.to_dict() == problem.to_dict()
    assert clone.to_dict()["seed"] == 4
    assert clone.get_prompt() == problem.get_prompt()


USES_SCIPY = """
import numpy as np
import scipy

class UsesScipy:
    def __init__(self, budget=100, dim=2):
        self.budget = budget
        self.dim = dim

    def __call__(self, func):
        x0 = np.random.uniform(func.bounds.lb, func.bounds.ub)
        res = scipy.optimize.minimize(
            func, x0, method="Nelder-Mead", options={"maxfev": self.budget - 5}
        )
        return res.fun, res.x
"""


def test_algorithms_can_use_scipy():
    result = small_problem().evaluate(Solution(code=USES_SCIPY, name="UsesScipy"))
    assert result.fitness["obj_a"] > 0


def test_other_top_level_imports_stay_invisible_in_methods():
    # Separate namespaces (as BBOB_SBOX): only the defined packages work.
    code = """
import random

class UsesRandom:
    def __init__(self, budget=100, dim=2):
        self.budget = budget
        self.dim = dim

    def __call__(self, func):
        x = [random.uniform(-5, 5) for _ in range(self.dim)]
        return func(x), x
"""
    with pytest.raises(NameError, match="random"):
        small_problem().evaluate(Solution(code=code, name="UsesRandom"))


def test_scipy_is_available_and_announced():
    problem = BBOB_Pair()
    assert any(d.startswith("scipy") for d in problem.dependencies)
    assert "scipy.optimize.minimize" in problem.get_prompt()


def test_registry_key():
    assert registry.resolve("problem", "bbob_pair") is BBOB_Pair


# --- single-objective baselines (objective="a" / "b" / "mean") -------------


@pytest.mark.parametrize("objective,fid", [("a", 1), ("b", 15)])
def test_single_function_baseline_evaluates_one_function(objective, fid):
    problem = small_problem(objective=objective)
    assert problem.name == f"BBOB_SO_f{fid}"
    assert {f for f, _ in problem.training_instances} == {fid}
    result = problem.evaluate(solution())
    assert isinstance(result.fitness, float)
    assert {d["fid"] for d in result.metadata["performance_data"]} == {fid}
    # the score equals the matching objective of the bi-objective problem
    both = small_problem().evaluate(solution()).fitness
    key = "obj_a" if objective == "a" else "obj_b"
    assert result.fitness == pytest.approx(both[key])
    assert "family" not in result.feedback


def test_mean_baseline_scores_the_mean_and_reports_both():
    problem = small_problem(objective="mean")
    assert problem.name == "BBOB_Mean_f1_f15"
    result = problem.evaluate(solution())
    both = small_problem().evaluate(solution()).fitness
    assert result.fitness == pytest.approx((both["obj_a"] + both["obj_b"]) / 2)
    assert len(result.metadata["aucs_a"]) == len(result.metadata["aucs_b"]) == 2
    assert "family A" in result.feedback and "family B" in result.feedback


def test_baselines_are_single_objective_problems():
    for objective in ("a", "b", "mean"):
        problem = BBOB_Pair(fid_a=10, fid_b=21, objective=objective)
        config = problem.get_config()
        assert "keys" not in config["config"]
        assert config["config"]["objective"] == objective
        assert mo_unsupported_reason(problem) is not None
        clone = pickle.loads(pickle.dumps(problem))
        assert clone.to_dict() == problem.to_dict()


def test_single_function_prompt_mentions_one_family():
    prompt = BBOB_Pair(fid_a=10, fid_b=21, objective="a").get_prompt()
    assert "one family of functions" in prompt
    assert "family B" not in prompt and "Ellipsoidal" not in prompt
    revealed = BBOB_Pair(
        fid_a=10, fid_b=21, objective="b", reveal_functions=True
    ).get_prompt()
    assert "Gallagher" in revealed


def test_invalid_objective_mode():
    with pytest.raises(ValueError, match="objective"):
        BBOB_Pair(objective="sum")


def test_identity_baseline_does_not_need_disjoint_instances():
    problem = BBOB_Pair(fid_a=10, fid_b=10, objective="a", training_iids_b=[1])
    assert problem.name == "BBOB_SO_f10"
