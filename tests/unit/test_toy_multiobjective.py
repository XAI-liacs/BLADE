"""Tests for the ToyMultiObjective benchmark problem.

The score must come from the points the harness itself evaluated (within
the budget), never from what the candidate returns.
"""

import math
import textwrap

import pytest

from iohblade.benchmarks.toy_multiobjective import ToyMultiObjective
from iohblade.fitness import Fitness
from iohblade.solution import Solution

_GOOD_CODE = """\
import numpy as np


class BiSphereSearcher:
    \"\"\"Simple grid searcher for the bi-sphere toy problem.\"\"\"

    def run(self, objective, budget: int = 100):
        for x in np.linspace(-1.0, 3.0, budget):
            objective(x)
"""


def _toy(body: str) -> Solution:
    code = "class BiSphereSearcher:\n"
    code += "    def run(self, objective, budget=100):\n"
    code += textwrap.indent(textwrap.dedent(body), " " * 8)
    return Solution(code=code, name="BiSphereSearcher")


def _values(fitness):
    return fitness["f1"], fitness["f2"]


@pytest.fixture
def problem():
    return ToyMultiObjective(budget=50)


def test_good_search_scores_both_objectives(problem):
    result = problem.evaluate(Solution(code=_GOOD_CODE))
    assert not result.error, result.feedback
    f = result.fitness
    assert isinstance(f, Fitness)
    assert set(f.keys()) == {"f1", "f2"}
    # Negated (maximised) objectives; the grid gets close to x = 0.
    assert -0.1 <= f["f1"] <= 0.0 and f["f2"] <= 0.0
    assert problem.test(Solution(code=_GOOD_CODE)).fitness == f
    d = problem.to_dict()
    assert d["name"] == "ToyMultiObjective" and d["eval_budget"] == 50


@pytest.mark.parametrize(
    "solution, feedback",
    [
        (Solution(code="this is not valid python ]["), ""),
        (
            Solution(code="def run(objective, budget=100):\n    objective(0)\n"),
            "BiSphereSearcher",
        ),
        # Reports (great) values without evaluating anything.
        (_toy("return (-1e9, -1e9)\n"), ""),
        (_toy("objective(float('nan'))\n"), ""),
    ],
    ids=["broken", "missing-class", "no-evaluations", "nan-x"],
)
def test_invalid_candidates_fail(problem, solution, feedback):
    result = problem.evaluate(solution)
    assert result.error
    assert _values(result.fitness) == (-math.inf, -math.inf)
    assert feedback in result.feedback


@pytest.mark.parametrize(
    "body, expected",
    [
        ("objective(1.0)\nreturn (0.0, 0.0)\n", (-1.0, -1.0)),  # return ignored
        ("objective(0.0)\n", (0.0, -4.0)),  # trade-off: best f1, bad f2
        ("objective(2.0)\n", (-4.0, 0.0)),
        ("objective(100.0)\n", (-9.0, -1.0)),  # clipped to x = 3
    ],
)
def test_score_comes_from_observed_values(problem, body, expected):
    result = problem.evaluate(_toy(body))
    assert not result.error, result.feedback
    assert _values(result.fitness) == expected


def test_budget_is_enforced():
    problem = ToyMultiObjective(budget=5)
    # Evaluates x=0 and x=2 only after the budget: they must not count.
    body = """
        for _ in range(budget):
            objective(1.0)
        objective(0.0)
        objective(2.0)
        """
    result = problem.evaluate(_toy(body))
    assert not result.error
    assert _values(result.fitness) == (-1.0, -1.0)
    assert "more than 5" in result.feedback


def test_swallowed_budget_exception_does_not_help():
    problem = ToyMultiObjective(budget=3)
    body = """
        for x in [1.0, 1.0, 1.0, 0.0, 2.0]:
            try:
                objective(x)
            except Exception:
                pass
        """
    result = problem.evaluate(_toy(body))
    assert not result.error
    assert _values(result.fitness) == (-1.0, -1.0)
    assert "not scored" in result.feedback
