"""Known evaluator and prompt issues, found while running LLaMEA campaigns
on MA-BBOB, BBOB, photonics (Bragg) and unit-square packing.

Each test states the intended behaviour and is marked ``xfail(strict=True)``
while the issue is open: a fix turns it into an unexpected pass, and the
marker should then be removed.
"""

from types import SimpleNamespace

import numpy as np
import pytest

from iohblade.solution import Solution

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

NAMESPACE_REASON = (
    "exec(code, globals, locals) with separate dicts: module-level helpers "
    "and imports of the generated code are invisible inside its methods "
    "(NameError)"
)


def _evaluate(problem, code):
    solution = problem.evaluate(Solution(code=code, name="Probe"))
    return solution.fitness


@pytest.mark.xfail(strict=True, raises=NameError, reason=NAMESPACE_REASON)
def test_mabbob_runs_code_as_a_module():
    from iohblade.benchmarks import MA_BBOB

    problem = MA_BBOB(dims=[2], training_instances=[0], budget_factor=20)
    assert np.isfinite(_evaluate(problem, HELPER_OPTIMISER))


@pytest.mark.xfail(strict=True, raises=NameError, reason=NAMESPACE_REASON)
def test_bbob_sbox_runs_code_as_a_module():
    from iohblade.benchmarks.BBOB.bbob_sboxcost import BBOB_SBOX

    problem = BBOB_SBOX(training_instances=[(1, 1)], dims=[2], budget_factor=20)
    assert np.isfinite(_evaluate(problem, HELPER_OPTIMISER))


@pytest.mark.xfail(strict=True, reason=NAMESPACE_REASON)
def test_unit_square_packing_runs_code_as_a_module():
    from iohblade.benchmarks.packing.unit_square_packing import UnitSquarePacking

    assert np.isfinite(_evaluate(UnitSquarePacking(26), HELPER_PACKING))


def _bragg():
    pytest.importorskip("PyMoosh")
    from iohblade.benchmarks.photonics.photonics import Photonics

    return Photonics(None, problem_type="bragg", seeds=1, budget_factor=2)


@pytest.mark.xfail(strict=True, raises=NameError, reason=NAMESPACE_REASON)
def test_photonics_runs_code_as_a_module():
    assert np.isfinite(_evaluate(_bragg(), HELPER_OPTIMISER))


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="Photonics first runs the code on a 2-D BBOB function, which "
    "rejects code written for the structure of the photonic problem",
)
def test_photonics_has_no_2d_test_run():
    code = HELPER_OPTIMISER.replace(
        "self.budget, self.dim = budget, dim",
        "self.budget, self.dim = budget, dim\n"
        "        assert dim % 2 == 0 and dim >= 10  # layer pairs of the stack",
    )
    assert np.isfinite(_evaluate(_bragg(), code))


def _problem_with_context():
    """A problem whose ``get_prompt()`` adds context to ``task_prompt``, as
    the photonics problems add their description and algorithmic insights."""
    return SimpleNamespace(
        name="p",
        task_prompt="TASK",
        example_prompt="EXAMPLE",
        format_prompt="FORMAT",
        get_prompt=lambda: "TASK DESCRIPTION EXAMPLE INSIGHTS FORMAT",
        minimisation=True,
        dependencies=["numpy>=2"],
        get_config=lambda: {"tags": []},
    )


@pytest.mark.xfail(
    strict=True,
    reason="LLaMEA passes problem.task_prompt only; use task_context()",
)
def test_llamea_prompt_keeps_problem_context(monkeypatch):
    from iohblade.methods import LLaMEA

    seen = {}
    monkeypatch.setattr(
        "llamea.llamea.LLaMEA.run",
        lambda self: seen.setdefault("prompt", self.task_prompt),
    )
    LLaMEA(SimpleNamespace(model="m"), budget=5)(_problem_with_context())
    assert "DESCRIPTION" in seen["prompt"] and "INSIGHTS" in seen["prompt"]


@pytest.mark.xfail(
    strict=True,
    reason="EoH's prompts use problem.task_prompt only; use task_context()",
)
def test_eoh_prompt_keeps_problem_context():
    from iohblade.methods.eoh import _BladePrompts

    prompts = _BladePrompts(_problem_with_context())
    assert "DESCRIPTION" in prompts.get_task()
