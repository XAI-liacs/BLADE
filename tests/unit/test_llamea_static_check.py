"""LLaMEA's static check (llamea>=1.7.0) as BLADE uses it by default."""

import os
import pickle
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from iohblade.config import load_plan
from iohblade.llm import Dummy_LLM
from iohblade.methods import LLaMEA
from iohblade.methods.llamea import (
    ANY_NAME,
    DEFAULT_STATIC_CHECK,
    ProblemStaticCheck,
    predefined_names,
)

sys.path.insert(0, str(Path(__file__).parent))
from test_benchmark_examples import CASES, CODE  # noqa: E402

GOOD = (
    "# Description: Good\n# Code:\n```python\n"
    "import numpy as np\n\n\nclass Good:\n"
    "    def __call__(self, func):\n        return np.zeros(2)\n```"
)
UNDEFINED = (
    "# Description: Broken\n# Code:\n```python\n"
    "class Broken:\n    def __call__(self, func):\n"
    "        return missing_name\n```"
)


@pytest.fixture
def llm():
    return SimpleNamespace(model="m")


def _problem(imports="import numpy as np\n", names=()):
    return SimpleNamespace(
        name="p",
        task_prompt="TASK",
        example_prompt="EXAMPLE",
        format_prompt="FORMAT",
        minimisation=False,
        imports=imports,
        predefined_names=tuple(names),
        get_config=lambda: {"tags": []},
    )


# region checker
def test_predefined_names_from_imports_and_problem():
    problem = _problem(
        "import numpy as np\nimport os.path\nfrom math import pi as PI, sqrt\n",
        names=("OptAlg",),
    )
    assert predefined_names(problem) == {"np", "os", "PI", "sqrt", "OptAlg"}
    assert predefined_names(_problem(imports="import (")) == set()
    assert predefined_names(SimpleNamespace()) == set()


def test_predefined_names_only_from_module_level():
    imports = (
        "try:\n    import scipy\nexcept ImportError:\n    scipy = None\n"
        "if True:\n    import json\n"
        "def helper():\n    import math\n"
        "class Helper:\n    import re\n"
    )
    assert predefined_names(_problem(imports)) == {"scipy", "json"}


def test_star_import_reports_no_undefined_names():
    names = predefined_names(_problem("import numpy as np\nfrom foo import *\n"))
    assert ANY_NAME in names
    check = ProblemStaticCheck("ruff", names)
    assert check("def f():\n    return bar\n") is None
    assert check("def f(:\n").startswith("SyntaxError")


def test_ruff_check_accepts_predefined_names_only():
    check = ProblemStaticCheck("ruff", {"np", "OptAlg"})
    code = "class A(OptAlg):\n    def f(self):\n        return np.ones(2)\n"
    assert check(code) is None
    report = check(code.replace("np.ones(2)", "np.ones(n)"))
    assert "F821" in report and "`n`" in report and "`np`" not in report
    assert check("def f(:\n").startswith("SyntaxError")


def test_ruff_check_handles_non_ascii_code_in_any_locale():
    """The code goes to ruff as UTF-8, whatever the locale's encoding (on
    Windows cp1252, which cannot encode e.g. the subset sign)."""
    script = (
        "from iohblade.methods.llamea import ProblemStaticCheck\n"
        "check = ProblemStaticCheck('ruff')\n"
        "assert check(\"x = 'a \\u2282 b'\\n\") is None\n"
        "report = check(\"def f():\\n    return '\\u2282' + missing\\n\")\n"
        "assert 'F821' in report and 'missing' in report, report\n"
    )
    env = {**os.environ, "LC_ALL": "C", "LANG": "C", "PYTHONUTF8": "0"}
    env["PYTHONCOERCECLOCALE"] = "0"
    result = subprocess.run(
        [sys.executable, "-X", "utf8=0", "-c", script],
        capture_output=True,
        text=True,
        env=env,
    )
    assert result.returncode == 0, result.stderr


def test_basic_check_and_bad_mode():
    check = ProblemStaticCheck("basic")
    assert check("y = missing_name\n") is None
    assert check("def f(:\n").startswith("SyntaxError")
    with pytest.raises(ValueError):
        ProblemStaticCheck("pylint")


def test_checker_pickles():
    check = pickle.loads(pickle.dumps(ProblemStaticCheck("ruff", {"np"})))
    assert check.mode == "ruff" and check.names == {"np"}


def _examples():
    for key, make in CASES.items():
        try:
            problems = make()
        except Exception:  # optional data or packages missing
            continue
        for problem in problems:
            for code in CODE.findall(problem.example_prompt)[-1:]:
                yield key, problem, code


def test_every_benchmark_example_passes_the_default_check():
    checked = 0
    for key, problem, code in _examples():
        check = ProblemStaticCheck(DEFAULT_STATIC_CHECK, predefined_names(problem))
        assert check(code) is None, key
        checked += 1
    assert checked > 10


def test_kerneltuner_example_uses_predefined_names():
    from iohblade.benchmarks.kerneltuner import kerneltuner

    source = Path(kerneltuner.__file__).read_text()
    example = next(c for c in CODE.findall(source) if "(OptAlg)" in c)
    problem = SimpleNamespace(
        imports="import numpy as np",
        predefined_names=kerneltuner.Kerneltuner.predefined_names,
    )
    assert ProblemStaticCheck("ruff")(example) is not None  # OptAlg undefined
    assert ProblemStaticCheck("ruff", predefined_names(problem))(example) is None


# endregion


# region method
def test_static_check_is_on_by_default(llm):
    assert LLaMEA(llm, budget=5).kwargs["static_check"] == "ruff"
    assert LLaMEA(llm, budget=5, static_check=None).kwargs["static_check"] is None
    method = LLaMEA(llm, budget=5, static_check="basic", static_check_repairs=0)
    assert method.kwargs["static_check"] == "basic"
    assert method.get_config()["config"]["static_check"] == "basic"


@pytest.mark.parametrize("setting", ["ruff", "basic", None])
def test_call_passes_a_problem_aware_checker(llm, monkeypatch, setting):
    seen = {}

    def fake_run(self):
        seen["checker"] = self.static_checker
        return "best"

    monkeypatch.setattr("llamea.llamea.LLaMEA.run", fake_run)
    method = LLaMEA(llm, budget=5, static_check=setting)
    assert method(_problem(names=("OptAlg",))) == "best"
    if setting is None:
        assert seen["checker"] is None
    else:
        assert isinstance(seen["checker"], ProblemStaticCheck)
        assert seen["checker"].mode == setting
        assert {"np", "OptAlg"} <= seen["checker"].names
    assert method.kwargs["static_check"] == setting  # config stays readable


def test_repair_runs_through_blades_llm(monkeypatch):
    """A candidate with an undefined name is repaired before evaluation."""
    responses = iter([UNDEFINED, GOOD])
    llm = Dummy_LLM()
    monkeypatch.setattr(llm, "query", lambda *a, **k: next(responses))
    evaluated = []

    class Problem:
        name = "p"
        task_prompt = "TASK"
        example_prompt = "EXAMPLE"
        format_prompt = "FORMAT"
        minimisation = False
        imports = "import numpy as np\n"
        predefined_names = ()

        def get_config(self):
            return {"tags": []}

        def __call__(self, solution, logger=None):
            evaluated.append(solution.code)
            solution.set_scores(1.0, "ok")
            return solution

    method = LLaMEA(llm, budget=1, n_parents=1, n_offspring=1)
    best = method(Problem())
    assert len(evaluated) == 1 and "class Good" in evaluated[0]
    assert best.metadata["static_check"] == {
        "repairs": 1,
        "failures": 1,
        "passed": True,
    }


def test_yaml_accepts_static_check_settings():
    data = {
        "experiment": {"output_dir": "results/x", "runs": 1, "budget": 7},
        "llms": {"a": {"provider": "dummy", "model": "m-a"}},
        "problems": [{"type": "circle_packing", "name": "circles"}],
        "methods": [
            {"type": "llamea", "llm": "a", "name": "on"},
            {
                "type": "llamea",
                "llm": "a",
                "name": "off",
                "params": {"static_check": None},
            },
            {
                "type": "llamea",
                "llm": "a",
                "name": "basic",
                "params": {"static_check": "basic", "static_check_repairs": 1},
            },
        ],
    }
    plan = load_plan(data, env={})
    settings = {m.name: m.kwargs["static_check"] for m in plan.methods}
    assert settings == {"on": "ruff", "off": None, "basic": "basic"}


# endregion
