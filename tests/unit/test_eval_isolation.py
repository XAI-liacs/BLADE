"""The evaluation subprocess: a minimal environment and its own folder."""

import os
import sys
import tempfile
from pathlib import Path
from typing import Any

from iohblade.misc.prepare_namespace import code_namespace, run_as_module
from iohblade.problem import Problem, _eval_environment
from iohblade.solution import Solution


class ProbeProblem(Problem):
    """Reports what the evaluation subprocess sees."""

    def get_prompt(self):
        return "prompt"

    def evaluate(self, s):
        with open("written.txt", "w") as f:  # a relative path
            f.write("x")
        s.add_metadata("cwd", os.getcwd())
        s.add_metadata("secret", os.environ.get("BLADE_TEST_API_KEY"))
        s.add_metadata("passed", os.environ.get("BLADE_TEST_PASSED"))
        s.add_metadata("has_path", "PATH" in os.environ)
        s.set_scores(1.0)
        return s

    def test(self, s):
        return s

    def to_dict(self):
        return {}

    def _ensure_env(self):
        if self._env_path is None:
            self._env_path = Path(tempfile.mkdtemp())
            self._python_bin = Path(sys.executable)

    def get_config(self) -> dict[str, Any]:
        return {}


def test_eval_environment_leaves_out_secrets():
    environ = {
        "PATH": "/bin",
        "OPENAI_API_KEY": "sk-secret",
        "HF_TOKEN": "hf-secret",
        "CUDA_VISIBLE_DEVICES": "0",
        "OMP_NUM_THREADS": "1",
        "LC_ALL": "C",
        "MY_SETTING": "1",
    }
    env = _eval_environment(ProbeProblem(name="p"), environ)
    assert "OPENAI_API_KEY" not in env and "HF_TOKEN" not in env
    assert "MY_SETTING" not in env
    for name in ("PATH", "CUDA_VISIBLE_DEVICES", "OMP_NUM_THREADS", "LC_ALL"):
        assert env[name] == environ[name]
    assert "PYTHONPATH" in env

    problem = ProbeProblem(name="p")
    problem.eval_env_passthrough = ("MY_SETTING",)
    assert _eval_environment(problem, environ)["MY_SETTING"] == "1"


def test_generated_code_runs_without_secrets_in_its_own_folder(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("BLADE_TEST_API_KEY", "secret")
    monkeypatch.setenv("BLADE_TEST_PASSED", "yes")
    problem = ProbeProblem(name="p")
    problem.eval_env_passthrough = ("BLADE_TEST_PASSED",)
    s = problem(Solution(code="", name="c"))
    assert s.fitness == 1.0, s.feedback
    assert s.metadata["secret"] is None
    assert s.metadata["passed"] == "yes"
    assert s.metadata["has_path"]
    cwd = s.metadata["cwd"]
    assert Path(cwd).resolve() != tmp_path.resolve()
    assert not (tmp_path / "written.txt").exists()
    assert not os.path.exists(cwd)  # removed after the evaluation


def test_code_namespace_holds_the_problem_imports_and_runs_as_module():
    code = (
        "from math import sqrt\n"
        "def helper(x):\n"
        "    return sqrt(x)\n"
        "class Algo:\n"
        "    def __call__(self):\n"
        "        return helper(np.float64(4.0)), ioh_like\n"
    )
    namespace = code_namespace(code, ["numpy"], "import numpy as np\nioh_like = 'ok'\n")
    assert "np" in namespace and "sqrt" in namespace
    local = run_as_module(code, namespace)
    assert local["Algo"]()() == (2.0, "ok")
