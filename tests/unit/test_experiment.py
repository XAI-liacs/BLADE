import json
import os
import sys
from pathlib import Path
from typing import Any

import pytest

from iohblade.experiment import Experiment, MA_BBOB_Experiment
from iohblade.llm import LLM
from iohblade.loggers import ExperimentLogger
from iohblade.method import Method
from iohblade.problem import Problem
from iohblade.solution import Solution
from iohblade.utils import HarnessError


class EvalProblem(Problem):
    def get_prompt(self):
        return "Problem prompt"

    def evaluate(self, s):
        print("eval out")
        print("eval err", file=sys.stderr)
        return s

    def test(self, s):
        return s

    def to_dict(self):
        return {}

    def _ensure_env(self):
        import tempfile

        if self._env_path is None:
            self._env_path = Path(tempfile.mkdtemp())
            self._python_bin = Path(sys.executable)

    def get_config(self) -> dict[str, Any]:
        return {}


class DummyLLM(LLM):
    def __init__(self, name="l"):
        super().__init__("", name)

    def _query(self, s):
        return "res"

    def get_config(self) -> list[dict[str, Any]]:
        return [{}]


class EvalMethod(Method):
    """Prints, then evaluates one solution (in the evaluation subprocess)."""

    def __call__(self, problem):
        print("method out")
        print("method err", file=sys.stderr)
        return problem(Solution())

    def to_dict(self):
        return {}

    def get_config(self) -> dict[str, Any]:
        return {}


class FailingMethod(EvalMethod):
    def __call__(self, problem):
        raise ValueError("I am not feeling like running today.")


def _assert_configuration_logged(run_dir):
    """method.json, llm.json and problem.json are written, with hashes."""
    for name in ("method.json", "problem.json"):
        with open(os.path.join(run_dir, name)) as f:
            assert json.load(f).get("hash") is not None, name
    with open(os.path.join(run_dir, "llm.json")) as f:
        assert all(entry.get("hash") is not None for entry in json.load(f))


def test_ma_bbob_experiment_init(tmp_path):
    exp = MA_BBOB_Experiment(
        [EvalMethod(DummyLLM(), 10, name="m1")],
        runs=2,
        budget=50,
        dims=[2, 3],
        budget_factor=1000,
        exp_logger=ExperimentLogger(str(tmp_path / "mabbob_experiment")),
    )
    assert len(exp.problems) == 1  # Just one MA_BBOB instance
    assert exp.runs == 2
    assert exp.budget == 50


def test_experiment_logs_output_and_configuration(tmp_path):
    """Output of the method and of the evaluation subprocess goes to the run's
    stdout.log / stderr.log, next to the hashed configuration."""
    exp = Experiment(
        methods=[EvalMethod(DummyLLM(), 1, name="m")],
        problems=[EvalProblem(name="p")],
        log_stdout=True,
        runs=1,
        exp_logger=ExperimentLogger(str(tmp_path / "exp")),
    )
    exp()
    run_dir = os.path.join(exp.exp_logger.dirname, "run-m-l-p-0")
    with open(os.path.join(run_dir, "stdout.log")) as f:
        out = f.read()
    assert "method out" in out and "eval out" in out
    with open(os.path.join(run_dir, "stderr.log")) as f:
        err = f.read()
    assert "method err" in err and "eval err" in err
    _assert_configuration_logged(run_dir)


def test_experiment_logs_configuration_of_a_failed_run(tmp_path):
    exp = Experiment(
        methods=[FailingMethod(DummyLLM(), 1, name="m")],
        problems=[EvalProblem(name="p")],
        runs=1,
        exp_logger=ExperimentLogger(str(tmp_path / "exp")),
    )
    with pytest.raises(
        RuntimeError, match="ValueError: I am not feeling like running today."
    ):
        exp()
    _assert_configuration_logged(os.path.join(exp.exp_logger.dirname, "run-m-l-p-0"))


@pytest.mark.parametrize(
    "error",
    [
        ValueError("screener failed to load"),
        # BaseException subclass raised by Problem's harness-error check.
        HarnessError("screener failed to load"),
    ],
)
def test_failed_run_is_recorded_and_others_continue(tmp_path, error):
    """A run that raises must not stop the other runs from being recorded."""

    class NoEnvProblem(Problem):
        def _ensure_env(self):
            pass

        def cleanup(self):
            pass

        def get_prompt(self):
            return "Problem prompt"

        def evaluate(self, s):
            return s

        def test(self, s):
            return s

        def to_dict(self):
            return {}

        def get_config(self) -> dict[str, Any]:
            return {}

    class OkMethod(Method):
        def __call__(self, problem):
            sol = Solution(name="ok")
            sol.set_scores(1.0)
            return sol

        def to_dict(self):
            return {}

        def get_config(self) -> dict[str, Any]:
            return {}

    class BrokenMethod(OkMethod):
        def __call__(self, problem):
            raise error

    llm = DummyLLM("l")
    exp = Experiment(
        methods=[BrokenMethod(llm, 1, name="broken"), OkMethod(llm, 1, name="ok")],
        problems=[NoEnvProblem(name="p")],
        runs=2,
        n_jobs=2,
        show_stdout=True,
        exp_logger=ExperimentLogger(str(tmp_path / "exp")),
    )
    with pytest.raises(RuntimeError, match="2 of 4 runs failed"):
        exp()

    root = exp.exp_logger.dirname
    with open(os.path.join(root, "progress.json")) as f:
        runs = {(r["method_name"], r["seed"]): r for r in json.load(f)["runs"]}
    for seed in (0, 1):
        ok, broken = runs[("ok", seed)], runs[("broken", seed)]
        assert ok["end_time"] is not None and "error" not in ok
        # Failed runs stay pending, so a rerun retries them.
        assert broken["end_time"] is None
        assert f"{type(error).__name__}: screener failed to load" in broken["error"]
        with open(os.path.join(root, broken["log_dir"], "error.txt")) as f:
            trace = f.read()
        assert "Traceback" in trace and "screener failed to load" in trace
    with open(os.path.join(root, "experimentlog.jsonl")) as f:
        assert len(f.readlines()) == 2  # only the successful runs
    llm_name = exp.exp_logger._get_clean_llm_model_name(llm)
    assert exp.exp_logger.is_run_pending(
        BrokenMethod(llm, 1, name="broken"), llm_name, NoEnvProblem(name="p"), 0
    )
