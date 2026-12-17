import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest

from iohblade.experiment import Experiment, MA_BBOB_Experiment
from iohblade.llm import LLM
from iohblade.loggers import ExperimentLogger
from iohblade.method import Method
from iohblade.problem import Problem
from iohblade.solution import Solution
from iohblade.utils import HarnessError


@pytest.fixture
def cleanup_tmp_dir():
    # Creates a temporary directory for tests, yields its name, then cleans up
    dirname = "test_results"
    if not os.path.exists(dirname):
        os.mkdir(dirname)
    yield dirname
    # Cleanup
    if os.path.exists(dirname):
        shutil.rmtree(dirname)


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


def test_ma_bbob_experiment_init(cleanup_tmp_dir):
    class DummyMethod(Method):
        def __call__(self, problem):
            pass

        def to_dict(self):
            return {}

        def get_config(self) -> dict[str, Any]:
            return {}

    class DummyLLM(LLM):
        def _query(self, s):
            return "res"

        def get_config(self) -> list[dict[str, Any]]:
            return [{}]

    llm = DummyLLM(api_key="", model="")
    methods = [DummyMethod(llm, 10, name="m1")]

    exp = MA_BBOB_Experiment(
        methods,
        runs=2,
        budget=50,
        dims=[2, 3],
        budget_factor=1000,
        exp_logger=ExperimentLogger(os.path.join(cleanup_tmp_dir, "mabbob_experiment")),
    )
    assert len(exp.problems) == 1  # Just one MA_BBOB instance
    assert exp.runs == 2
    assert exp.budget == 50


def test_experiment_run(cleanup_tmp_dir):
    class DummyExp(Experiment):
        def __call__(self):
            self.exp_logger.add_run(
                self.methods[0],
                self.problems[0],
                self.methods[0].llm,
                MagicMock(),
                log_dir="test",
                seed=0,
            )

    class DummyMethod(Method):
        def __call__(self, problem):
            pass

        def to_dict(self):
            return {}

        def get_config(self) -> dict[str, Any]:
            return {}

    class DummyProblem(Problem):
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

    class DummyLLM(LLM):
        def _query(self, session_messages):
            return "response"

        def get_config(self) -> list[dict[str, Any]]:
            return [{}]

    l = DummyLLM("", "")
    m = DummyMethod(l, 5, name="DMethod")
    p = DummyProblem()

    exp = DummyExp(
        methods=[m],
        problems=[p],
        exp_logger=ExperimentLogger(os.path.join(cleanup_tmp_dir, "mabbob_experiment")),
    )
    exp()  # call
    # Check something about the exp_logger, or just ensure it doesn't crash


def test_experiment_log_stdout(cleanup_tmp_dir):
    class DummyMethod(Method):
        def __call__(self, problem):
            print("out")
            print("err", file=sys.stderr)
            return Solution()

        def to_dict(self):
            return {}

        def get_config(self) -> dict[str, Any]:
            return {}

    class DummyProblem(Problem):
        def get_prompt(self):
            return "Problem prompt"

        def evaluate(self, s):
            return s

        def test(self, s):
            return s

        def to_dict(self):
            return {}

        def _ensure_env(self):
            return None

        def get_config(self) -> dict[str, Any]:
            return {}

    class DummyLLM(LLM):
        def __init__(self, name, base_url):
            super().__init__("", name, base_url)

        def _query(self, s):
            return "res"

        def get_config(self) -> list[dict[str, Any]]:
            return [{}]

    llm = DummyLLM("llm:dummy/mad", "")
    method = DummyMethod(llm, 1, name="m")
    problem = DummyProblem(name="p")
    exp = Experiment(
        methods=[method],
        problems=[problem],
        log_stdout=True,
        exp_logger=ExperimentLogger(os.path.join(cleanup_tmp_dir, "exp")),
    )
    exp()
    run_dir = os.path.join(exp.exp_logger.dirname, "run-m-llm-dummy-mad-p-0")
    with open(os.path.join(run_dir, "stdout.log")) as f:
        assert "out" in f.read()
    with open(os.path.join(run_dir, "stderr.log")) as f:
        assert "err" in f.read()


def test_experiment_logs_problem_eval_stdout(cleanup_tmp_dir):
    class EvalMethod(Method):
        def __call__(self, problem):
            sol = Solution()
            return problem(sol)

        def to_dict(self):
            return {}

        def get_config(self) -> dict[str, Any]:
            return {}

    class DummyLLM(LLM):
        def __init__(self, name, base_url):
            super().__init__("", name, base_url)

        def _query(self, s):
            return "res"

        def get_config(self) -> list[dict[str, Any]]:
            return [{}]

    llm = DummyLLM("l", "")
    method = EvalMethod(llm, 1, name="m")
    problem = EvalProblem(name="p")
    exp = Experiment(
        methods=[method],
        problems=[problem],
        log_stdout=True,
        runs=1,
        exp_logger=ExperimentLogger(os.path.join(cleanup_tmp_dir, "exp_eval")),
    )
    exp()
    run_dir = os.path.join(exp.exp_logger.dirname, "run-m-l-p-0")
    with open(os.path.join(run_dir, "stdout.log")) as f:
        assert "eval out" in f.read()
    with open(os.path.join(run_dir, "stderr.log")) as f:
        assert "eval err" in f.read()


def test_experiment_logs_configuration(cleanup_tmp_dir):
    class EvalMethod(Method):
        def __call__(self, problem):
            sol = Solution()
            return problem(sol)

        def to_dict(self):
            return {}

        def get_config(self) -> dict[str, Any]:
            return {}

    class DummyLLM(LLM):
        def __init__(self, name, base_url):
            super().__init__("", name, base_url)

        def _query(self, s):
            return "res"

        def get_config(self) -> list[dict[str, Any]]:
            return [{}]

    llm = DummyLLM("l", "")
    method = EvalMethod(llm, 1, name="m")
    problem = EvalProblem(name="p")
    exp = Experiment(
        methods=[method],
        problems=[problem],
        log_stdout=True,
        runs=1,
        exp_logger=ExperimentLogger(os.path.join(cleanup_tmp_dir, "exp_eval")),
    )
    exp()
    path = os.path.join(cleanup_tmp_dir, "exp_eval", "run-m-l-p-0")

    assert os.path.exists(os.path.join(path, "method.json"))
    assert os.path.exists(os.path.join(path, "llm.json"))
    assert os.path.exists(os.path.join(path, "problem.json"))

    ## Check ids are genenrated:
    with open(os.path.join(path, "method.json")) as f:
        data = json.load(f)
        assert (
            data.get("hash") is not None
        ), "method.json wasn't hashed, set it's 'id' as Experiment._get_hash(method.get_config)."
    with open(os.path.join(path, "llm.json")) as f:
        data = json.load(f)
        for llm_instance in data:
            assert (
                llm_instance.get("hash") is not None
            ), "llm.json wasn't hashed, set it's 'id' as Experiment._get_hash(llm.get_config)."
    with open(os.path.join(path, "problem.json")) as f:
        data = json.load(f)
        assert (
            data.get("hash") is not None
        ), "problem.json wasn't hashed, set it's 'id' as Experiment._get_hash(problem.get_config)."

def test_experiment_logs_configuration_on_failer_run(cleanup_tmp_dir):
    class EvalMethod(Method):
        def __call__(self, problem):
            sol = Solution()
            raise ValueError("I am not feeling like running today.")

        def to_dict(self):
            return {}

        def get_config(self) -> dict[str, Any]:
            return {}

    class DummyLLM(LLM):
        def __init__(self, name, base_url):
            super().__init__("", name, base_url)

        def _query(self, s):
            return "res"

        def get_config(self) -> list[dict[str, Any]]:
            return [{}]

    llm = DummyLLM("l", "")
    method = EvalMethod(llm, 1, name="m")
    problem = EvalProblem(name="p")
    exp = Experiment(
        methods=[method],
        problems=[problem],
        log_stdout=True,
        runs=1,
        exp_logger=ExperimentLogger(os.path.join(cleanup_tmp_dir, "exp_eval")),
    )
    with pytest.raises(
        RuntimeError,
        match="ValueError: I am not feeling like running today."
    ):
        exp()
    path = os.path.join(cleanup_tmp_dir, "exp_eval", "run-m-l-p-0")

    assert os.path.exists(os.path.join(path, "method.json"))
    assert os.path.exists(os.path.join(path, "llm.json"))
    assert os.path.exists(os.path.join(path, "problem.json"))

    ## Check ids are genenrated:
    with open(os.path.join(path, "method.json")) as f:
        data = json.load(f)
        assert (
            data.get("hash") is not None
        ), "method.json wasn't hashed, set it's 'id' as Experiment._get_hash(method.get_config)."
    with open(os.path.join(path, "llm.json")) as f:
        data = json.load(f)
        for llm_instance in data:
            assert (
                llm_instance.get("hash") is not None
            ), "llm.json wasn't hashed, set it's 'id' as Experiment._get_hash(llm.get_config)."
    with open(os.path.join(path, "problem.json")) as f:
        data = json.load(f)
        assert (
            data.get("hash") is not None
        ), "problem.json wasn't hashed, set it's 'id' as Experiment._get_hash(problem.get_config)."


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

    class DummyLLM(LLM):
        def __init__(self, name):
            super().__init__("", name)

        def _query(self, s):
            return "res"

        def get_config(self) -> list[dict[str, Any]]:
            return [{}]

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
