import json
import os
import subprocess
import sys
from typing import Any
from unittest.mock import MagicMock, patch

import mlflow
import pytest

from iohblade.llm import LLM
from iohblade.loggers.mlflow import MLFlowExperimentLogger, MLFlowRunLogger
from iohblade.method import Method
from iohblade.problem import Problem
from iohblade.solution import Solution


@pytest.fixture
def mock_mlflow():
    """
    Fixture that patches common mlflow calls for the duration of a test.
    Yields a dict of the mocks for easy inspection.
    """
    with (
        patch("mlflow.set_tracking_uri") as mock_set_uri,
        patch("mlflow.create_experiment") as mock_create_experiment,
        patch("mlflow.get_experiment_by_name") as mock_get_experiment_by_name,
        patch("mlflow.start_run") as mock_start_run,
        patch("mlflow.end_run") as mock_end_run,
        patch("mlflow.log_param") as mock_log_param,
        patch("mlflow.log_metric") as mock_log_metric,
        patch("mlflow.log_text") as mock_log_text,
    ):
        # Provide default behaviors for the experiment calls
        mock_create_experiment.return_value = "12345"  # some fake experiment_id
        fake_experiment = MagicMock()
        fake_experiment.experiment_id = "12345"
        mock_get_experiment_by_name.return_value = fake_experiment

        yield {
            "set_uri": mock_set_uri,
            "create_experiment": mock_create_experiment,
            "get_experiment_by_name": mock_get_experiment_by_name,
            "start_run": mock_start_run,
            "end_run": mock_end_run,
            "log_param": mock_log_param,
            "log_metric": mock_log_metric,
            "log_text": mock_log_text,
        }


@pytest.fixture
def tracking_uri(tmp_path, monkeypatch):
    """A real, local MLflow tracking store (sqlite) for the test.

    The experiment logger talks to MLflow through ``MlflowClient`` with
    explicit run ids, so it is tested against a real store instead of
    mocks of the fluent API. (MLflow 3 refuses the plain file store.)
    """
    monkeypatch.setenv("MLFLOW_DISABLE_AGENT_HINT", "1")
    monkeypatch.chdir(tmp_path)  # default artifact location: ./mlruns
    previous = mlflow.get_tracking_uri()
    yield f"sqlite:///{tmp_path / 'mlflow.db'}"
    mlflow.set_tracking_uri(previous)


@pytest.fixture
def mock_experiment_logger(tmp_path, tracking_uri):
    """
    Create a MLFlowExperimentLogger object, pointing to a temp path
    (for file-based logs) and a temporary sqlite tracking store.
    """
    name = str(tmp_path / "my_experiment")
    logger = MLFlowExperimentLogger(
        name=name, read=False, mlflow_tracking_uri=tracking_uri
    )
    return logger


class DummyMethod(Method):
    def __call__(self, problem):
        pass

    def to_dict(self):
        return {"type": "DummyMethod"}

    def get_config(self) -> dict[str, Any]:
        return {}


class DummyProblem(Problem):
    def get_prompt(self):
        return "prompt"

    def evaluate(self, s):
        return s

    def test(self, s):
        return s

    def to_dict(self):
        return {"type": "DummyProblem"}

    def get_config(self) -> dict[str, Any]:
        return {}


class DummyLLM(LLM):
    def _query(self, s):
        return "dummy response"

    def to_dict(self):
        return {"model": "dummy_LLM"}

    def get_config(self) -> list[dict[str, Any]]:
        return [{}]


@pytest.fixture
def mock_run_logger(tmp_path):
    """
    Create a MLFlowRunLogger for testing the run-level logic.
    """
    logger = MLFlowRunLogger(name="test_run", root_dir=str(tmp_path), budget=5)
    return logger


def test_experiment_logger_init(mock_experiment_logger, tracking_uri):
    """
    On init, it should set the tracking URI and create (or get) an experiment.
    """
    assert mlflow.get_tracking_uri() == tracking_uri
    experiment = mock_experiment_logger.client.get_experiment(
        mock_experiment_logger.experiment_id
    )
    assert experiment.name == mock_experiment_logger.dirname

    # A second logger for the same experiment name reuses the experiment.
    again = MLFlowExperimentLogger(
        name=mock_experiment_logger.dirname, mlflow_tracking_uri=tracking_uri
    )
    assert again.experiment_id == mock_experiment_logger.experiment_id

    # Also check that parent constructor made a directory for file logging:
    assert os.path.exists(mock_experiment_logger.dirname)


def test_experiment_logger_add_run(mock_experiment_logger):
    """
    add_run() is normally called at the end of a run.
    If no run is open, it creates one.
    Then it logs params, metric, an artifact, terminates the run,
    and calls super().add_run(...) for file-based logging.
    """
    method = DummyMethod(None, budget=10, name="myMethod")
    problem = DummyProblem(name="myProblem")
    llm = DummyLLM("fake_key", "dummy_model")
    solution = Solution(name="some_solution")
    solution.set_scores(99.0)

    # Check initial state
    assert not mock_experiment_logger._mlflow_run_active

    # Call add_run
    mock_experiment_logger.add_run(
        method=method,
        problem=problem,
        llm=llm,
        solution=solution,
        log_dir="fake_log_dir",
        seed=42,
    )

    client = mock_experiment_logger.client
    (run,) = client.search_runs([mock_experiment_logger.experiment_id])
    assert run.data.params == {
        "method_name": "myMethod",
        "problem_name": "myProblem",
        "llm_name": "dummy_model",
        "seed": "42",
    }
    # final_fitness as a metric
    assert run.data.metrics["final_fitness"] == 99.0
    artifacts = {a.path for a in client.list_artifacts(run.info.run_id)}
    assert "final_run_object.json" in artifacts
    # the run is terminated
    assert run.info.status == "FINISHED"
    assert not mock_experiment_logger._mlflow_run_active

    # Check file-based logs
    exp_log_path = os.path.join(mock_experiment_logger.dirname, "experimentlog.jsonl")
    assert os.path.isfile(
        exp_log_path
    ), "super().add_run should write to experimentlog.jsonl"
    with open(exp_log_path, "r") as f:
        content = f.read()
    assert "myMethod" in content
    assert "myProblem" in content


def test_open_run_gives_the_run_logger_its_own_run(mock_experiment_logger):
    """open_run() creates an MLflow run (not a fluent active run) and hands
    its id to the run logger, which logs to that run."""
    assert not mock_experiment_logger._mlflow_run_active
    dm = DummyMethod(DummyLLM("", "dummy_model"), budget=10, name="MyMethod")
    run_logger = mock_experiment_logger.open_run(dm, DummyProblem(name="P"), 5)
    assert mock_experiment_logger._mlflow_run_active
    assert isinstance(run_logger, MLFlowRunLogger)
    assert run_logger.run_id == mock_experiment_logger._current_run_id
    run = mock_experiment_logger.client.get_run(run_logger.run_id)
    assert run.info.status == "RUNNING"
    assert run.info.run_name == "MyMethod-dummy_model-P-0"
    # A second run can be opened while the first one is still open.
    second = mock_experiment_logger.open_run(dm, DummyProblem(name="P"), 5, seed=1)
    assert second.run_id != run_logger.run_id

    sol = Solution(name="sol", code="print(1)")
    sol.set_scores(2.5)
    run_logger.log_individual(sol)
    run_logger.log_code(sol)
    run_logger.log_conversation("user", "hi")

    client = mock_experiment_logger.client
    assert client.get_run(run_logger.run_id).data.metrics["fitness"] == 2.5
    artifacts = {a.path for a in client.list_artifacts(run_logger.run_id)}
    assert {f"solution_{sol.id}.json", f"code_{sol.id}.py", "conversation_0.json"} <= (
        artifacts
    )
    assert mlflow.active_run() is None


def test_run_logger_without_run_id_uses_the_active_run(mock_run_logger, mock_mlflow):
    """Without a run id, the run logger logs through mlflow's fluent API, and
    always to its files as well."""
    sol = Solution(name="code_sol", code="print('Hello from MLflow')")
    sol.set_scores(3.14)
    mock_run_logger.log_individual(sol)
    mock_mlflow["log_metric"].assert_called_once_with("fitness", 3.14)
    mock_mlflow["log_text"].assert_called_once()

    mock_mlflow["log_text"].reset_mock()
    mock_run_logger.log_code(sol)
    args, kwargs = mock_mlflow["log_text"].call_args
    assert "Hello from MLflow" in args[0]
    assert kwargs["artifact_file"] == f"code_{sol.id}.py"

    mock_mlflow["log_text"].reset_mock()
    mock_run_logger.log_conversation("user", "Hello MLFlow", cost=1.23, tokens=5)
    args, kwargs = mock_mlflow["log_text"].call_args
    assert "Hello MLFlow" in args[0] and "conversation" in kwargs["artifact_file"]

    root = mock_run_logger.dirname
    with open(os.path.join(root, "log.jsonl")) as f:
        assert "code_sol" in f.read()
    assert any(
        "code_sol" in f and f.endswith(".py") for f in os.listdir(f"{root}/code")
    )
    with open(os.path.join(root, "conversationlog.jsonl")) as f:
        lines = [json.loads(line) for line in f]
    assert any(d["content"] == "Hello MLFlow" and d["tokens"] == 5 for d in lines)


def _env_after_import(env):
    code = "import iohblade, os; print(os.environ.get('MLFLOW_DISABLE_AGENT_HINT'))"
    out = subprocess.run(
        [sys.executable, "-c", code], env=env, capture_output=True, text=True
    )
    assert out.returncode == 0, out.stderr
    return out.stdout.strip()


def test_import_silences_the_mlflow_agent_hint_unless_set():
    env = {k: v for k, v in os.environ.items() if k != "MLFLOW_DISABLE_AGENT_HINT"}
    assert _env_after_import(env) == "1"
    assert _env_after_import(dict(env, MLFLOW_DISABLE_AGENT_HINT="0")) == "0"
