"""The Trackio loggers, with a mock trackio (an optional dependency).

Runs of an experiment, their names and logged fitness are tested in
test_experiment_runtime.py."""

import json
import os
from typing import Any
from unittest.mock import MagicMock

import pytest

import iohblade.loggers.trackio as trackio_logger
from iohblade.llm import LLM
from iohblade.loggers.trackio import TrackioExperimentLogger, TrackioRunLogger
from iohblade.method import Method
from iohblade.problem import Problem
from iohblade.solution import Solution


@pytest.fixture
def mock_trackio(monkeypatch):
    mock = MagicMock()
    monkeypatch.setattr(trackio_logger, "trackio", mock)
    return mock


def test_experiment_logger_add_run_logs_only_to_files(tmp_path, mock_trackio):
    class DummyMethod(Method):
        def __call__(self, problem):
            pass

        def to_dict(self):
            return {}

        def get_config(self) -> dict[str, Any]:
            return {}

    class DummyProblem(Problem):
        def evaluate(self, s):
            return s

        def test(self, s):
            return s

        def to_dict(self):
            return {}

        def get_config(self) -> dict[str, Any]:
            return {}

    class DummyLLM(LLM):
        def _query(self, *args, **kwargs):
            return ""

        def get_config(self) -> list[dict[str, Any]]:
            return [{}]

    solution = Solution(name="sol")
    solution.set_scores(99.0)
    logger = TrackioExperimentLogger(name=str(tmp_path / "exp"))
    logger.add_run(
        DummyMethod(None, budget=10, name="MyMethod"),
        DummyProblem(name="MyProblem"),
        DummyLLM(api_key="", model="gpt"),
        solution,
        log_dir="fake",
        seed=42,
    )

    mock_trackio.log.assert_not_called()
    mock_trackio.finish.assert_not_called()
    assert os.path.isfile(os.path.join(logger.dirname, "experimentlog.jsonl"))


def test_run_logger_log_conversation(tmp_path, mock_trackio):
    run_logger = TrackioRunLogger(
        name="test_run",
        root_dir=str(tmp_path),
        budget=5,
        project="proj",
        method_name="m",
        problem_name="p",
        seed=0,
    )
    run_logger.log_conversation("user", "Hello Trackio", cost=1.0, tokens=5)

    mock_trackio.init.assert_called_once_with(project="proj", name="test_run")
    # Logged through the run object returned by trackio.init (not the
    # module-level trackio.log, which only knows the calling thread's run).
    mock_trackio.init.return_value.log.assert_called()
    mock_trackio.log.assert_not_called()
    with open(os.path.join(run_logger.dirname, "conversationlog.jsonl")) as f:
        lines = [json.loads(line) for line in f]
    assert any(d.get("content") == "Hello Trackio" for d in lines)
