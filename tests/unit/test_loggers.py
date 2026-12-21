import json
import math
import os
import uuid
from typing import Any

import jsonlines
import pytest

from iohblade.fitness import Fitness
from iohblade.llm import LLM
from iohblade.loggers import ExperimentLogger, RunLogger
from iohblade.method import Method
from iohblade.problem import Problem
from iohblade.solution import Solution


class DummyMethod(Method):
    def __call__(self, problem):
        pass

    def to_dict(self):
        return {}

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
        return {}

    def get_config(self) -> dict[str, Any]:
        return {}


class DummyLLM(LLM):
    def _query(self, s):
        return "res"

    def get_config(self) -> list[dict[str, Any]]:
        return [{}]


def _write_log(directory, rows):
    with jsonlines.open(os.path.join(directory, "experimentlog.jsonl"), "a") as f:
        f.write_all(rows)


def test_experiment_logger_add_run_and_get_data(tmp_path):
    exp_logger = ExperimentLogger(name=str(tmp_path / "my_experiment"))
    method = DummyMethod(None, 100, name="dummy_method")
    log_dir = os.path.join(exp_logger.dirname, "run-1")
    exp_logger.add_run(
        method, DummyProblem(), DummyLLM("", ""), Solution(), log_dir=log_dir, seed=42
    )

    with open(os.path.join(exp_logger.dirname, "experimentlog.jsonl")) as f:
        entry = json.loads(f.readline())
    assert entry["method_name"] == "dummy_method"
    assert entry["log_dir"] == "run-1"
    assert entry["seed"] == 42
    df = exp_logger.get_data()
    assert len(df) == 1 and df["method_name"][0] == "dummy_method"


def test_run_logger_logs_individuals_and_output(tmp_path):
    run_logger = RunLogger(name="test_run", root_dir=str(tmp_path), budget=1)
    assert not run_logger.budget_exhausted()
    sol = Solution(name="mo_solution")
    sol.set_scores(Fitness({"f1": 0.5, "f2": 1.5}))
    run_logger.log_individual(sol)
    assert run_logger.budget_exhausted()
    with open(os.path.join(run_logger.dirname, "log.jsonl")) as f:
        entry = json.loads(f.readline())
    assert entry["name"] == "mo_solution"
    assert entry["fitness"] == {"f1": 0.5, "f2": 1.5}  # valid JSON

    run_logger.log_output("stdout text", "stderr text")
    with open(os.path.join(run_logger.dirname, "stdout.log")) as f:
        assert "stdout text" in f.read()
    with open(os.path.join(run_logger.dirname, "stderr.log")) as f:
        assert "stderr text" in f.read()


def test_read_multiple_log_dirs(tmp_path):
    """Reading several experiment folders combines their runs; methods and
    problems are deduplicated."""
    dirs = []
    for i, rows in enumerate(
        [
            [("methodA", "problemX"), ("methodB", "problemY")],
            [("methodC", "problemX"), ("methodA", "problemZ")],
        ]
    ):
        exp_logger = ExperimentLogger(name=str(tmp_path / f"multi_dir{i}"))
        run_logger = RunLogger(name=f"run{i}", root_dir=exp_logger.dirname)
        run_logger.log_individual(Solution(name="s").set_scores(1.0, feedback="ok"))
        log_dir = os.path.relpath(run_logger.dirname, exp_logger.dirname)
        _write_log(
            exp_logger.dirname,
            [
                {"method_name": m, "problem_name": p, "log_dir": log_dir, "seed": i}
                for m, p in rows
            ],
        )
        dirs.append(exp_logger.dirname)

    reader = ExperimentLogger(name=dirs[0], read=True)
    reader.add_read_dir(dirs[1])
    assert len(reader.get_data()) == 4
    assert len(reader.get_problem_data("problemX")) == 2
    methods, problems = reader.get_methods_problems()
    assert set(methods) == {"methodA", "methodB", "methodC"}
    assert set(problems) == {"problemX", "problemY", "problemZ"}


def test_start_progress_restart_and_mismatch(tmp_path):
    m1, m2 = DummyMethod(None, 1, name="m1"), DummyMethod(None, 1, name="m2")
    p = DummyProblem(name="p")
    logger_dir = str(tmp_path / "exp")

    def start(method):
        ExperimentLogger(name=logger_dir).start_progress(
            uuid.uuid4().hex, 1, methods=[method], problems=[p], seeds=[0], budget=1
        )

    start(m1)
    logger = ExperimentLogger(name=logger_dir)  # restart, same configuration
    logger.start_progress(
        uuid.uuid4().hex, 1, methods=[m1], problems=[p], seeds=[0], budget=1
    )
    assert logger.is_run_pending(m1, "llm-unknown", p, 0)
    with pytest.raises(ValueError):
        start(m2)


def test_open_run_create_and_restart(tmp_path):
    """Check that `open_run` correctly creates, restarts, and updates progress."""

    class RecordingProblem(DummyProblem):
        # Keep a reference so we can assert the logger was set.
        def set_logger(self, logger):
            self._logger = logger
            super().set_logger(logger)

    logger = ExperimentLogger(name=str(tmp_path / "exp"))
    m = DummyMethod(None, 1, name="methodX")
    p = RecordingProblem(name="problemY")

    # 1. The first call creates a run directory and a progress entry.
    run1 = logger.open_run(m, p, budget=5, seed=0)
    entry = logger._get_run_entry("methodX", "llm-unknown", "problemY", 0)
    assert entry["evaluations"] == 0
    assert entry["end_time"] is None
    assert os.path.isdir(run1.dirname)
    assert entry["log_dir"] == os.path.relpath(run1.dirname, logger.dirname)
    assert getattr(p, "_logger", None) is run1
    # The callback increments `evaluations`.
    run1.log_individual(Solution(name="sol"))
    assert entry["evaluations"] == 1

    # 2. The same (unfinished) run again resets it in a new directory.
    run2 = logger.open_run(m, p, budget=5, seed=0)
    entry_after = logger._get_run_entry("methodX", "llm-unknown", "problemY", 0)
    assert entry_after["evaluations"] == 0, "Evaluations were not reset"
    assert entry_after["log_dir"] == os.path.relpath(run2.dirname, logger.dirname)
    assert getattr(p, "_logger", None) is run2

    # 3. Another seed gets its own progress entry.
    run3 = logger.open_run(m, p, budget=5, seed=1)
    new_entry = logger._get_run_entry("methodX", "llm-unknown", "problemY", 1)
    assert new_entry is not None and new_entry is not entry_after
    assert os.path.isdir(run3.dirname)


def test_fitness_to_scalar():
    to_scalar = ExperimentLogger._fitness_to_scalar
    assert to_scalar(3.0) == pytest.approx(3.0)
    assert to_scalar({"f1": 1.0, "f2": 3.0}) == pytest.approx(2.0)  # the mean
    assert math.isnan(to_scalar({"f1": float("nan"), "f2": 1.0}))


def test_get_problem_data_adds_fitness_scalar(tmp_path):
    """get_problem_data adds a fitness_scalar column for multi-objective data."""
    exp_dir = str(tmp_path / "mo_exp")
    logger = ExperimentLogger(name=exp_dir)
    run_logger = RunLogger(name="test_mo", root_dir=exp_dir)
    for f1, f2 in [(0.1, 0.9), (0.5, 0.5)]:
        sol = Solution(name="algo")
        sol.set_scores(Fitness({"f1": f1, "f2": f2}))
        run_logger.log_individual(sol)
    rel_log = os.path.relpath(run_logger.dirname, exp_dir)
    _write_log(
        exp_dir,
        [
            {
                "method_name": "dummy",
                "problem_name": "mo_problem",
                "seed": 0,
                "log_dir": rel_log,
            }
        ],
    )

    df = logger.get_problem_data("mo_problem")
    # Mean of (0.1, 0.9) = 0.5; mean of (0.5, 0.5) = 0.5
    assert list(df["fitness_scalar"]) == pytest.approx([0.5, 0.5])
