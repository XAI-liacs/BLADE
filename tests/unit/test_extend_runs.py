"""Extending runs by replaying their logs (``Experiment(extend=True)``)."""

import copy
import json
import multiprocessing
import os
import pickle
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

import iohblade.problem as problem_module
from iohblade.experiment import Experiment
from iohblade.llm import LLM
from iohblade.loggers import ExperimentLogger
from iohblade.method import Method
from iohblade.problem import Problem
from iohblade.replay import REPLAY_WARNING, RunReplay
from iohblade.solution import Solution

LIVE_CALLS: list[str] = []  # prompts that reached the (fake) LLM


class CodeLengthProblem(Problem):
    """Fitness is a deterministic function of the code."""

    def get_prompt(self):
        return "prompt"

    def evaluate(self, s):
        s.set_scores(float(sum(map(ord, s.code)) % 101), feedback="ok")
        s.add_metadata("evaluated", True)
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


class CountingLLM(LLM):
    def __init__(self):
        super().__init__("", "fake-llm")

    def _query(self, session):
        prompt = session[-1]["content"]
        LIVE_CALLS.append(prompt)
        return f"code-{sum(map(ord, prompt)) * 7919 % 100003}"

    def get_config(self) -> list[dict[str, Any]]:
        return [{}]


class TinyEA(Method):
    """(1+1) search with a seeded random choice and an adaptive step size:
    state that a resume would otherwise have to restore."""

    def __call__(self, problem):
        best, step = None, 1.0
        while not problem.logger.budget_exhausted():
            parent = best.code if best else "start"
            r = np.random.randint(100)
            msg = self.llm.query(
                [{"role": "user", "content": f"improve {parent} {r} {step:.3f}"}]
            )
            child = Solution(code=msg, name="c", parent_ids=[best.id] if best else [])
            child = problem(child)
            if best is None or child.fitness > best.fitness:
                best, step = child, step * 1.5
            else:
                step *= 0.9
        return best

    def to_dict(self):
        return {}

    def get_config(self) -> dict[str, Any]:
        return {}


@pytest.fixture(autouse=True)
def inline_evaluation(monkeypatch):
    """Evaluate in this process instead of a spawned process plus a
    subprocess (about 8 s per evaluation). Replay happens in
    ``Problem.__call__`` before that step, so it is tested unchanged;
    evaluation isolation itself is tested in test_problem.py."""

    class InlineProcess:
        def __init__(self, target, args):
            self._target, self._args = target, args

        def start(self):
            self._target(*self._args)

        def is_alive(self):
            return False

        def join(self, timeout=None):
            pass

    def evaluate_inline(problem, conn, solution):
        result = copy.deepcopy(problem).evaluate(copy.deepcopy(solution))
        conn.send({"result": result, "stdout": "", "stderr": ""})

    fake = SimpleNamespace(Process=InlineProcess, Pipe=multiprocessing.Pipe)
    monkeypatch.setattr(problem_module, "multiprocessing", fake)
    monkeypatch.setattr(problem_module, "evaluate_in_subprocess", evaluate_inline)


def _run(root, budget, extend=False):
    LIVE_CALLS.clear()
    exp = Experiment(
        methods=[TinyEA(CountingLLM(), budget, name="tiny")],
        problems=[CodeLengthProblem(name="p")],
        seeds=[3],
        budget=budget,
        show_stdout=True,
        exp_logger=ExperimentLogger(str(root)),
        extend=extend,
    )
    exp()
    entry = exp.exp_logger.progress["runs"][0]
    return exp, entry, os.path.join(str(root), entry["log_dir"])


def _jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def test_extended_run_replays_its_logs_and_matches_a_fresh_run(tmp_path, capsys):
    """TinyEA depends only on the seed and the responses, so the extended run
    equals a run started with the larger budget."""
    root = tmp_path / "exp"
    _, _, run_dir = _run(root, 3)
    before = _jsonl(os.path.join(run_dir, "log.jsonl"))
    assert len(before) == 3 and len(LIVE_CALLS) == 3

    with pytest.warns(UserWarning, match="replays their logged LLM calls"):
        exp, entry, run_dir2 = _run(root, 6, extend=True)

    assert run_dir2 == run_dir  # the same run, in its own folder
    assert len(LIVE_CALLS) == 3  # only the new part asks the LLM
    after = _jsonl(os.path.join(run_dir, "log.jsonl"))
    assert len(after) == 6
    for old, new in zip(before, after):  # the logged part is unchanged
        for key in ("id", "code", "fitness", "feedback", "parent_ids", "metadata"):
            assert old[key] == new[key], key
    ids = {s["id"] for s in after}
    assert all(p in ids for s in after for p in s["parent_ids"])

    calls = _jsonl(os.path.join(run_dir, "conversationlog.jsonl"))
    assert sum(c["role"] == "client" for c in calls) == 6
    archive = os.path.join(run_dir, "before-extend-1")
    assert len(_jsonl(os.path.join(archive, "log.jsonl"))) == 3
    assert len(_jsonl(os.path.join(archive, "experimentlog-entry.jsonl"))) == 1

    # One run in the experiment log and in the progress, now at budget 6.
    assert len(_jsonl(os.path.join(str(root), "experimentlog.jsonl"))) == 1
    assert entry["budget"] == 6 and entry["evaluations"] == 6 and entry["end_time"]
    (ext,) = entry["extensions"]
    assert (ext["from_budget"], ext["to_budget"], ext["finished_before"]) == (3, 6, 1)
    assert ext["replay"]["replayed_evaluations"] == 3
    assert ext["replay"]["replayed_llm_calls"] == 3
    assert ext["replay"]["changed_prompts"] == 0
    assert ext["replay"]["diverged"] is None
    assert REPLAY_WARNING in capsys.readouterr().out  # in the run overview

    _, _, fresh = _run(tmp_path / "fresh", 6)

    def history(d):
        rows = _jsonl(os.path.join(d, "log.jsonl"))
        return [(s["code"], s["fitness"]) for s in rows]

    def prompts(d):
        calls = _jsonl(os.path.join(d, "conversationlog.jsonl"))
        return [c["content"] for c in calls if c["role"] == "client"]

    assert prompts(run_dir) == prompts(fresh)
    assert history(run_dir) == history(fresh)


def test_unfinished_run_continues_from_its_logs(tmp_path):
    root = tmp_path / "exp"
    exp, entry, run_dir = _run(root, 4)
    # Make it look as if the run was stopped after two evaluations.
    for name, keep in (("log.jsonl", 2), ("conversationlog.jsonl", 4)):
        path = os.path.join(run_dir, name)
        lines = open(path).readlines()[:keep]
        open(path, "w").writelines(lines)
    entry["end_time"] = None
    exp.exp_logger._write_progress()
    os.remove(os.path.join(str(root), "experimentlog.jsonl"))

    with pytest.warns(UserWarning):
        _, entry, run_dir2 = _run(root, 4, extend=True)
    assert run_dir2 == run_dir
    assert len(LIVE_CALLS) == 2
    assert len(_jsonl(os.path.join(run_dir, "log.jsonl"))) == 4
    assert entry["extensions"][0]["finished_before"] is False
    assert entry["extensions"][0]["replay"]["replayed_evaluations"] == 2


def test_without_extend_a_finished_run_is_not_continued(tmp_path):
    root = tmp_path / "exp"
    _run(root, 3)
    _, entry, run_dir = _run(root, 6)
    assert LIVE_CALLS == [] and entry["end_time"]
    assert len(_jsonl(os.path.join(run_dir, "log.jsonl"))) == 3


def test_replay_stops_at_code_that_differs_from_the_log(tmp_path):
    root = tmp_path / "exp"
    _, _, run_dir = _run(root, 4)
    # Change the logged code of the second evaluation: the method will
    # evaluate the logged response, which no longer matches it.
    path = os.path.join(run_dir, "log.jsonl")
    rows = _jsonl(path)
    rows[1]["code"] = "something else"
    with open(path, "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)

    with pytest.warns(UserWarning):
        _, entry, _ = _run(root, 6, extend=True)
    replay = entry["extensions"][0]["replay"]
    assert replay["replayed_evaluations"] == 1
    assert "not the next logged one" in replay["diverged"]
    assert len(_jsonl(path)) == 6  # the budget still holds


def test_replay_is_shared_by_copies_and_dropped_when_pickled(tmp_path):
    logger = ExperimentLogger(str(tmp_path / "exp"))
    run_logger = logger._create_run_logger("r", 2, None)
    problem, llm = CodeLengthProblem(name="p"), CountingLLM()
    replay = RunReplay(str(tmp_path), run_logger)
    replay.attach(llm, problem)
    assert copy.deepcopy(problem)._replay is replay
    assert pickle.loads(pickle.dumps(problem))._replay is None
    replay.detach()
    assert getattr(problem, "_replay", None) is None
    assert "_replay" not in problem.__dict__


def test_replay_reaches_the_llms_of_a_multi_llm(tmp_path):
    """ShinkaEvolve queries the LLMs of a Multi_LLM directly; a replayed call
    still draws the LLM, so the random stream matches the logged run."""
    import random

    from iohblade.llm import Multi_LLM

    with open(tmp_path / "conversationlog.jsonl", "w") as f:
        for i in range(3):
            f.write(json.dumps({"role": "client", "content": f"q{i}"}) + "\n")
            f.write(json.dumps({"role": "fake-llm", "content": f"a{i}"}) + "\n")
    logger = ExperimentLogger(str(tmp_path / "exp"))
    run_logger = logger._create_run_logger("r", 2, None)
    a, b = CountingLLM(), CountingLLM()
    multi = Multi_LLM([a, b])
    replay = RunReplay(str(tmp_path), run_logger)
    replay.attach(multi, CodeLengthProblem(name="p"))
    assert a._replay is replay and b._replay is replay

    LIVE_CALLS.clear()
    random.seed(1)
    assert multi.query([{"role": "user", "content": "q0"}]) == "a0"
    assert b.query([{"role": "user", "content": "q1"}]) == "a1"
    after_replay = random.random()
    random.seed(1)
    multi._pick_llm()
    assert after_replay == random.random()  # the logged call drew its LLM
    assert LIVE_CALLS == []
    replay.detach()
    assert "_replay" not in a.__dict__ and "_replay" not in multi.__dict__


def test_logged_failed_generations_do_not_stop_replay(tmp_path):
    """MCTS-AHD and LHNS log failed LLM calls themselves, as rows without
    code; many of them must not push a later evaluation out of the window."""
    rows = [{"id": f"f{i}", "code": "", "fitness": -1.0} for i in range(10)]
    rows.append({"id": "ok", "code": "x = 1", "fitness": 5.0})
    with open(tmp_path / "log.jsonl", "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    logger = ExperimentLogger(str(tmp_path / "exp"))
    run_logger = logger._create_run_logger("r", 20, None)
    replay = RunReplay(str(tmp_path), run_logger)

    s = replay.evaluation(Solution(code="x = 1"))
    assert s is not None and s.id == "ok" and s.fitness == 5.0
    assert replay.summary.diverged is None
    assert not replay.active  # nothing with code is left to replay
