"""BLADE's port of ATLAS makes the same decisions as the original.

``atlas_parity/trace.json`` records what the authors' code does with the
scripted LLM, results and embeddings of ``atlas_parity/scripted.py``; see
``atlas_parity/generate_trace.py``. The port must make the same calls with the
same references in the same order and end each iteration with the same
archive.
"""

import json
from pathlib import Path

import pytest

pytest.importorskip("kmedoids")
pytest.importorskip("sklearn")

from iohblade.llm import LLM
from iohblade.methods.atlas import ATLAS, ATLAS_COMMIT
from iohblade.methods.atlas.atlas_search import ATLASSearch
from iohblade.methods.atlas.core_models import CandidateAlgorithm
from iohblade.problem import Problem

from .atlas_parity import scripted

TRACE = json.loads(
    (Path(__file__).parent / "atlas_parity" / "trace.json").read_text("utf-8")
)


class _LLM(LLM):
    def __init__(self):
        super().__init__("", "scripted", None)
        self.calls = 0

    def _query(self, session_messages):
        self.calls += 1
        return json.dumps(scripted.algorithm(self.calls))

    def get_config(self):
        return []


class _Problem(Problem):
    def __init__(self):
        super().__init__(name="scripted")
        self.minimisation = True

    def __call__(self, solution, logger=None):
        n = scripted.number(solution.code)
        error = scripted.error(n)
        if error:
            return solution.set_scores(self.failure_fitness(), error, error)
        return solution.set_scores(scripted.objective(n), "ok")

    def evaluate(self, solution):
        return self(solution)

    def test(self, solution):
        return self(solution)

    def to_dict(self):
        return {}

    def get_config(self):
        return {}


def test_trace_is_from_the_ported_commit():
    assert TRACE["commit"] == ATLAS_COMMIT
    assert [(r["seed"], r["budget"]) for r in TRACE["runs"]] == list(scripted.RUNS)


@pytest.mark.parametrize("run", TRACE["runs"], ids=lambda r: f"seed{r['seed']}")
def test_same_decisions_as_the_original(monkeypatch, run):
    calls, archives = [], []
    generate, iterate = ATLASSearch._generate, ATLASSearch._iterate

    def recording_generate(self, operator, references, layer, failed=None):
        # The original has one name for all COMBINEs, and a repair refers to
        # the failed algorithm.
        shown = [failed] if failed is not None else references
        calls.append([operator.split("_")[0], [r.algorithm_name for r in shown]])
        return generate(self, operator, references, layer, failed)

    def snapshot(self):
        archives.append([a.algorithm_name for a in self.archive])

    def recording_iterate(self):
        if not archives:
            snapshot(self)
        iterate(self)
        snapshot(self)

    monkeypatch.setattr(ATLASSearch, "_generate", recording_generate)
    monkeypatch.setattr(ATLASSearch, "_iterate", recording_iterate)
    # As in generate_trace.py: ids that do not depend on the clock.
    monkeypatch.setattr(CandidateAlgorithm, "get_id", lambda self: self.algorithm_name)

    method = ATLAS(
        _LLM(),
        run["budget"],
        max_archive_size=scripted.MAX_ARCHIVE_SIZE,
        embedding=lambda text: scripted.embedding(scripted.number(text)),
        seed=run["seed"],
    )
    method(_Problem())

    for i, (ours, original) in enumerate(zip(calls, run["calls"]), 1):
        assert ours == original, f"call {i}"
    assert len(calls) == len(run["calls"])
    assert method.search.evaluations == run["evaluations"]
    assert archives == run["archives"]
    attempts = {k: v["attempts"] for k, v in method.search.repair_statistics.items()}
    original = {k: v for k, v in run["repair_classes"].items() if v}
    assert {k: v for k, v in attempts.items() if v} == original
