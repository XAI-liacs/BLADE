"""ATLAS with a mocked LLM, evaluator and embedding (no API calls)."""

import json
import math
import random
import re

import numpy as np
import pytest

from iohblade.fitness import Fitness
from iohblade.llm import LLM
from iohblade.methods import ATLAS
from iohblade.methods.atlas import ATLAS_COMMIT
from iohblade.methods.atlas import atlas as atlas_module
from iohblade.methods.atlas.archive_clustering import kmedoids_auto_clustering
from iohblade.methods.atlas.archive_manager import Archive
from iohblade.methods.atlas.atlas_search import ATLASSearch
from iohblade.methods.atlas.core_models import CandidateAlgorithm
from iohblade.methods.atlas.embedding_system import (
    check_embedding,
    embedding_text,
    preprocess_code,
    resolve_embedding,
)
from iohblade.methods.atlas.problem_definitions import ProblemConfig
from iohblade.methods.atlas.prompt_system import PromptBuilder, classify_failure
from iohblade.methods.atlas.responses import InvalidResponse, parse_response
from iohblade.problem import HARNESS_ERROR_PREFIX, Problem
from iohblade.solution import Solution

pytest.importorskip("kmedoids")


# region Fakes.
def _code(n):
    return f"class Algo{n}:\n    def __call__(self, func):\n        return {n}"


def _reply(n, code=None):
    return json.dumps(
        {
            "python_code": _code(n) if code is None else code,
            "algorithm_name": f"Algorithm {n}",
            "description": f"description {n}",
        }
    )


class ScriptedLLM(LLM):
    """Answers call ``n`` with algorithm ``n``, or with ``replies[n]``."""

    def __init__(self, replies=None):
        super().__init__("", "scripted", None)
        self.replies = replies or {}
        self.prompts = []

    def _query(self, session_messages):
        assert [m["role"] for m in session_messages] == ["user"]
        self.prompts.append(session_messages[0]["content"])
        n = len(self.prompts)
        reply = self.replies.get(n, _reply(n))
        if isinstance(reply, Exception):
            raise reply
        return reply

    def get_config(self):
        return []


class ScriptedProblem(Problem):
    """Fitness of algorithm ``n`` is ``score(n)``; a string is an error."""

    def __init__(self, score=None, minimisation=False):
        super().__init__(name="scripted")
        self.task_prompt = "TASK: optimise {x}."
        self.example_prompt = (
            "EXAMPLE\n```python\nclass Example:\n"
            "    def __init__(self, budget, dim):\n        pass\n\n"
            "    def __call__(self, func):\n        return 0\n```\n"
        )
        self.format_prompt = "FORMAT: reply in blocks."
        self.minimisation = minimisation
        self.score = score or (lambda n: (n * 7919 % 997) / 997)
        self.evaluated = []

    def __call__(self, solution, logger=None):
        self.evaluated.append(solution)
        result = self.score(int(re.search(r"class Algo(\d+)", solution.code)[1]))
        if isinstance(result, str):
            return solution.set_scores(self.failure_fitness(), result, result)
        return solution.set_scores(result, "ok")

    def evaluate(self, solution):
        return self(solution)

    def test(self, solution):
        return self(solution)

    def to_dict(self):
        return {}

    def get_config(self):
        return {}


def _embedding(text):
    """Six directions plus noise, from the number of the algorithm."""
    n = int(re.search(r"Algorithm (\d+)", text)[1])
    centre = np.random.RandomState(1000 + n % 6).normal(size=24)
    return centre + 0.6 * np.random.RandomState(n).normal(size=24)


def _atlas(llm, budget, **params):
    params = {"embedding": _embedding, "initial_archive_size": 20, "seed": 1, **params}
    return ATLAS(llm, budget, **params)


def _run(budget=100, score=None, minimisation=False, replies=None, **params):
    llm = ScriptedLLM(replies)
    problem = ScriptedProblem(score, minimisation)
    method = _atlas(llm, budget, **params)
    best = method(problem)
    return method, problem, llm, best


def _candidate(n, objective, embedding=None):
    return CandidateAlgorithm(
        algorithm_name=f"Algorithm {n}",
        description="",
        python_code=_code(n),
        solution=Solution(code=_code(n)),
        objective_value=objective,
        embedding=np.asarray(embedding, dtype=float) if embedding else None,
    )


def _angle(degrees):
    return [math.cos(math.radians(degrees)), math.sin(math.radians(degrees))]


# endregion


# region Budget and schedule.
@pytest.mark.parametrize("budget", [1, 2, 7, 21, 37, 90])
@pytest.mark.parametrize("fail_every", [0, 2, 3])
@pytest.mark.filterwarnings("ignore:ATLAS. initialisation takes")
def test_evaluates_exactly_the_budget(budget, fail_every):
    def score(n):
        if fail_every and n % fail_every == 0:
            return "ValueError: no"
        return n % 11

    method, problem, llm, best = _run(budget, score)
    assert len(problem.evaluated) == budget == method.search.evaluations
    # No LLM call is paid for that cannot be evaluated.
    assert len(llm.prompts) == budget
    assert best.fitness == max(
        s.fitness for s in problem.evaluated if math.isfinite(s.fitness)
    )


def test_zero_budget_does_nothing():
    _, problem, llm, best = _run(0)
    assert best is None and not llm.prompts and not problem.evaluated


def test_initialisation_is_create_then_diverge():
    with pytest.warns(UserWarning, match="initialisation takes 50 of 50"):
        _, problem, _, _ = _run(50, initial_archive_size=50)
    operators = [s.operator for s in problem.evaluated]
    assert operators == ["create"] * 20 + ["diverge"] * 30
    seen = [s.id for s in problem.evaluated]
    for i, s in enumerate(problem.evaluated[20:], 20):
        assert len(set(s.parent_ids)) == 3
        assert set(s.parent_ids) <= set(seen[:i])  # the pool grows
    # The scaled setting of the documentation.
    _, problem, _, _ = _run(21)
    operators = [s.operator for s in problem.evaluated[:20]]
    assert operators == ["create"] * 8 + ["diverge"] * 12


def test_layers_are_scheduled_as_in_the_original():
    method, problem, _, _ = _run(300, improve_prob=1.0, tune_prob=0.0, simplify_prob=0)
    first = [s for s in problem.evaluated if s.generation == 1]
    layer1 = [s.operator for s in first if s.metadata["layer"] == 1]
    assert layer1 == (
        ["improve"] * 3
        + ["tune"] * 3
        + ["simplify"] * 3
        + ["improve"] * 4
        + ["combine"] * 5
    )
    best = max(problem.evaluated[:20], key=lambda s: s.fitness)
    for s in [s for s in first if s.metadata["layer"] == 1]:
        if s.operator == "combine":
            assert best.id in s.parent_ids and len(set(s.parent_ids)) == 2
    assert all(s.parent_ids == [best.id] for s in first[:9])

    layer3 = [s for s in first if s.metadata["layer"] == 3]
    k = sum(s.operator == "combine_reps" for s in layer3)
    assert k >= 2
    assert [s.operator for s in layer3] == (
        ["combine_reps"] * k + ["combine_best"] * k + ["diverge"] * k
    )
    layer2 = [s for s in first if s.metadata["layer"] == 2]
    assert sum(s.operator == "improve" for s in layer2) == k
    for s in layer3:
        assert (best.id in s.parent_ids) == (s.operator != "combine_reps")
        assert len(set(s.parent_ids)) == min(k, 3 if s.operator == "diverge" else 2)
    layers = [s.metadata["layer"] for s in first]
    assert layers == sorted(layers)


def test_same_seed_same_search():
    def decisions(**params):
        _, problem, _, _ = _run(80, **params)
        names = {s.id: s.name for s in problem.evaluated}
        return [
            (s.operator, [names[p] for p in s.parent_ids]) for s in problem.evaluated
        ]

    assert decisions(seed=3) == decisions(seed=3)
    assert decisions(seed=3) != decisions(seed=4)
    # Without a seed it follows numpy's global state, which experiments seed.
    np.random.seed(5)
    first = decisions(seed=None)
    np.random.seed(5)
    random.random()
    assert decisions(seed=None) == first


def test_minimisation_mirrors_maximisation():
    _, up, _, best_up = _run(80, lambda n: n % 17)
    _, down, _, best_down = _run(80, lambda n: -(n % 17), minimisation=True)
    assert [s.operator for s in up.evaluated] == [s.operator for s in down.evaluated]
    assert best_up.fitness == 16 and best_down.fitness == -16


# endregion


# region Archive.
def test_deduplication_tiers():
    def kept(*algorithms):
        archive = Archive(100)
        for a in algorithms:
            assert archive.add(a)
        archive.remove_duplicates(0.95, 0.90, 0.01)
        return [a.algorithm_name for a in archive]

    near, soft, far = _angle(10), _angle(22), _angle(40)  # 0.985, 0.927, 0.766
    origin = _candidate(0, 1.0, _angle(0))
    # Strict: whatever the objective, the better one stays.
    assert kept(origin, _candidate(1, 5.0, near)) == ["Algorithm 0"]
    assert kept(origin, _candidate(1, 0.5, near)) == ["Algorithm 1"]
    # Moderate: only with about equal objectives.
    assert kept(origin, _candidate(1, 1.005, soft)) == ["Algorithm 0"]
    assert len(kept(origin, _candidate(1, 1.02, soft))) == 2
    assert len(kept(origin, _candidate(1, 1.0, far))) == 2
    # An exact tie does not depend on the order.
    tied = _candidate(1, 1.0, near)
    assert kept(origin, tied) == kept(tied, origin)
    assert not Archive(10).add(_candidate(1, math.inf, near))


def test_pruning_protects_the_elite_group():
    # 0 and 1 are the most similar pair, then 2 and 3.
    algorithms = [
        _candidate(0, 1.0, _angle(0)),
        _candidate(1, 2.0, _angle(1)),
        _candidate(2, 3.0, _angle(50)),
        _candidate(3, 4.0, _angle(55)),
    ]

    def pruned(max_size, elite):
        archive = Archive(max_size)
        archive.algorithms = list(algorithms)
        archive.prune_by_similarity(elite)
        return [a.algorithm_name[-1] for a in archive]

    assert pruned(3, []) == ["0", "2", "3"]
    assert pruned(3, [0, 1]) == ["0", "1", "2"]
    assert pruned(2, [0, 1]) == ["0", "1"]
    # Protected members stay even if the archive remains too large.
    assert pruned(1, [0, 1]) == ["0", "1"]
    assert pruned(4, []) == ["0", "1", "2", "3"]


def test_archive_stays_within_its_size_and_keeps_the_best():
    method, problem, _, best = _run(250, max_archive_size=15)
    archive = method.search.archive
    assert len(archive) <= 15
    assert archive.get_best().solution is best
    assert best.fitness == max(s.fitness for s in problem.evaluated)
    strict = method.params["deduplication_similarity_threshold_strict"]
    vectors = archive.embeddings()
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    similarity = vectors @ vectors.T - 2 * np.eye(len(archive))
    assert similarity.max() < strict


def test_elite_group_is_the_best_and_its_neighbours():
    search = ATLASSearch(
        ScriptedLLM(),
        ScriptedProblem(),
        10,
        {**_atlas(ScriptedLLM(), 10).params, "elite_group_size": 3},
        random.Random(0),
    )
    for n, (objective, degrees) in enumerate(
        [(3.0, 80), (1.0, 0), (9.0, 5), (2.0, 90), (4.0, 20)]
    ):
        search.archive.add(_candidate(n, objective, _angle(degrees)))
    assert search.select_elite_group() == [1, 2, 4]


def test_clustering():
    def cluster(algorithms):
        return kmedoids_auto_clustering(
            algorithms,
            np.array([a.embedding for a in algorithms]),
            min_k=3,
            max_k=10,
            min_cluster_size=2,
            n_init=3,
            max_iter=100,
        )

    algorithms = [
        _candidate(n, float(n), _angle(centre + offset))
        for n, (centre, offset) in enumerate(
            (c, o) for c in (0, 90, 180) for o in (0, 2, 4)
        )
    ]
    representatives, members = cluster(algorithms)
    assert sorted(a.algorithm_name[-1] for a in representatives) == ["0", "3", "6"]
    assert sorted(len(m) for m in members) == [3, 3, 3]
    # A cluster of one is merged into the nearest one.
    representatives, members = cluster(algorithms[:7])
    assert sorted(len(m) for m in members) == [3, 4]
    # Too small to cluster: ATLAS raises, BLADE runs layer 1 only.
    for n in (1, 2, 3):
        assert cluster(algorithms[:n]) == ([], [])


@pytest.mark.parametrize("vector", [[1.0, 0.0], [0.0, 0.0]])
def test_identical_embeddings_do_not_stop_the_search(vector):
    _, problem, _, _ = _run(60, embedding=lambda text: vector)
    assert len(problem.evaluated) == 60


# endregion


# region Repair.
def test_failed_algorithm_gets_one_repair():
    # Algorithm 2 fails and is repaired by 3; 5 and its repair 6 fail.
    errors = {2: "IndexError: bad", 5: "Evaluation timed out after 9 seconds.", 6: "x"}
    method, problem, llm, _ = _run(20, lambda n: errors.get(n, n / 100))
    operators = [s.operator for s in problem.evaluated[:7]]
    assert operators == [
        "create",
        "create",
        "repair",
        "create",
        "create",
        "repair",
        "create",
    ]
    repaired, failed = problem.evaluated[2], problem.evaluated[1]
    assert repaired.metadata["repair_of"] == failed.id
    assert repaired.metadata["failure_class"] == "runtime_error"
    assert "FAILURE REASON: RUNTIME ERROR" in llm.prompts[2]
    assert "IndexError: bad" in llm.prompts[2] and _code(2) in llm.prompts[2]
    assert "FAILURE REASON: TIMEOUT" in llm.prompts[5]
    statistics = method.search.repair_statistics
    assert statistics["runtime_error"] == {"attempts": 1, "successes": 1}
    assert statistics["timeout"] == {"attempts": 1, "successes": 0}


def test_harness_errors_are_not_repaired():
    error = HARNESS_ERROR_PREFIX + "KeyError: 'data'"
    _, problem, _, _ = _run(10, lambda n: error if n == 2 else n / 10)
    assert "repair" not in [s.operator for s in problem.evaluated]


def test_repair_can_be_turned_off():
    score = lambda n: "ValueError: x" if n % 2 else 1.0  # noqa: E731
    _, problem, _, _ = _run(30, score, repair_max_attempts=0)
    assert "repair" not in [s.operator for s in problem.evaluated]


@pytest.mark.parametrize(
    "error, expected",
    [
        ("MemoryError: Unable to allocate 9 GiB", "memory_limit"),
        ("Evaluation timed out after 60 seconds.", "timeout"),
        ("ValueError: Invalid solution: customer 3 is missing", "constraint_violation"),
        ("In the code, line 3, in f:\nKeyError: 1", "runtime_error"),
        ("No class found", "unknown"),
    ],
)
def test_failure_classes(error, expected):
    method, _, _, _ = _run(1, lambda n: error)
    candidate = _candidate(1, 0.0)
    candidate.solution = Solution(code=_code(1))
    method.search.problem = ScriptedProblem(lambda n: error)
    method.search._evaluate(candidate)
    assert classify_failure(candidate) == expected
    config = ProblemConfig.from_problem(ScriptedProblem())
    assert "FAILURE REASON" in PromptBuilder.build_repair_prompt(config, candidate)


def test_all_algorithms_fail():
    _, problem, _, best = _run(12, lambda n: "ValueError: x")
    assert len(problem.evaluated) == 12
    assert best.fitness == -math.inf


def test_multi_objective_fitness_is_rejected():
    with pytest.raises(ValueError, match="single-objective"):
        _run(5, lambda n: Fitness({"a": 1.0, "b": 2.0}))


# endregion


# region Replies and prompts.
def test_unusable_replies_cost_no_evaluation():
    replies = {2: "no code here", 3: _reply(3, "x = 1"), 4: RuntimeError("API")}
    _, problem, llm, _ = _run(6, replies=replies)
    assert len(problem.evaluated) == 6 and len(llm.prompts) == 9


def test_stops_after_too_many_unusable_replies():
    replies = {n: "nothing" for n in range(3, 100)}
    with pytest.raises(RuntimeError, match="5 LLM calls in a row"):
        _run(30, replies=replies, max_failed_generations=5)


def test_parse_response():
    llm = ScriptedLLM()

    def parse(text, needs_class=True):
        return parse_response(text, llm, needs_class)

    for text in (
        _reply(1),
        f"Here it is:\n```json\n{_reply(1)}\n```\nDone {{}}.",
        f'<think>{{"python_code": "class No: pass"}}</think>[{_reply(1)}]',
        _reply(1, f"```python\n{_code(1)}\n```"),
        _reply(1).replace("\\n", "\n"),  # raw newlines in the strings
    ):
        response = parse(text)
        assert response.python_code == _code(1)
        assert response.algorithm_name == "Algorithm 1"
        assert response.description == "description 1"
    # BLADE's usual format.
    response = parse(f"# Description: A walk.\n# Code:\n```python\n{_code(4)}\n```")
    assert response.python_code == _code(4)
    assert response.algorithm_name == "Algo4"
    assert "A walk." in response.description

    assert parse(_reply(1, "def f(): pass"), needs_class=False).python_code
    for text in ("", None, "sorry", _reply(1, ""), _reply(1, "def f(): pass")):
        with pytest.raises(InvalidResponse):
            parse(text)


def test_prompts_use_the_problem_and_its_interface():
    _, _, llm, _ = _run(250)
    kinds = {
        "create": "Your task is to design an algorithm to solve",
        "diverge": "COMPLETELY DIFFERENT approach",
        "improve": "Your task is to IMPROVE",
        "tune": "OPTIMIZE THE PARAMETERS",
        "simplify": "Your task is to SIMPLIFY",
        "combine": "by combining insights",
    }
    for operator, text in kinds.items():
        prompt = next(p for p in llm.prompts if text in p)
        assert prompt.startswith("You are an expert computer scientist")
        assert "TASK: optimise {x}." in prompt
        assert (
            "Provide a Python class with `def __init__(self, budget, dim):` and "
            "`def __call__(self, func):`" in prompt
        )
        assert "FORMAT" not in prompt  # ATLAS asks for JSON
        assert '"python_code"' in prompt
        assert ("EXAMPLE" in prompt) == (operator == "create")
        assert ("class Algo" in prompt) == (operator != "create")


def test_prompt_options():
    params = {"system_message": "You design heuristics.", "allow_randomness": False}
    _, _, llm, _ = _run(3, **params)
    assert llm.prompts[0].startswith("You design heuristics. Your response must")
    assert "random seed" not in llm.prompts[0]
    _, _, llm, _ = _run(3)
    assert "set random seed to 42" in llm.prompts[0]


# endregion


# region Embedding.
def test_preprocess_code():
    code = (
        'def f(x):\n    """Doc\n    string."""\n\n    # comment\n'
        "    y  =  '# no comment'  # comment\n    return  y\n"
    )
    assert preprocess_code(code) == ("def f(x):\n    y = '# no comment' \n    return y")
    assert embedding_text("N", "D", "x = 1") == "N\n\n---\n\nD\n\n---\n\nx = 1"
    assert preprocess_code("") == ""


def test_resolve_embedding(monkeypatch):
    assert resolve_embedding(_embedding) is _embedding
    assert np.linalg.norm(resolve_embedding("ngram")("abcdef")) == pytest.approx(1)
    find_spec = atlas_module.importlib.util.find_spec
    monkeypatch.setattr(
        "importlib.util.find_spec",
        lambda name, *a: (
            None if name == "sentence_transformers" else find_spec(name, *a)
        ),
    )
    with pytest.raises(ImportError, match="--group atlas"):
        check_embedding("some/model")
    # Reported before any LLM call is paid for.
    llm = ScriptedLLM()
    with pytest.raises(ImportError, match="embedding='ngram'"):
        ATLAS(llm, 100)(ScriptedProblem())
    assert not llm.prompts
    for embedding in ("ngram", "text-embedding-3-small", _embedding):
        check_embedding(embedding)


def test_model_is_not_loaded_when_no_iteration_runs(monkeypatch):
    def fail(*args):
        raise AssertionError("loaded")

    monkeypatch.setattr("iohblade.methods.atlas.atlas_search.resolve_embedding", fail)
    _, problem, _, _ = _run(2)
    assert len(problem.evaluated) == 2


# endregion


# region Configuration.
def test_defaults_are_the_papers():
    params = ATLAS(ScriptedLLM(), 500).params
    assert params["embedding"] == "Alibaba-NLP/gte-large-en-v1.5"
    assert params["initial_archive_size"] == 50
    assert params["max_archive_size"] == 100
    assert params["elite_group_size"] == 5
    assert params["num_intensive_best_refinement"] == {
        "improve": 2,
        "tune": 2,
        "simplify": 2,
    }
    assert params["deduplication_similarity_threshold_strict"] == 0.95
    assert params["deduplication_similarity_threshold_moderate"] == 0.90
    assert params["deduplication_obj_val_threshold"] == 0.01


def test_ngram_has_its_own_thresholds():
    def thresholds(**params):
        p = ATLAS(ScriptedLLM(), 500, embedding="ngram", **params).params
        return (
            p["deduplication_similarity_threshold_strict"],
            p["deduplication_similarity_threshold_moderate"],
        )

    assert thresholds() == atlas_module.NGRAM_THRESHOLDS
    assert thresholds(
        deduplication_similarity_threshold_strict=0.9,
        deduplication_similarity_threshold_moderate=0.5,
    ) == (0.9, 0.5)


def test_config_is_serialisable():
    method = _atlas(ScriptedLLM(), 500, name="ATLAS-small")
    data = json.loads(json.dumps(method.to_dict()))
    assert data["method_name"] == "ATLAS-small" and data["budget"] == 500
    assert data["embedding"] == "custom" and data["initial_archive_size"] == 20
    config = json.loads(json.dumps(method.get_config()))
    assert config["name"] == "ATLAS"
    assert config["source"] == f"github.com/Danial-Yazdani/ATLAS@{ATLAS_COMMIT}"
    assert config["config"] == method.params


@pytest.mark.parametrize(
    "params, match",
    [
        ({"initial_archive_size": 0}, "initial_archive_size"),
        ({"improve_prob": 1.5}, "improve_prob"),
        ({"combine_num_references": 1}, "combine_num_references"),
        ({"num_intensive_best_refinement": {"mutate": 1}}, "must map"),
        ({"num_intensive_best_refinement": {"tune": -1}}, "refinement.tune"),
        ({"deduplication_similarity_threshold_strict": 0.8}, "strict threshold"),
        ({"embedding": ""}, "embedding"),
        ({"seed": -1}, "seed"),
    ],
)
def test_invalid_parameters(params, match):
    with pytest.raises(ValueError, match=match):
        ATLAS(ScriptedLLM(), 100, **params)


# endregion


def test_elite_group_must_fit_in_the_archive():
    with pytest.raises(ValueError, match="elite_group_size"):
        ATLAS(ScriptedLLM(), 500, embedding="ngram", max_archive_size=4)
    ATLAS(ScriptedLLM(), 500, embedding="ngram", max_archive_size=5)
