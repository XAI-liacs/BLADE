"""Tests for the HiFo-Prompt method."""

import json
import math
import random
from collections import Counter

import pytest

from iohblade.fitness import Fitness
from iohblade.loggers import RunLogger
from iohblade.methods import HiFoPrompt
from iohblade.methods.hifo_prompt import EvolutionaryNavigator, InsightPool
from iohblade.methods.hifo_prompt.insight_pool import insight_credit
from iohblade.methods.hifo_prompt.navigator import (
    DESIGN_DIRECTIVES,
    description_diversity,
)
from iohblade.methods.hifo_prompt.prompts import (
    NEUTRAL_EXTRACTION_PROMPT,
    NEUTRAL_SEED_INSIGHTS,
    ORIGINAL_SEED_INSIGHTS,
    parse_insights,
)
from iohblade.registry import BuiltinMethod, ComponentKind, registry

from . import hifo_parity as parity


class _Problem(parity.ScriptedProblem):
    """Scores the i-th evaluation with ``scores[i]`` (None = failure)."""

    def __init__(self, scores, minimisation=False):
        super().__init__(minimisation)
        self.scores = scores
        self.solutions = []

    def __call__(self, solution, logger=None):
        value = self.scores[self.calls % len(self.scores)]
        self.calls += 1
        self.solutions.append(solution)
        if value is None:
            return solution.set_scores(self.failure_fitness(), "failed", "error")
        return solution.set_scores(value)


class _LLM(parity.ScriptedLLM):
    """New code on every call, or the replies given."""

    def __init__(self, replies=None):
        super().__init__()
        self.replies = replies

    def _query(self, session_messages, **kwargs):
        self.prompts.append(session_messages[-1]["content"])
        i = len(self.prompts)
        if self.replies is not None:
            return self.replies[(i - 1) % len(self.replies)]
        if self.prompts[-1].startswith("The following are"):
            return f"- Insight{i} one{i} two{i} three{i}"
        return f"{{Idea number {i}}}\n```python\nclass A{i}:\n    x = {i}\n```"


def _is_extraction(prompt):
    return prompt.startswith("The following are")


# region Parity with the original code.
@pytest.mark.parametrize("minimisation", [True, False])
def test_parity_with_the_original_code(minimisation):
    """Same replies and seed: same prompts, selections, credits (and, for a
    maximisation problem with negated scores, the same search)."""
    expected = json.loads(parity.FIXTURE.read_text())
    llm = parity.ScriptedLLM()
    problem = parity.ScriptedProblem(minimisation)
    method = HiFoPrompt(
        llm,
        parity.BUDGET,
        pop_size=parity.POP_SIZE,
        seed=parity.SEED,
        seed_insights="original",
        extraction_prompt="original",
    )
    best = method(problem)
    assert problem.calls == expected["evaluations"] == parity.BUDGET
    # A prompt contains the parents, insights, directive and regime.
    assert parity.digest(llm.prompts) == expected["prompts"]
    assert parity.pool_state(method.insight_pool) == expected["pool"]
    navigator = method.navigator
    counters = [navigator.stagnation_count, navigator.improvement_count]
    assert counters == expected["counters"]
    sign = 1 if minimisation else -1
    assert sign * best.fitness == expected["population"][0]
    # The run fills the pool and evicts insights: this one was extracted.
    assert len(expected["pool"]) == 30
    assert _is_extraction(llm.prompts[24])
    assert "Principle25 alpha25 beta25 gamma25" not in expected["pool"]
    assert method.get_config()["source"].endswith(expected["commit"])


# endregion


# region Budget, direction and failures.
@pytest.mark.parametrize("budget", [0, 1, 5, 8, 9, 27, 50])
def test_evaluates_exactly_budget(budget):
    problem, llm = _Problem([1.0, None, 2.0, 0.5, 3.0]), _LLM()
    best = HiFoPrompt(llm, budget, pop_size=4)(problem)
    assert problem.calls == budget
    assert (best is None) == (budget == 0)
    # Every call is an evaluated offspring or an extraction, and nothing is
    # extracted after the last evaluation.
    assert sum(not _is_extraction(p) for p in llm.prompts) == budget
    if budget:
        assert not _is_extraction(llm.prompts[-1])


@pytest.mark.parametrize("minimisation, expected", [(True, 1.0), (False, 9.0)])
def test_best_follows_the_direction(minimisation, expected):
    problem = _Problem([5.0, None, 9.0, 1.0, float("nan"), 7.0], minimisation)
    assert HiFoPrompt(_LLM(), 30, pop_size=3)(problem).fitness == expected


def test_only_failures_spend_the_budget():
    problem, llm = _Problem([None]), _LLM()
    best = HiFoPrompt(llm, 20, pop_size=3)(problem)
    assert problem.calls == 20 and best.fitness == -math.inf
    # Without a population there are only initial prompts.
    assert {s.operator for s in problem.solutions} == {"i1"}


def test_replies_without_code_spend_the_budget():
    problem, llm = _Problem([None]), _LLM(["No."])
    HiFoPrompt(llm, 3, pop_size=2)(problem)
    assert problem.calls == 3
    assert len(llm.prompts) == 3 * 5  # each with 4 retries
    assert problem.solutions[0].code == "No."


def test_multi_objective_fitness_is_rejected():
    problem = _Problem([Fitness({"a": 1.0, "b": 2.0})])
    with pytest.raises(ValueError, match="single-objective"):
        HiFoPrompt(_LLM(), 3)(problem)


def test_llm_errors_are_raised():
    class _Broken(_LLM):
        def _query(self, session_messages, **kwargs):
            raise ConnectionError("down")

    with pytest.raises(ConnectionError):
        HiFoPrompt(_Broken(), 3)(_Problem([1.0]))


# endregion


# region The run.
def test_solutions_record_how_they_were_made():
    problem = _Problem([float(i) for i in range(40)])
    HiFoPrompt(_LLM(), 14, pop_size=2)(problem)
    operators = [s.operator for s in problem.solutions]
    assert operators == ["i1"] * 4 + [
        op for op in ("e1", "e2", "m1", "m2", "m3") for _ in range(2)
    ]
    assert [s.generation for s in problem.solutions] == [0] * 4 + [1] * 10
    ids = {s.id for s in problem.solutions}
    for solution in problem.solutions:
        assert len(solution.metadata["insights"]) == 3
        assert solution.metadata["regime"] in DESIGN_DIRECTIVES | {"balanced": 0}
        assert set(solution.parent_ids) <= ids
        assert bool(solution.parent_ids) == (solution.operator != "i1")
        json.dumps(solution.to_dict())


def test_operator_weights_skip_operators():
    problem = _Problem([float(i) for i in range(50)])
    method = HiFoPrompt(
        _LLM(), 20, pop_size=2, operators=["m1", "m2"], operator_weights=[0, 1]
    )
    method(problem)
    assert Counter(s.operator for s in problem.solutions) == {"i1": 4, "m2": 16}


def test_runs_follow_the_seed():
    def run(run_seed, **kwargs):
        random.seed(run_seed)
        llm = _LLM()
        HiFoPrompt(llm, 30, pop_size=3, **kwargs)(
            _Problem([float(i % 13) for i in range(30)])
        )
        return llm.prompts

    assert run(1) == run(1) != run(2)
    assert run(1, seed=5) == run(2, seed=5)


def test_insight_options():
    def prompts(**kwargs):
        llm = _LLM()
        problem = _Problem([float(i) for i in range(60)])
        HiFoPrompt(llm, 60, pop_size=4, seed=1, **kwargs)(problem)
        return llm.prompts

    neutral = prompts()
    assert f"- {NEUTRAL_SEED_INSIGHTS[0]}" in neutral[0]
    assert any(_is_extraction(p) for p in neutral)
    assert not any("combinatorial" in p for p in neutral)
    assert any("combinatorial" in p for p in prompts(extraction_prompt="original"))
    assert ORIGINAL_SEED_INSIGHTS[0] in prompts(seed_insights="original")[0]

    own = prompts(
        seed_insights=["Use the gradient"],
        extraction_prompt="The following are best: {algorithms}. Principles?",
    )
    assert "recently:\n- Use the gradient\n" in own[0]
    extraction = next(p for p in own if _is_extraction(p))
    assert "best: 1. Algorithm: Idea" in extraction

    without = prompts(insights_per_prompt=0)
    assert not any("design principles" in p for p in without)


def test_extraction_calls_are_logged(tmp_path):
    llm = _LLM()
    logger = RunLogger(name="r", root_dir=str(tmp_path))
    llm.set_logger(logger)
    HiFoPrompt(llm, 40, pop_size=4, seed=1)(_Problem([float(i) for i in range(40)]))
    lines = open(f"{logger.dirname}/conversationlog.jsonl").read().splitlines()
    logged = [json.loads(line) for line in lines]
    extractions = [c for c in logged if _is_extraction(c["content"])]
    assert len(logged) == 2 * len(llm.prompts)
    assert extractions and all(c["tokens"] > 0 for c in extractions)


def test_neutral_prompt_differs_from_the_original():
    assert "combinatorial" not in NEUTRAL_EXTRACTION_PROMPT
    assert "optimization" not in NEUTRAL_EXTRACTION_PROMPT
    assert "{algorithms}" in NEUTRAL_EXTRACTION_PROMPT


def test_parse_insights():
    reply = "Here:\n- First useful principle\n  - Second useful one\n- short\n* No"
    assert parse_insights(reply) == ["First useful principle", "Second useful one"]


# endregion


# region Insight pool.
def test_pool_admission():
    pool = InsightPool(5, ["a b c d e f g h i j"])
    assert not pool.add_tip("A B C D E F G H x y")  # 8 of 10 words shared
    assert pool.add_tip("a b c d e f g x y z")  # exactly 0.7 is admitted
    assert len(pool.tips) == 2


def test_pool_eviction():
    pool = InsightPool(3, ["one", "two", "three"])
    # All on probation: the least recently used one goes.
    pool.update_generation(1)
    pool.update_tip_stats("one", 0.0)
    assert pool.add_tip("four")
    assert pool.tips == ["one", "three", "four"]
    # Tested insights go first, the worst (after decay) of them.
    for tip, effectiveness in (("one", 0.5), ("three", -1.0)):
        pool.tip_stats[tip]["used_count"] = 3
        pool.update_tip_stats(tip, effectiveness)
    assert pool.add_tip("five")
    assert pool.tips == ["one", "four", "five"]


def test_pool_retrieval_and_credit():
    pool = InsightPool(5, ["one", "two", "three"])
    pool.update_tip_stats("three", 1.0)
    assert pool.tip_stats["three"]["effectiveness"] == pytest.approx(0.3)
    assert pool.get_tips(2) == ["three", "one"]
    assert pool.get_tips(2) == ["three", "two"]  # "one" has a usage penalty
    # The recency bonus ends more than 2 steps after the last use.
    pool.update_generation(2)
    assert pool.get_tips(1) == ["three"]
    pool.update_generation(5)
    pool.add_tip("four")
    assert pool.get_tips(1) == ["four"]
    pool.update_tip_stats("unknown", 1.0)  # ignored


@pytest.mark.parametrize(
    "objective, expected",
    [
        (0.0, 1.0),  # better than the best (clipped)
        (1.0, 1.0),  # equal to the best
        (2.0, 0.2 + 0.6 * 0.75),  # better than average
        (4.0, -0.3 + 0.5 * 0.25),  # worse than average
        (9.0, -0.3 + 0.5 * -1.0),  # worse than the worst
        (50.0, -1.0),  # clipped
    ],
)
def test_credit_in_both_directions(objective, expected):
    population = [1.0, 3.0, 5.0]
    assert insight_credit(objective, population) == pytest.approx(expected)
    negated = [-o for o in population]
    assert insight_credit(-objective, negated, minimisation=False) == pytest.approx(
        expected
    )


def test_credit_without_a_scale():
    assert insight_credit(1.0, []) == 0.0
    assert insight_credit(1.0, [2.0, 2.0]) == 0.1


# endregion


# region Navigator.
def test_navigator_rules():
    navigator = EvolutionaryNavigator(random.Random(0))

    def guidance(history, diversity=(1.0,)):
        regime, directive = navigator.get_guidance(history, list(diversity))
        if regime != "balanced":
            assert directive in DESIGN_DIRECTIVES[regime]
        return regime, navigator.last_rule

    assert guidance([5.0]) == ("balanced", "start")
    assert guidance([5.0, 5.0])[1] == "random"
    assert guidance([5.0, 5.0], [0.2]) == ("exploration", "low_diversity")
    assert guidance([5.0, 4.0])[1] == "random"  # one improvement
    assert guidance([4.0, 3.0]) == ("exploitation", "progress")
    for _ in range(2):  # the same history again counts as stagnation
        assert guidance([4.0, 3.0])[1] == "random"
    assert guidance([4.0, 3.0]) == ("exploration", "stagnation")


def test_progress_rule_needs_batches_of_one():
    """A property of the original code, see EvolutionaryNavigator."""

    def rules(pop_size):
        # Every evaluation improves on all earlier ones.
        problem = _Problem([float(i) for i in range(100)])
        HiFoPrompt(_LLM(), 100, pop_size=pop_size, seed=1)(problem)
        return Counter(s.metadata["regime_rule"] for s in problem.solutions)

    assert rules(8)["progress"] == 0 and rules(8)["stagnation"] > 0
    assert rules(1)["progress"] > 0 and rules(1)["stagnation"] == 0


def test_diversity_is_exact_text_comparison():
    assert description_diversity(["a", "a", "a"]) == 0
    assert description_diversity(["a", "a", "b"]) == pytest.approx(2 / 3)
    assert description_diversity(["a", "a ", "A"]) == 1


# endregion


# region Configuration.
def test_registry_and_serialisation():
    assert registry.resolve(ComponentKind.METHOD, BuiltinMethod.HIFO_PROMPT) is (
        HiFoPrompt
    )
    method = HiFoPrompt(_LLM(), 10, seed_insights=("a", "b"))
    config = method.get_config()
    assert set(config) == {"name", "source", "config"}
    assert config["config"]["pop_size"] == 8
    assert method.to_dict()["seed_insights"] == ["a", "b"]
    json.dumps([config, method.to_dict()])


@pytest.mark.parametrize(
    "kwargs",
    [
        {"pop_size": 0},
        {"n_parents": 1},
        {"pool_size": 0},
        {"operators": []},
        {"operators": ["i1"]},
        {"operator_weights": [1]},
        {"operator_weights": [0] * 5},
        {"seed_insights": "authors"},
        {"extraction_prompt": "no placeholder"},
        {"seed": -1},
        {"seed": 2**32},
    ],
)
def test_invalid_parameters(kwargs):
    with pytest.raises(ValueError):
        HiFoPrompt(_LLM(), 10, **kwargs)


# endregion
