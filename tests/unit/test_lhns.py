import math
import random
from typing import Any

import pytest

from iohblade.benchmarks import BBOB_SBOX
from iohblade.llm import Dummy_LLM, NoCodeException
from iohblade.methods.lhns import lhns as lhns_module
from iohblade.methods.lhns.lhns import LHNS
from iohblade.methods.lhns.taboo_table import TabooElement, TabooTable
from iohblade.problem import Problem
from iohblade.solution import Solution


def test_lhns_init_refutes_bad_method_name():
    with pytest.raises(ValueError):
        LHNS(problem=BBOB_SBOX(), llm=Dummy_LLM(), method="Why")


def test_simulated_annealing_rejects_unfit():
    lhns = LHNS(BBOB_SBOX(), Dummy_LLM(), method="vns")
    inf_old, inf_new = Solution(), Solution()
    inf_old.fitness = inf_new.fitness = float("inf")
    lhns.current_solution = inf_old
    lhns.simulated_annealing(inf_new, 10)
    # Random choice when both are invalid.
    assert lhns.current_solution.id in [inf_new.id, inf_old.id]

    # A valid fitness always wins over an invalid one.
    finite = Solution().set_scores(5.0)
    lhns.current_solution = inf_old
    lhns.simulated_annealing(finite, 10)
    assert lhns.current_solution.id == finite.id

    lhns.current_solution = finite
    lhns.simulated_annealing(inf_new, 10)
    assert lhns.current_solution.id == finite.id


def test_taboo_table_keeps_sorted_elites():
    # Infinite fitness never enters the table.
    tt = TabooTable(size=10, minimisation=True)
    tt.update_taboo_search_table(Solution(), Solution().set_scores(float("inf")))
    tt.update_taboo_search_table(Solution(), Solution().set_scores(float("-inf")))
    assert tt.taboo_table == []

    for minimisation, better in [(True, -10), (False, 10)]:
        tt = TabooTable(size=10, minimisation=minimisation)
        prev = Solution().set_scores(6)
        for _ in range(10):
            new = Solution().set_scores(random.random() * 10)
            tt.update_taboo_search_table(prev, new)
            prev = new
        # 11 better solutions replace all 10 elements.
        for _ in range(11):
            new = Solution().set_scores(better + random.random() * 10)
            tt.update_taboo_search_table(prev, new)
            prev = new
        fitnesses = tt.get_fitness_series()
        assert fitnesses == sorted(fitnesses, reverse=not minimisation)
        assert all(better < f < better + 10 for f in fitnesses)


def test_taboo_feature_is_the_added_code():
    old = Solution("import numpy as np\ndef f():\n    x = 1\n    return x\n")
    new = Solution(
        "import numpy as np\n"
        "def f():\n"
        "    x = 1\n"
        "    # a comment\n"
        "    y = x * 2  # double\n"
        "    return y\n"
    ).set_scores(8.8)
    tt = TabooTable(10, minimisation=True)
    tt.update_taboo_search_table(old, new)
    assert tt.taboo_table[0].code_feature == ["    y = x * 2", "    return y"]

    # A distinct entry has other code; the prompt carries its features.
    assert tt.get_distinct_entry(new) is None
    element = tt.get_distinct_entry(old)
    assert element.code == new.code
    from iohblade.methods.lhns.prompt import Prompt

    prompt = Prompt(BBOB_SBOX()).get_prompt_taboo_search(old, "DESTROYED", element)
    assert "DESTROYED" in prompt and "    y = x * 2\n    return y" in prompt


class DummyProblem(Problem):
    def evaluate(self, solution: Solution):
        fitness = random.random() * 80 + 9
        solution.set_scores(fitness, f"Fitness {fitness}, best known 92.")
        return solution

    def __call__(self, solution: Solution):
        return self.evaluate(solution)

    def test(self, solution):
        return self.evaluate(solution)

    def to_dict(self):
        return super().to_dict()

    def get_config(self) -> dict[str, Any]:
        return {}


@pytest.mark.parametrize("minimisation", [False, True])
def test_log_best_solution(minimisation):
    lhns = LHNS(BBOB_SBOX(), Dummy_LLM(), "vns", minimisation=minimisation)
    # With only infinite fitness, the latest solution is taken.
    a = Solution()
    lhns._log_best_solution(a)
    assert lhns.best_solution is a
    # Any valid score beats an infinite one.
    b = Solution().set_scores(10)
    lhns._log_best_solution(b)
    assert lhns.best_solution is b
    # Better in the problem's direction replaces, worse does not.
    better = Solution().set_scores(5 if minimisation else 15)
    worse = Solution().set_scores(15 if minimisation else 5)
    lhns._log_best_solution(better)
    lhns._log_best_solution(worse)
    assert lhns.best_solution is better


def test_evaluate_returns_unmutated_on_failure(monkeypatch):
    lhns = LHNS(DummyProblem(), Dummy_LLM(), "vns")
    monkeypatch.setattr(lhns.problem, "evaluate", lambda solution: None)
    solution = Solution()
    assert lhns.evaluate(solution) == solution


# region Behaviour of the reference implementation.
QUADRATIC = '''import math
from numpy import sqrt

class Roots:
    """Roots of a quadratic."""

    def __call__(self, a, b, c):
        # the discriminant
        determinant = (b ** 2) - 4*a*c
        if determinant < 0:   
            return []
        return [(-b - math.sqrt(determinant)) / (2 * a)]
'''


class NewObjectProblem(DummyProblem):
    """Returns a new evaluated object, like an evaluation in a subprocess,
    with the fitness values from ``fitnesses`` in turn."""

    def __init__(self, fitnesses):
        super().__init__()
        self.fitnesses = list(fitnesses)
        self.calls = 0

    def __call__(self, solution: Solution):
        fitness = self.fitnesses[self.calls % len(self.fitnesses)]
        self.calls += 1
        evaluated = Solution(solution.code, solution.name, solution.description)
        evaluated.id = solution.id
        evaluated.set_scores(fitness, f"Fitness {fitness}")
        return evaluated


class CodeLLM(Dummy_LLM):
    """Returns a new solution (with its own code) per call; records prompts."""

    def __init__(self):
        super().__init__()
        self.prompts = []

    def sample_solution(self, messages, *args, **kwargs):
        self.prompts.append(messages[-1]["content"])
        n = len(self.prompts)
        return Solution(f"x = {n}\ny = x * 2\n", f"S{n}", f"desc {n}")


class FlakyLLM(CodeLLM):
    """CodeLLM whose calls with the given (1-based) numbers raise."""

    def __init__(self, failing_calls):
        super().__init__()
        self.failing_calls = set(failing_calls)
        self.attempts = 0

    def sample_solution(self, messages, *args, **kwargs):
        self.attempts += 1
        if self.attempts in self.failing_calls:
            raise NoCodeException
        return super().sample_solution(messages, *args, **kwargs)


def _record_ratios(lhns, monkeypatch):
    ratios = []
    original = lhns.destroy_code
    monkeypatch.setattr(
        lhns, "destroy_code", lambda r, s: ratios.append(r) or original(r, s)
    )
    return ratios


def test_temperature_cools_linearly_to_zero():
    lhns = LHNS(BBOB_SBOX(), Dummy_LLM(), "vns", cooling_rate=0.1, budget=100)
    temperatures = [lhns.temperature(t) for t in range(1, 100)]
    assert temperatures[0] == pytest.approx(0.1)
    assert all(a > b for a, b in zip(temperatures, temperatures[1:]))
    assert temperatures[-1] == pytest.approx(0.1 * 2 / 100)
    assert lhns.temperature(101) == 0


@pytest.mark.parametrize("minimisation", [True, False])
def test_simulated_annealing_uses_relative_worsening(monkeypatch, minimisation):
    lhns = LHNS(BBOB_SBOX(), Dummy_LLM(), "vns", minimisation=minimisation, budget=10)
    current = Solution().set_scores(-200.0)
    worse = Solution().set_scores(-198.0 if minimisation else -202.0)
    lhns.current_solution = current
    t = 3
    delta = 2.0 / 200.0  # relative to |f_cur|, independent of the scale
    p = math.exp(-delta / lhns.temperature(t))

    monkeypatch.setattr(lhns_module.random, "random", lambda: p - 1e-9)
    assert lhns.simulated_annealing(worse, t) == (True, False)
    assert lhns.current_solution is worse

    lhns.current_solution = current
    monkeypatch.setattr(lhns_module.random, "random", lambda: p + 1e-9)
    assert lhns.simulated_annealing(worse, t) == (False, False)
    assert lhns.current_solution is current

    better = Solution().set_scores(-300.0 if minimisation else -100.0)
    assert lhns.simulated_annealing(better, t) == (True, True)
    assert lhns.current_solution is better


def test_vns_ratio_adapts_on_accept_and_reject():
    lhns = LHNS(BBOB_SBOX(), Dummy_LLM(), "vns", ini_ratio=0.1)
    assert lhns.ratio == 0.1
    for expected in [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 0.1, 0.2]:
        lhns.update_ratio(accepted=False)
        assert lhns.ratio == expected
    lhns.update_ratio(accepted=True)
    assert lhns.ratio == 0.1


def test_vns_run_uses_the_adaptive_ratio(monkeypatch):
    # Fitness (maximisation): 10, then a rejected step, a failed LLM step
    # (LLM calls 3-7, also a rejection), then better: r = 0.1, 0.2, 0.3,
    # back to 0.1.
    problem = NewObjectProblem([10.0, -1e9, 20.0, -1e9])
    llm = FlakyLLM(failing_calls=range(3, 8))
    lhns = LHNS(problem, llm, "vns", budget=6, minimisation=False)
    ratios = _record_ratios(lhns, monkeypatch)
    lhns.run()
    assert ratios == [0.1, 0.2, 0.3, 0.1, 0.2]
    assert problem.calls == 5


def test_run_uses_the_evaluated_solution():
    # Problems that evaluate in a subprocess return a new object; the
    # current solution must move to the evaluated (better) candidate.
    problem = NewObjectProblem([1.0, 2.0, 3.0, 4.0])
    llm = CodeLLM()
    lhns = LHNS(problem, llm, "vns", budget=4, minimisation=False)
    best = lhns.run()
    assert lhns.current_solution.fitness == 4.0
    assert best.fitness == 4.0
    # Each destroy-repair prompt starts from the previous candidate.
    assert "desc 1" in llm.prompts[1] and "desc 3" in llm.prompts[3]


@pytest.mark.parametrize("r", [0.3, 1.0])
def test_destroy_code_draws_ceil_r_n_lines(monkeypatch, r):
    lhns = LHNS(BBOB_SBOX(), Dummy_LLM(), "vns")
    drawn = {}
    original = lhns_module.random.choices

    def recording(population, k):
        drawn["k"], drawn["n"] = k, len(population)
        return original(population, k=k)

    monkeypatch.setattr(lhns_module.random, "choices", recording)
    _, k = lhns.destroy_code(r, Solution(code=QUADRATIC))
    assert drawn["n"] == 5  # content lines: not blank/def/class/import/comment
    assert k == drawn["k"] == math.ceil(r * 5)


def test_destroy_code_deletes_by_index_and_keeps_structure(monkeypatch):
    lhns = LHNS(BBOB_SBOX(), Dummy_LLM(), "vns")
    # Draw every content line once (with replacement in general).
    monkeypatch.setattr(
        lhns_module.random, "choices", lambda population, k: list(population)
    )
    destroyed, k = lhns.destroy_code(1.0, Solution(code=QUADRATIC))
    assert k == 5
    remaining = destroyed.split("\n")
    # The line with trailing whitespace is deleted too.
    assert "        if determinant < 0:   " not in remaining
    # def, class and import lines are kept; comments are always dropped.
    for kept in [
        "import math",
        "from numpy import sqrt",
        "class Roots:",
        "    def __call__(self, a, b, c):",
    ]:
        assert kept in remaining
    assert "        # the discriminant" not in remaining
    assert not any(line.strip() and "=" in line for line in remaining)


def test_destroy_code_draws_with_replacement():
    random.seed(1)
    lhns = LHNS(BBOB_SBOX(), Dummy_LLM(), "vns")
    code = "\n".join(f"x{i} = {i}" for i in range(200))
    destroyed, k = lhns.destroy_code(1.0, Solution(code=code))
    assert k == 200
    # About 1 - 1/e = 63% of the distinct lines are deleted, not all.
    left = len([line for line in destroyed.split("\n") if line])
    assert 40 < left < 110


def test_mutate_lhns_vns_reports_drawn_count(monkeypatch):
    lhns = LHNS(BBOB_SBOX(), CodeLLM(), "vns")
    lhns.current_solution = Solution(code=QUADRATIC, description="roots")
    lhns.ratio = 0.5
    prompts = []
    monkeypatch.setattr(
        lhns.prompt_generator,
        "get_prompt_destroy_repair",
        lambda individual, code, count: prompts.append(count) or "P",
    )
    new = lhns.mutate_lhns_vns()
    assert prompts == [3]  # ceil(0.5 * 5)
    assert new.code.startswith("x = 1")


def test_mutation_raises_after_5x_tries():
    llm = FlakyLLM(failing_calls=range(1, 100))
    lhns = LHNS(DummyProblem(), llm, "ils", budget=10)
    lhns.current_solution = Solution(code=QUADRATIC)
    with pytest.raises(NoCodeException):
        lhns.mutate_lhns_ils()
    assert llm.attempts == 5


def _stagnating_run(method, monkeypatch, budget=25):
    """Run where every candidate is much worse than the first solution,
    so it is never accepted and never improves."""
    problem = NewObjectProblem([100.0] + [-1e9] * (budget - 1))
    llm = CodeLLM()
    lhns = LHNS(problem, llm, method, budget=budget, minimisation=False)
    return lhns, llm, _record_ratios(lhns, monkeypatch)


def test_ils_restarts_from_best_after_10_non_improving(monkeypatch):
    lhns, llm, ratios = _stagnating_run("ils", monkeypatch)
    o_index = []
    monkeypatch.setattr(
        lhns.prompt_generator,
        "get_prompt_o_index",
        lambda individual: o_index.append(individual.fitness) or "O INDEX",
    )
    lhns.run()
    # Iterations 1-10 do not improve, so iteration 11 perturbs; the
    # perturbation counts as the first of the next 10 (reference).
    perturbed = [i + 1 for i, p in enumerate(llm.prompts[1:]) if p == "O INDEX"]
    assert perturbed == [11, 21]
    assert o_index == [100.0, 100.0]  # the best solution so far
    # ILS destroys with the fixed initial ratio.
    assert set(ratios) == {0.1}


def test_ts_merges_taboo_features_after_10_non_improving(monkeypatch):
    lhns, llm, ratios = _stagnating_run("ts", monkeypatch)
    element = TabooElement("taboo desc", "other code", 0.5, ["feature"])
    monkeypatch.setattr(lhns.taboo_table, "get_distinct_entry", lambda s: element)
    codes = []
    monkeypatch.setattr(
        lhns.prompt_generator,
        "get_prompt_taboo_search",
        lambda individual, code, taboo_element: codes.append(code) or "TABOO",
    )
    lhns.run()
    perturbed = [i + 1 for i, p in enumerate(llm.prompts[1:]) if p == "TABOO"]
    assert perturbed == [11, 21]
    # The current code is merged without destruction (reference p2).
    assert codes[0] == lhns.current_solution.code
    assert set(ratios) == {0.1}


# endregion


class RecordingLogger:
    def __init__(self):
        self.logged = []

    def log_individual(self, solution):
        self.logged.append(solution)


@pytest.mark.parametrize("method", ["vns", "ts"])
def test_llm_failure_costs_one_evaluation_and_the_run_goes_on(method):
    """Reference: a failed candidate (objective None) is rejected and the
    search continues. Calls 2-6 are the 5 tries of the first step."""
    problem = NewObjectProblem([1.0, 2.0, 3.0, 4.0, 5.0])
    problem.logger = RecordingLogger()
    llm = FlakyLLM(failing_calls=range(2, 7))
    lhns = LHNS(problem, llm, method, budget=5, minimisation=False)
    best = lhns.run()
    assert problem.calls == 4  # initial + 3 steps; 1 step failed
    failed = [s for s in problem.logger.logged if s.code == ""]
    assert len(failed) == 1 and failed[0].fitness == float("-inf")
    assert "LLM failure" in failed[0].feedback
    assert best.fitness == 4.0  # the search went on after the failure


def test_failed_initial_generation_is_retried_within_budget():
    problem = NewObjectProblem([1.0, 2.0])
    llm = FlakyLLM(failing_calls=range(1, 6))  # the first i1 fails 5 times
    lhns = LHNS(problem, llm, "vns", budget=3, minimisation=False)
    best = lhns.run()
    assert problem.calls == 2  # one evaluation went to the failed i1
    assert best.fitness == 2.0


def test_all_failing_llm_ends_after_budget():
    problem = NewObjectProblem([1.0])
    llm = FlakyLLM(failing_calls=range(1, 1000))
    lhns = LHNS(problem, llm, "vns", budget=4, minimisation=False)
    best = lhns.run()
    assert problem.calls == 0
    assert llm.attempts == 4 * 5
    assert not best.fitness_is_valid()
