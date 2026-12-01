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
    test_cases = [
        {
            "old": Solution("inf1", "inf1", "inf1"),
            "new": Solution("inf2", "inf2", "inf2"),
        },
        {"old": Solution("fin", "fin", "fin"), "new": Solution("inf", "inf", "inf")},
        {"old": Solution("inf", "inf", "inf"), "new": Solution("fin", "fin", "fin")},
    ]
    test_cases[0]["old"].fitness = float("inf")
    test_cases[0]["new"].fitness = float("inf")

    test_cases[1]["old"].fitness = float("inf")
    test_cases[1]["new"].fitness = 5.0

    test_cases[2]["old"].fitness = 10.0
    test_cases[2]["new"].fitness = float("inf")

    dllm = Dummy_LLM()
    problem = BBOB_SBOX()
    lhns = LHNS(problem, dllm, method="vns")

    for index, test in enumerate(test_cases):
        lhns.current_solution = test["old"]
        print(f"Old Fitness: {test['old'].fitness}, new fitness: {test['new'].fitness}")
        match index:
            case 0:
                lhns.simulated_annealing(test["new"], 10)
                assert lhns.current_solution.id in [
                    test["new"].id,
                    test["old"].id,
                ]  # Randomly selects when both have fitness infinity.
            case 1:
                lhns.simulated_annealing(test["new"], 10)
                assert (
                    lhns.current_solution.id == test["new"].id
                )  # Always picks valid fitness over invalid fitness.
            case 2:
                lhns.simulated_annealing(test["new"], 10)
                assert (
                    lhns.current_solution.id == test["old"].id
                )  # Always picks valid fitness over invalid fitness.


def test_taboo_table_rejects_unfit_solutions():
    tt = TabooTable(size=10, minimisation=True)
    solution1 = Solution(
        "import Foundation", "Library Import", "Imports foundation Library"
    )
    solution1.set_scores(float("-inf"), feedback="Nothing implemented")
    solution2 = Solution(
        "import Foundations", "Library Import", "Imports foundation Library"
    )
    solution2.set_scores(
        float("inf"), feedback="Nothing implemented 'Foundations' library not found."
    )
    tt.update_taboo_search_table(solution1, solution2)
    assert len(tt.taboo_table) == 0


def test_taboo_table_maintains_order():
    # Ascending in minimisation.
    tt = TabooTable(size=10, minimisation=True)
    prev = Solution()
    prev.set_scores(6)
    for _ in range(10):
        next = Solution()
        next.set_scores(random.random() * 10)
        tt.update_taboo_search_table(next, prev)
        prev = next

    for i in range(1, 10):
        assert tt.taboo_table[i - 1].fitness < tt.taboo_table[i].fitness

    for _ in range(11):
        next = Solution()
        next.set_scores(-10 + (random.random() * 10))
        tt.update_taboo_search_table(next, prev)
        prev = next

    print(f"{tt.taboo_table[0].fitness:.2f}", end="\t")
    for i in range(1, 10):
        print(f"{tt.taboo_table[i].fitness:.2f}", end="\t")
        assert tt.taboo_table[i - 1].fitness < tt.taboo_table[i].fitness
        assert -10 < tt.taboo_table[i].fitness < 0

    # Descending in maximisation.
    tt = TabooTable(size=10, minimisation=False)
    prev = Solution()
    prev.set_scores(6)
    for _ in range(10):
        next = Solution()
        next.set_scores(random.random() * 10)
        tt.update_taboo_search_table(next, prev)
        prev = next

    for i in range(1, 10):
        assert tt.taboo_table[i - 1].fitness > tt.taboo_table[i].fitness

    for _ in range(11):
        next = Solution()
        next.set_scores(10 + (random.random() * 10))
        tt.update_taboo_search_table(next, prev)
        prev = next

    print(f"{tt.taboo_table[0].fitness:.2f}", end="\t")
    for i in range(1, 10):
        print(f"{tt.taboo_table[i].fitness:.2f}", end="\t")
        assert tt.taboo_table[i - 1].fitness > tt.taboo_table[i].fitness
        assert 10 < tt.taboo_table[i].fitness < 20


def test_taboo_feature_works():
    sol1 = Solution(
        '''

import numpy as np
from scipy.special import hermite
from scipy.optimize import minimize
import math

class FourierCandidate:
    def __init__(self, n_terms: int, best_known_configuration: list[float] | None = None):
        """
        Initializes the FourierCandidate with the number of terms and an optional initial configuration.
        """
        self.n_terms = n_terms
        self.best_known_configuration = best_known_configuration
        self.bounds = self._define_bounds()  # Define bounds for each coefficient

    def _define_bounds(self):
         """
         Defines bounds for each coefficient to guide the optimization.
         The first coefficient is encouraged to be negative.
         The last coefficient is forced to be positive.
         Other coefficients have relatively wide bounds centered around zero.
         """
         bounds = [(-1, 1)]  # c[0] has a negative bias

         for _ in range(1, self.n_terms - 1):
             bounds.append((-0.5, 0.5))  # Other coefficients are close to zero

         bounds.append((0.0001, 1))  # Last coefficient is positive and small

         return bounds

    def __call__(self):
        """
        Generates K coefficients for Hermite polynomials and optimizes them to minimize the target function.
        """
        initial_guess = self._generate_initial_guess()

        # Optimization using minimize with constraints
        result = minimize(self._objective_function, initial_guess,
                        method='SLSQP',  # or 'trust-constr'
                        bounds=self.bounds,
                        constraints=({'type': 'ineq', 'fun': lambda x: self._p_at_large_positive(x)}),
                        options={'maxiter': 1000})  # Adjust maxiter as needed

        if result.success:
            return result.x.tolist()
        else:
            print("Warning: Optimization failed. Returning initial guess.")
            return initial_guess.tolist()

    def _generate_initial_guess(self):
        """
        Generates an initial guess for the coefficients, potentially using the best-known configuration if available.
        """
        if self.best_known_configuration is not None and len(self.best_known_configuration) == self.n_terms:
            return np.array(self.best_known_configuration)
        else:
            # Sample random coefficients within the defined bounds
            initial_guess = np.array([np.random.uniform(b[0], b[1]) for b in self.bounds])
            return initial_guess


    def _objective_function(self, coefficients):
        """
        Defines the objective function to minimize: r_max^2 / (2*pi).
        """
        r_max = self._find_r_max(coefficients)
        return r_max**2 / (2 * np.pi)

    def _p_x(self, x, coefficients):
        """
        Calculates P(x) = sum_{k=0..K-1} c[k] * H_{4k}(x).
        """
        p_x = 0
        for k, c in enumerate(coefficients):
            p_x += c * hermite(4 * k)(x)
        return p_x

    def _f_x(self, x, coefficients):
        """
        Calculates f(x) = P(x) * exp(-pi * x^2).
        """
        return self._p_x(x, coefficients) * np.exp(-np.pi * x**2)

    def _find_r_max(self, coefficients):
        """
        Finds r_max such that f(r_max) = max(f(x)) for x in [0, inf).
        """
        # Use a simple grid search to find r_max (can be replaced with a more efficient method)
        x_values = np.linspace(0, 5, 500)  # Search up to x=5
        f_values = self._f_x(x_values, coefficients)
        r_max_index = np.argmax(f_values)
        r_max = x_values[r_max_index]
        return r_max

    def _p_at_large_positive(self, coefficients):
        """
        Constraint: Enforces P(x) >= 0 for large |x| (e.g., x=10).
        This ensures that the polynomial doesn't become negative for large x.
        """
        x_large = 10  # Large x value
        return self._p_x(x_large, coefficients)
''',
        "FourierCandidate",
        "Optimizes Hermite polynomial coefficients using a combination of constrained random sampling and gradient descent to minimize\
         the target function while satisfying constraints.",
    )
    sol1.set_scores(10.6, "Fitness score is 10.6, try improving the solution.")

    sol2 = Solution(
        '''
import numpy as np
from scipy.special import hermite
from scipy.optimize import minimize
import math

class FourierCandidate:
    def __init__(self, n_terms: int, best_known_configuration: list[float] | None = None):
        """
        Initializes the FourierCandidate with the number of terms and an optional initial configuration.
        """
        self.n_terms = n_terms
        self.best_known_configuration = best_known_configuration
        self.bounds = self._define_bounds()  # Define bounds for each coefficient

    def _define_bounds(self):
         """
         Defines bounds for each coefficient to guide the optimization.
         The first coefficient is encouraged to be negative.
         The last coefficient is forced to be positive.
         Other coefficients have relatively wide bounds centered around zero.
         """
         bounds = [(-1, -0.0001)]  # c[0] is negative

         for _ in range(1, self.n_terms - 1):
             bounds.append((-0.5, 0.5))  # Other coefficients are close to zero

         bounds.append((0.0001, 1))  # Last coefficient is positive and small

         return bounds

    def __call__(self):
        """
        Generates K coefficients for Hermite polynomials and optimizes them to minimize the target function.
        """
        initial_guess = self._generate_initial_guess()

        # Optimization using minimize with constraints
        result = minimize(self._objective_function, initial_guess,
                        method='Nelder-Mead',  # Gradient-free method
                        bounds=self.bounds,
                        options={'maxiter': 1000, 'adaptive': True})  # Adjust maxiter as needed

        if result.success:
            return result.x.tolist()
        else:
            print("Warning: Optimization failed. Returning initial guess.")
            return initial_guess.tolist()

    def _generate_initial_guess(self):
        """
        Generates an initial guess for the coefficients, potentially using the best-known configuration if available.
        """
        if self.best_known_configuration is not None and len(self.best_known_configuration) == self.n_terms:
            return np.array(self.best_known_configuration)
        else:
            # Sample random coefficients within the defined bounds
            initial_guess = np.array([np.random.uniform(b[0], b[1]) for b in self.bounds])
            return initial_guess


    def _objective_function(self, coefficients):
        """
        Defines the objective function to minimize: r_max^2 / (2*pi).
        Adds a penalty if P(0) is not negative.
        """
        r_max = self._find_r_max(coefficients)
        objective_value = r_max**2 / (2 * np.pi)

        # Add penalty if P(0) is not negative
        p_0 = self._p_x(0, coefficients)
        if p_0 >= 0:
            penalty = 1000 * p_0  # Large penalty
            objective_value += penalty

        # Add penalty if P(x) is negative for large x
        p_large = self._p_at_large_positive(coefficients)
        if p_large < 0:
            penalty = 1000 * abs(p_large)
            objective_value += penalty
        return objective_value

    def _p_x(self, x, coefficients):
        """
        Calculates P(x) = sum_{k=0..K-1} c[k] * H_{4k}(x).
        """
        p_x = 0
        for k, c in enumerate(coefficients):
            p_x += c * hermite(4 * k)(x)
        return p_x

    def _f_x(self, x, coefficients):
        """
        Calculates f(x) = P(x) * exp(-pi * x^2).
        """
        return self._p_x(x, coefficients) * np.exp(-np.pi * x**2)

    def _find_r_max(self, coefficients):
        """
        Finds r_max such that f(r_max) = max(f(x)) for x in [0, inf).
        """
        # Use a simple grid search to find r_max (can be replaced with a more efficient method)
        x_values = np.linspace(0, 5, 500)  # Search up to x=5
        f_values = self._f_x(x_values, coefficients)
        r_max_index = np.argmax(f_values)
        r_max = x_values[r_max_index]
        return r_max

    def _p_at_large_positive(self, coefficients):
        """
        Constraint: Enforces P(x) >= 0 for large |x| (e.g., x=10).
        This ensures that the polynomial doesn't become negative for large x.
        """
        x_large = 10  # Large x value
        return self._p_x(x_large, coefficients)
''',
        "FourierCandidate",
        "Optimizes Hermite polynomial coefficients using a gradient-free method with adaptive bounds and a penalty for violating P(0) < 0 to minimize the target function while satisfying constraints.",
    )
    sol2.set_scores(8.8, "Fitness is 8.8, try bigger mutations.")

    tt = TabooTable(10, minimisation=True)
    tt.update_taboo_search_table(sol1, sol2)
    print(tt.taboo_table[0].code_feature)
    assert tt.taboo_table[0].code_feature != ""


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


def test_log_best_solution():
    # Maximisation
    lhns = LHNS(BBOB_SBOX(), Dummy_LLM(), "vns")
    a = Solution()

    old = lhns.best_solution
    new = a

    ## log_best_solutions blindly updates to latest solution when both new and old solutions have |fitness| = ∞
    lhns._log_best_solution(a)
    assert lhns.best_solution == new
    assert lhns.best_solution.id != old

    b = Solution()
    b.set_scores(10, "nada")

    old = new
    new = b

    ## log_best_solutions selects solution with any score, over ∞ score.
    lhns._log_best_solution(b)
    assert lhns.best_solution == new
    assert lhns.best_solution != old

    ## log_best_solution selects better solution even when current solution has |fitness| < ∞.
    c = Solution()
    c.set_scores(15, "nada")

    old = b
    new = c

    lhns._log_best_solution(c)
    assert lhns.best_solution == new
    assert lhns.best_solution != old

    # Minimisation
    lhns = LHNS(BBOB_SBOX(), Dummy_LLM(), "vns", minimisation=True)
    a = Solution()

    old = lhns.best_solution
    new = a

    ## log_best_solutions blindly updates to latest solution when both new and old solutions have |fitness| = ∞
    lhns._log_best_solution(a)
    assert lhns.best_solution == new
    assert lhns.best_solution.id != old

    b = Solution()
    b.set_scores(10, "nada")

    old = new
    new = b

    ## log_best_solutions selects solution with any score, over ∞ score.
    lhns._log_best_solution(b)
    assert lhns.best_solution == new
    assert lhns.best_solution != old

    ## log_best_solution selects better solution even when current solution has |fitness| < ∞.
    c = Solution()
    c.set_scores(5, "nada")

    old = b
    new = c

    lhns._log_best_solution(c)
    assert lhns.best_solution == new
    assert lhns.best_solution != old

    # log_best_solution doesn't degenerate into wrong direction of optimality.
    d = Solution()
    d.set_scores(15, "nada")

    old = new
    new = d

    lhns._log_best_solution(c)
    assert lhns.best_solution != new
    assert lhns.best_solution == old


def test_simulated_annealing_picks_optimal_solution():
    # Maximisation
    lhns = LHNS(BBOB_SBOX(), Dummy_LLM(), "vns")

    lhns.current_solution.set_scores(10)
    next_solution = Solution()
    next_solution.set_scores(15)

    old_id = lhns.current_solution.id
    new_id = next_solution.id

    lhns.simulated_annealing(next_solution, 1)

    assert new_id == lhns.current_solution.id
    assert old_id != lhns.current_solution.id

    # Minimisation
    lhns = LHNS(BBOB_SBOX(), Dummy_LLM(), "vns", minimisation=True)

    lhns.current_solution.set_scores(10)
    next_solution = Solution()
    next_solution.set_scores(5)

    old_id = lhns.current_solution.id
    new_id = next_solution.id

    lhns.simulated_annealing(next_solution, 1)

    assert new_id == lhns.current_solution.id
    assert old_id != lhns.current_solution.id


def test_initialise_stops_execution_on_5x_failure(monkeypatch):
    def failure_of_a_sample_solution():
        raise TypeError

    lhns = LHNS(BBOB_SBOX(), Dummy_LLM(), "ts")
    monkeypatch.setattr(Dummy_LLM, "sample_solution", failure_of_a_sample_solution)

    with pytest.raises(Exception):
        lhns.initialise()


def test_initialise_returns_intial_operation(monkeypatch):
    code = """
def HelloWorld():
    print("Hello, there.")
"""

    def fake_sample_solution(self, messages):
        return Solution(code, "HelloWorld", "Greets you.")

    monkeypatch.setattr(Dummy_LLM, "sample_solution", fake_sample_solution)

    lhns = LHNS(BBOB_SBOX(), Dummy_LLM(), "vns")

    lhns.initialise()

    assert lhns.current_solution.code == code
    assert lhns.current_solution.name == "HelloWorld"
    assert lhns.current_solution.description == "Greets you."


def test_evaluate_returns_on_success_and_logs_best_solution(monkeypatch):

    def evaluate(solution: Solution):
        solution.set_scores(10.6, "The algorithm scored 10.6, best known score is 9.8")
        return solution

    lhns = LHNS(DummyProblem(), Dummy_LLM(), "vns")
    monkeypatch.setattr(lhns.problem, "evaluate", evaluate)

    solution = Solution()
    solution = lhns.evaluate(solution)

    assert solution.fitness == 10.6
    assert solution.feedback == "The algorithm scored 10.6, best known score is 9.8"

    assert lhns.best_solution.fitness == 10.6
    assert (
        lhns.best_solution.feedback
        == "The algorithm scored 10.6, best known score is 9.8"
    )


def test_evaluate_returns_unmutated_on_failure(monkeypatch):

    def evaluate(solution: Solution):
        return None

    lhns = LHNS(DummyProblem(), Dummy_LLM(), "vns")
    monkeypatch.setattr(lhns.problem, "evaluate", evaluate)

    solution = Solution()
    new_solution = lhns.evaluate(solution)

    assert solution == new_solution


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
    # Fitness (maximisation): 10, then never better and too much worse to
    # be accepted, then better: r = 0.1, 0.2, 0.3, back to 0.1.
    problem = NewObjectProblem([10.0, -1e9, -1e9, 20.0, -1e9])
    lhns = LHNS(problem, CodeLLM(), "vns", budget=6, minimisation=False)
    ratios = []
    original = lhns.destroy_code

    def recording(r, solution):
        ratios.append(r)
        return original(r, solution)

    monkeypatch.setattr(lhns, "destroy_code", recording)
    lhns.run()
    assert ratios == [0.1, 0.2, 0.3, 0.1, 0.2]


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


def test_extract_executable_lines():
    lhns = LHNS(BBOB_SBOX(), Dummy_LLM(), "vns")
    data = lhns._extract_executable_lines_with_indices(QUADRATIC)
    lines = QUADRATIC.split("\n")
    # Content lines: not blank, def/class/import or comment lines.
    assert [i for i, _ in data] == [4, 8, 9, 10, 11]
    # Lines are returned as written (trailing whitespace included).
    assert data[2] == (9, lines[9])
    assert lines[9].endswith("   ")


@pytest.mark.parametrize("r", [0.1, 0.3, 0.5, 1.0])
def test_destroy_code_draws_ceil_r_n_lines(monkeypatch, r):
    lhns = LHNS(BBOB_SBOX(), Dummy_LLM(), "vns")
    drawn = {}
    original = lhns_module.random.choices

    def recording(population, k):
        drawn["k"], drawn["n"] = k, len(population)
        return original(population, k=k)

    monkeypatch.setattr(lhns_module.random, "choices", recording)
    _, k = lhns.destroy_code(r, Solution(code=QUADRATIC))
    assert drawn["n"] == 5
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


@pytest.mark.parametrize("method", ["vns", "ils", "ts"])
def test_mutations_raise_after_5x_tries(monkeypatch, method):
    counter = 0

    def fake_sample_solution(message):
        nonlocal counter
        counter += 1
        raise NoCodeException

    lhns = LHNS(DummyProblem(), Dummy_LLM(), method, budget=10)
    lhns.current_solution = Solution(code=QUADRATIC)
    monkeypatch.setattr(lhns.llm, "sample_solution", fake_sample_solution)
    with pytest.raises(NoCodeException):
        getattr(lhns, f"mutate_lhns_{method}")()
    assert counter == 5


def _stagnating_run(method, monkeypatch, budget=25):
    """Run where every candidate is much worse than the first solution,
    so it is never accepted and never improves."""
    problem = NewObjectProblem([100.0] + [-1e9] * (budget - 1))
    llm = CodeLLM()
    lhns = LHNS(problem, llm, method, budget=budget, minimisation=False)
    ratios = []
    original = lhns.destroy_code
    monkeypatch.setattr(
        lhns, "destroy_code", lambda r, s: ratios.append(r) or original(r, s)
    )
    return lhns, llm, ratios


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


class RecordingLogger:
    def __init__(self):
        self.logged = []

    def log_individual(self, solution):
        self.logged.append(solution)


@pytest.mark.parametrize("method", ["vns", "ils", "ts"])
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


def test_llm_failure_is_a_rejection_for_vns(monkeypatch):
    problem = NewObjectProblem([10.0, -1e9])
    llm = FlakyLLM(failing_calls=range(2, 7))
    lhns = LHNS(problem, llm, "vns", budget=3, minimisation=False)
    ratios = []
    original = lhns.destroy_code

    def recording(r, solution):
        ratios.append(r)
        return original(r, solution)

    monkeypatch.setattr(lhns, "destroy_code", recording)
    lhns.run()
    # Failed step at r = 0.1 (rejected), then r = 0.2.
    assert ratios == [0.1, 0.2]
    assert lhns.current_solution.fitness == 10.0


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
