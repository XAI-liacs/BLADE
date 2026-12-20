import random
from typing import Any, Optional

import numpy as np

from iohblade.fitness import Fitness
from iohblade.llm import Dummy_LLM
from iohblade.methods import MoEH_Method
from iohblade.methods.moeh_method.population import Population
from iohblade.methods.moeh_method.prompts import MoEH_Prompts
from iohblade.problem import Problem
from iohblade.solution import Solution


# region Helper Classes.
class DummyProblem(Problem):
    def evaluate(self, solution: Solution):
        solution.set_scores(float("nan"), "Invalid solution for invalid problem.")
        return solution

    def __call__(self, solution: Solution, logger=None) -> Solution:
        solution = self.evaluate(solution)
        return solution

    def test(self, solution: Solution):
        return self.evaluate(solution)

    def to_dict(self):
        dictionary = self.__dict__.copy()
        return dictionary

    def get_config(self) -> dict[str, Any]:
        return {
            "tags": "bruh",
            "name": "Baka Mendo",
            "prompt": self.get_prompt(),
            "minimisation": True,
            "evaluator": """    def evaluate(self, solution: Solution):
        solution.set_scores(float('nan'), 'Invalid solution for invalid problem.')
        return solution""",
            "config": {},
        }


class DummyProblemWorks(Problem):
    def __init__(
        self,
        objectives: Optional[list[str]] = None,
        minimisation=True,
        failure_rate=0.0,
    ):
        super().__init__()
        self.iteration = 0
        self.objectives = objectives
        self.minimisation = minimisation
        self.all_scores = []
        self.failure_rate = failure_rate
        self.example_prompt = """
Respond in the following format:
**Description**: A short BBoB solver.
**Code**:
```python
    import numpy as np

    class RandomOptimizer:
        def __init__(self, budget=10000, seed=None):
            self.budget = budget
            self.rng = np.random.default_rng(seed)

        def optimize(self, problem):
            best_x = None
            best_y = np.inf
            for _ in range(self.budget):
                x = self.rng.uniform(problem.lower_bounds,
                                     problem.upper_bounds)
                y = problem(x)
                if y < best_y:
                    best_y = y
                    best_x = x.copy()
            return best_x, best_y
```
        """

    def evaluate(self, solution: Solution):
        if self.objectives:
            score = {}
            for obj in self.objectives:
                score[obj] = (
                    1 / (1 + np.e ** ((-self.iteration / 4) + 10)) * random.random()
                )
            if random.random() < self.failure_rate:
                score = None
            score = Fitness(score)
            self.all_scores.append(score)
            solution.set_scores(score, f"Scored {score}.")
            self.iteration += 1
            return solution
        score = 1 / (1 + np.e ** ((-self.iteration / 4) + 10)) * random.random()
        if random.random() < self.failure_rate:
            score = ((-1) ** int(not self.minimisation)) * float("inf")
        self.all_scores.append(score)
        solution.set_scores(score, f"Scored {score}, best known 1.0.")
        self.iteration += 1
        return solution

    def __call__(self, solution: Solution, logger=None) -> Solution:
        solution = self.evaluate(solution)
        return solution

    def test(self, solution: Solution):
        return self.evaluate(solution)

    def to_dict(self):
        dictionary = self.__dict__.copy()
        return dictionary

    def get_config(self) -> dict[str, Any]:
        return {
            "tags": "bruh",
            "name": "Baka Mendo",
            "prompt": self.get_prompt(),
            "minimisation": self.minimisation,
            "evaluator": """    def evaluate(self, solution: Solution):
        score = 1 / (np.e ** ((-self.iteration / 10) - 10))
        solution.set_scores(score, f'Scored {score}, best known 1.0.')
        self.iteration += 1
        return solution""",
            "config": {},
        }


# endregion

# region Prompt:
_EXAMPLE = "class Optimiser:\n    def __call__(self, f):\n        return f(0)\n"
_FORMAT = "# Description: <text>\n# Code:\n```python\n<code>\n```\n"


def _scored_solution(code, description, fitness):
    solution = Solution(code=code, description=description)
    solution.set_scores(fitness, f"Scored {fitness}.")
    return solution


def test_prompts_contain_their_parts():
    assert MoEH_Prompts.get_prompt_i1("TASK", _EXAMPLE, _FORMAT) == (
        "TASK\n" + _EXAMPLE + "\n" + _FORMAT
    )

    a = _scored_solution("class A:\n    pass\n", "First approach.", 0.83)
    b = _scored_solution("class B:\n    pass\n", "Second approach.", 0.12)
    prompt = MoEH_Prompts.get_prompt_e2(_EXAMPLE, _FORMAT, [a, b])
    for part in (a.code, b.code, a.description, b.description, _EXAMPLE, _FORMAT):
        assert part in prompt

    for get_prompt, marker in [
        (MoEH_Prompts.get_prompt_m1, "modified version of the provided algorithm"),
        (MoEH_Prompts.get_prompt_m2, "a new algorithm that has different parameter"),
    ]:
        prompt = get_prompt(_EXAMPLE, _FORMAT, a)
        for part in (a.code, a.description, _EXAMPLE, _FORMAT, marker):
            assert part in prompt


# endregion


# region Population
def _population(fitnesses, minimisation=True, codes=None):
    p = Population(len(fitnesses), minimisation)
    codes = codes or ["ABC", "ACD", "DEF", "FPG", "GHI", "JKL", "MNO", "PQR"]
    for code, fitness in zip(codes, fitnesses):
        s = Solution(code)
        s.set_scores(fitness, "test")
        p.append(s)
    return p


def test_population_matrix_follows_the_direction():
    assert Population(10, True)._get_delta_domination_matrix().shape == (0, 0)

    p = _population([8, 2, 4, 1])
    expected = [[0, 0, 0, 0], [-1, 0, -1, 0], [-1, 0, 0, 0], [-1, -1, -1, 0]]
    assert p._get_delta_domination_matrix().tolist() == expected

    p.minimisation = False
    expected = [[0, -1, -1, -1], [0, 0, 0, -1], [0, -1, 0, -1], [0, 0, 0, 0]]
    assert p._get_delta_domination_matrix().tolist() == expected


def test_population_matrix_compares_whole_programs(monkeypatch):
    """codebleu wants a list of references per candidate; given a bare
    string it compared single characters, so every pair scored about 0.
    The grammar must come with the installed package: a download at first
    use failed on CI runners without (working) network."""
    import codebleu.syntax_match

    def no_download(lang):
        raise AssertionError("downloaded grammar requested")

    monkeypatch.setattr(codebleu.syntax_match, "get_tree_sitter_language", no_download)
    same_shape_a = "def f(x):\n    y = x + 1\n    return y * 2\n"
    same_shape_b = "def f(x):\n    y = x + 3\n    return y * 2\n"
    other = (
        "import numpy as np\n\nclass A:\n"
        "    def __call__(self, f):\n        return np.zeros(3)\n"
    )
    p = _population([1, 2, 3], codes=[same_shape_a, same_shape_b, other])
    m = p._get_delta_domination_matrix()
    assert m[0, 1] == -1.0  # same syntax tree
    assert m[0, 2] == 0.0  # no shared subtree
    assert m[1, 0] == 0.0  # dominated


def test_parent_selection_picks_distinct_parents():
    assert Population(10, True).parent_selection(4) == []
    selected = _population([8, 2, 4, 1]).parent_selection(2, True)
    assert len(selected) == 2
    assert selected[0].code != selected[1].code


def test_population_management_sorts_by_direction():
    Population(10, False).population_management(test=True)  # empty: no error
    p = _population([2 ** (8 - i) for i in range(8)], minimisation=False)
    fitnesses = [s.fitness for s in p.population_management(test=True)]
    assert fitnesses == sorted(fitnesses, reverse=True)
    p.minimisation = True
    fitnesses = [s.fitness for s in p.population_management(True)]
    assert fitnesses == sorted(fitnesses)


def test_get_best_handles_scalars():
    assert Population(10, True).get_best() == []
    p = _population([2 ** (8 - i) for i in range(8)])
    assert [s.fitness for s in p.get_best()] == [2]
    p.minimisation = False
    assert [s.fitness for s in p.get_best()] == [256]


def test_get_best_handles_vectors():
    p = Population(10, True)
    problem = DummyProblemWorks(objectives=["Distance", "Fitness"])
    np.random.seed(69)
    choices = range(ord("a"), ord("z") + 1)
    for i in range(10):
        code = "".join([chr(np.random.choice(choices)) for _ in range(4)])
        s = Solution(code=code)
        s = problem(s)
        p.append(s)

    front = p.get_best()

    for front_member in front:
        for ordinary_member in p._population:
            assert front_member.fitness <= ordinary_member.fitness

    p.minimisation = False

    front = p.get_best()

    for front_member in front:
        for ordinary_member in p._population:
            assert front_member.fitness >= ordinary_member.fitness


# endregion


def test_algorithm_fails_gracefully():
    moeh = MoEH_Method(
        llm=Dummy_LLM(),
        budget=10,
        population_size=2,
        iterations=2,
        use_e2_operator=True,
        use_m1_operator=True,
        use_m2_operator=True,
        minimisation=True,
    )
    assert len(moeh(DummyProblem())) == 0
