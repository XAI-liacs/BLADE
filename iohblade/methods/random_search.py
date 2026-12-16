from typing import Any

from ..fitness import is_better
from ..llm import LLM
from ..method import ALL_LANGUAGES, Method, problem_language
from ..problem import Problem


class RandomSearch(Method):
    languages = ALL_LANGUAGES

    def __init__(self, llm: LLM, budget, name="RandomSearch", **kwargs):
        """
        Initializes the LLaMEA algorithm within the benchmarking framework.

        Args:
            llm (LLM): The LLM instance to use for solution generation.
            budget (int): The maximum number of evaluations.
            kwargs: Additional arguments for configuring LLaMEA.
        """
        super().__init__(llm, budget, name)
        self.kwargs = kwargs

    def __call__(self, problem: Problem):
        """
        Executes the evolutionary search process via LLaMEA.

        Returns:
            Solution: The best solution found.
        """
        # Get optimisation direction/ set default as maximisaiton.
        minimization = getattr(problem, "minimisation", False)
        self.minimisation = minimization

        language = problem_language(problem)
        best_solution = None
        for i in range(self.budget):
            solution = self.llm.sample_solution(
                [{"role": "user", "content": problem.get_prompt()}],
                language=language,
            )
            solution = problem(solution)
            # Keep the first solution, then only strict improvements; failed
            # evaluations (non-finite fitness) never replace a valid best.
            if best_solution is None or is_better(
                solution.fitness, best_solution.fitness, self.minimisation
            ):
                best_solution = solution
        return best_solution

    def to_dict(self):
        """
        Returns a dictionary representation of the method including all parameters.

        Returns:
            dict: Dictionary representation of the method.
        """
        return {
            "method_name": self.name if self.name != None else "RandomSearch",
            "budget": self.budget,
        }

    def get_config(self) -> dict[str, Any]:
        config = self.kwargs.copy()
        return {
            "name": "RandomSearch",
            "source": "https://github.com/XAI-liacs/BLADE/blob/main/iohblade/methods/random_search.py",
            "config": config,
        }
