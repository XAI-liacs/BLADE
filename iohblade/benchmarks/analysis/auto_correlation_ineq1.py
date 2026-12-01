import inspect
from typing import Any

import numpy as np

from iohblade.benchmarks.analysis.auto_correlation_base_spec import AutoCorrBaseSpec
from iohblade.problem import Problem
from iohblade.solution import Solution
from iohblade.tags import Benchmark, PrimaryCategories, StructureTag


class AutoCorrIneq1(AutoCorrBaseSpec, Problem):
    r"""
    Auto Correlation Inequality 1:
        Takes 0 arugements, instantiates evaluator and base class with appropritate
        functionality.
        Optimisation:
            \[\min \max_t frac{(f*f)(t)}{(\int f)^2}\]
        Best known score with 600 bins: C₁ <= 1.503953 (AlphaEvolve's
        600-cell construction, arXiv:2511.02864 Fig. 3); first AlphaEvolve
        result 1.5053, previously 1.5098. Constructions with more cells reach
        1.50266 (Tao's optimizationproblems, constant 1a), not scorable here.
    """

    def __init__(
        self,
        best_known: float = 1.503953,
        best_solution: list[float] | None = None,
        eval_timeout: int = 600,
    ):
        """Initialisation of Auto Correlation Inequality 1, sets task_name, n_bins = know benchmark configuration.

        Args:
            `best_known : float`: Set the best known evalution of Auto Correlation 1.
            `best_solution: list[float]`: Pass best known solution to LLM's solution as a base configuration.
        """
        AutoCorrBaseSpec.__init__(
            self,
            task_name="auto_corr_ineq_1",
            n_bins=600,
            best_known=best_known,
            best_solution=best_solution,
        )
        Problem.__init__(self, name=self.task_name, eval_timeout=eval_timeout)

        self.task_prompt = self.make_task_prompt("minimize  max_t (f*f)(t) / (∫ f)^2")
        self.example_prompt = self.make_example_prompt("SignalCandidate")
        self.format_prompt = self.make_format_prompt()
        self.dependencies += [
            "scipy"
        ]  # Allow scipy to be accessed in the isolate environment.

        self.minimisation = (
            True  # Provide tool to instantiate LLaMEA with appropritate max/min
        )

    def evaluate(self, solution: Solution) -> Solution:
        code = solution.code

        try:
            f, err = self._get_time_series(code, solution.name)
            if err is not None:
                raise err
        except Exception as e:
            solution = solution.set_scores(float("inf"), f"exec-error {e}", e)
            return solution

        try:
            if f.ndim != 1 or f.size != self.n_bins:
                raise ValueError(f"f must be 1D with length N={self.n_bins}")
            if not np.all(np.isfinite(f)):
                raise ValueError("f must contain only finite values (no nan/inf)")
            if self.require_non_negative and np.any(f < 0):
                raise ValueError("C1 requires f ≥ 0")

            f = self._rescaled(f)
            dx = self.dx
            g = dx * np.convolve(f, f, mode="full")
            I = dx * float(np.sum(f))
            if I <= 0:
                raise ValueError("Integral ∫f must be > 0 for C1")

            score = float(np.max(g) / (I * I))  # minimize
            if not np.isfinite(score):
                raise ValueError(f"non-finite ratio {score}")
            solution = solution.set_scores(
                score,
                f"ratio = {score:.6g}"
                + self.best_known_feedback(self.best_known)
                + f"; soln={f}",
            )
        except Exception as e:
            solution = solution.set_scores(float("inf"), f"calc-error {e}", e)
        return solution

    def test(self, solution: Solution) -> Solution:
        return self.evaluate(solution)

    def to_dict(self):
        return self.__dict__

    def get_config(self) -> dict[str, Any]:
        return {
            "tags": [
                PrimaryCategories.BBO,
                Benchmark.ANALYSIS,
                Benchmark.TRENDS,
                StructureTag.TIME_SERIES,
            ],
            "name": "Auto-Correlation 1",
            "prompt": self.get_prompt(),
            "minimisation": self.minimisation,
            "evaluator": inspect.getsource(self.evaluate),
            "config": {
                "dependencies": self.dependencies,
                "imports": self.imports,
                "n_bins": self.n_bins,
            },
        }


if __name__ == "__main__":
    ac1 = AutoCorrIneq1()
    # print(ac1.get_prompt())
    config = ac1.get_config()
    for key, value in config.items():
        print(f"------------------------------{key}------------------------------")
        print(value)
