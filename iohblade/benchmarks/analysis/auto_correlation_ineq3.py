import inspect
from typing import Any

import numpy as np

from iohblade.benchmarks.analysis.auto_correlation_base_spec import AutoCorrBaseSpec
from iohblade.problem import Problem
from iohblade.solution import Solution


class AutoCorrIneq3(AutoCorrBaseSpec, Problem):
    r"""
    Auto Correlation Inequality 3:
        Takes 0 arugements, instantiates evaluator and base class with appropritate
        functionality.
        Optimisation (f may take negative values):
            \[\min |\max_t (f*f)(t)| / (∫f)^2 \]
        The absolute value is taken *outside* the max, as in the AlphaEvolve
        paper (C3). Taking it inside, max_t |(f*f)(t)|, is the different
        constant C3'.
        Best known score with 400 bins: C_3 <= 1.454038 (EinsteinArena,
        Mar 2026, reproduced with this evaluator); AlphaEvolve 1.4557,
        previously 1.4581. With more cells the same quantity reaches 1.4491
        (EinsteinArena), not scorable here. Not Tao's constant 1d
        (max_t |f*f|), a different constant.
    """

    def __init__(
        self,
        best_known: float = 1.454038,
        best_solution: list[float] | None = None,
        eval_timeout: int = 600,
    ):
        AutoCorrBaseSpec.__init__(
            self,
            task_name="auto_corr_ineq_3",
            n_bins=400,
            best_known=best_known,
            best_solution=best_solution,
        )
        Problem.__init__(self, name=self.task_name, eval_timeout=eval_timeout)

        self.task_prompt = self.make_task_prompt(
            "minimize  |max_t (f*f)(t)| / (∫ f)^2 (absolute value of the maximum,"
            " not the maximum of the absolute value)"
        )
        self.example_prompt = self.make_example_prompt("SignalCandidate")
        self.format_prompt = self.make_format_prompt()

        self.dependencies += ["scipy"]

        self.minimisation = True

    def evaluate(self, solution: Solution) -> Solution:
        code = solution.code

        try:
            f, err = self._get_time_series(code, name=solution.name)
            if err is not None:
                raise err
        except Exception as e:
            print("\t Exception in `auto_correlation_ineq3.py`, " + e.__repr__())
            solution = solution.set_scores(float("inf"), f"exec-error {e}", e)
            return solution

        try:
            if f.ndim != 1 or f.size != self.n_bins:
                raise ValueError(f"f must be 1D with length N={self.n_bins}")
            if not np.all(np.isfinite(f)):
                raise ValueError("f must contain only finite values (no nan/inf)")

            f = self._rescaled(f)
            dx = self.dx
            g = dx * np.convolve(f, f, mode="full")
            I = dx * float(np.sum(f))
            if I == 0.0:
                raise ValueError("Integral ∫f must be nonzero for C3")

            # C3: |max_t g(t)| / I^2 (abs outside the max, not max |g|).
            score = float(abs(np.max(g)) / (I * I))  # minimize
            if not np.isfinite(score):
                raise ValueError(f"non-finite ratio {score}")
            solution = solution.set_scores(
                score,
                f"ratio = {score:.6g}" + self.best_known_feedback(self.best_known),
            )
        except Exception as e:
            solution = solution.set_scores(float("inf"), f"calc-error {e}", e)
        return solution

    def get_config(self) -> dict[str, Any]:
        from iohblade.tags import Benchmark, PrimaryCategories, StructureTag

        return {
            "tags": [
                PrimaryCategories.BBO,
                Benchmark.ANALYSIS,
                Benchmark.TRENDS,
                StructureTag.TIME_SERIES,
            ],
            "name": "Auto-Correlation 3",
            "prompt": self.get_prompt(),
            "minimisation": self.minimisation,
            "evaluator": inspect.getsource(self.evaluate),
            "config": {
                "dependencies": self.dependencies,
                "imports": self.imports,
                "n_bins": self.n_bins,
            },
        }

    def test(self, solution: Solution) -> Solution:
        return self.evaluate(solution)

    def to_dict(self):
        return self.__dict__


if __name__ == "__main__":
    ac3 = AutoCorrIneq3()
    config = ac3.get_config()
    for key, value in config.items():
        print(f"------------------------------{key}------------------------------")
        print(value)
    import hashlib
    import json

    json_data = json.dumps(
        config,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    config["hash"] = hashlib.sha256(json_data).hexdigest()
    with open("problem.json", "w+") as f:
        f.write(json.dumps(config, indent=4))
