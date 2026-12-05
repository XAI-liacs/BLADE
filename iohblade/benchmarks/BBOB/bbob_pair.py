"""Bi-objective BBOB problem: one optimiser, two landscapes.

The generated optimisation algorithm is scored separately on two BBOB
functions; each objective is the mean AOCC on the instances of one function.
LLaMEA's multi-objective mode (``variant="mo"``) then searches for a Pareto
front of optimisers: specialists for either function and generalists in
between.
"""

from __future__ import annotations

import inspect
import math
import random
import textwrap
from typing import Any, Sequence

import ioh
import numpy as np
from ioh import get_problem
from ioh import logger as ioh_logger

from iohblade.benchmarks.BBOB.bbob_sboxcost import BBOB_SBOX
from iohblade.benchmarks.blackbox import BlackBoxFunction
from iohblade.fitness import Fitness
from iohblade.solution import Solution
from iohblade.utils import OverBudgetException, aoc_logger

#: Packages of the evaluation environment (numpy comes with BLADE). SciPy is
#: included because generated optimisers often use it; the code reaches it as
#: ``scipy`` (e.g. ``scipy.optimize.minimize``), see the task prompt.
DEPENDENCIES = ["pandas==2.2.3", "ioh==0.3.22", "scipy==1.17.1"]

#: Objective names, in the order (function a, function b).
OBJECTIVES = ("obj_a", "obj_b")

#: What the fitness is: both objectives (``"pareto"``, the default), one of
#: them (``"a"``, ``"b"``: single-objective specialist baselines, evaluated
#: on that function only) or their mean (``"mean"``: the scalarised
#: generalist baseline, evaluated on both).
OBJECTIVE_MODES = ("pareto", "a", "b", "mean")

#: Names of the 24 BBOB functions (by function id), only shown to the LLM
#: with ``reveal_functions=True``.
FUNCTION_NAMES = [
    "Sphere function",
    "Separable Ellipsoidal function",
    "Separable Rastrigin function",
    "Büche-Rastrigin function",
    "Linear Slope function",
    "Attractive Sector function",
    "Step Ellipsoidal function",
    "Rosenbrock function",
    "Rotated Rosenbrock function",
    "Ellipsoidal function",
    "Discus function",
    "Bent Cigar function",
    "Sharp Ridge function",
    "Different Powers function",
    "Rastrigin function",
    "Weierstrass function",
    "Schaffer's F7 function",
    "moderately ill-conditioned Schaffer's F7 function",
    "Composite Griewank-Rosenbrock function",
    "Schwefel function",
    "Gallagher's Gaussian 101-me Peaks function",
    "Gallagher's Gaussian 21-hi Peaks function",
    "Katsuura function",
    "Lunacek bi-Rastrigin function",
]


def run_seed(base_seed: int, fid: int, iid: int, dim: int) -> int:
    """The seed of one run: the same for every candidate (common random
    numbers), different for every (function, instance, dimension)."""
    return (base_seed * 1_000_003 + fid * 100_003 + iid * 1_009 + dim) % (2**32)


def _iids(values, default: Sequence[int]) -> list[int]:
    values = default if values is None else values
    iids = [int(i) for i in values]
    if not iids:
        raise ValueError("Each objective needs at least one instance id.")
    return iids


class BBOB_Pair(BBOB_SBOX):
    """Score an optimiser on two BBOB functions as two objectives.

    With ``objective`` other than ``"pareto"`` the same evaluation gives the
    single-objective baselines of the study: ``"a"`` / ``"b"`` score the
    algorithm on one function only (a scalar fitness), ``"mean"`` on both,
    with the mean of the two scores as a scalar fitness (the feedback still
    reports both scores).

    The objectives ``obj_a`` and ``obj_b`` are the mean normalised AOCC
    (in [0, 1], higher is better) of the algorithm on the instances of
    function ``fid_a`` and of function ``fid_b``, over all ``dims``. The
    fitness is a :class:`~iohblade.fitness.Fitness` with these two keys, so
    the problem is meant for multi-objective methods such as
    ``LLaMEA(..., variant="mo")``.

    Every run is seeded (``np.random`` and ``random``) from ``seed`` and the
    (function, instance, dimension), so all candidates see the same random
    numbers; generated code that builds its own unseeded generator remains
    stochastic.

    HPO is not supported.

    Args:
        fid_a (int): BBOB function id of the first objective (1-24).
        fid_b (int): BBOB function id of the second objective (1-24). It may
            equal ``fid_a`` (an identity control); give disjoint instances
            then (the defaults do).
        training_iids_a (list[int] | None): Training instance ids of
            ``fid_a`` (default 1-10).
        test_iids_a (list[int] | None): Test instance ids of ``fid_a``
            (default 11-20).
        training_iids_b (list[int] | None): Training instance ids of
            ``fid_b`` (default: as ``fid_a``, or 21-30 when
            ``fid_b == fid_a``).
        test_iids_b (list[int] | None): Test instance ids of ``fid_b``
            (default: as ``fid_a``, or 31-40 when ``fid_b == fid_a``).
        dims (list[int]): Dimensions to run on.
        budget_factor (int): Evaluation budget per run is
            ``budget_factor * dim``.
        problem_type (ioh.ProblemClass): ``BBOB`` (default) or ``SBOX``.
        reveal_functions (bool): Tell the LLM the names of the two
            functions. By default it only learns that there are two
            families of functions.
        seed (int): Base seed of the runs.
        objective (str): One of :data:`OBJECTIVE_MODES` (default
            ``"pareto"``: the two objectives as a multi-objective fitness).
        name (str | None): Problem name (default ``BBOB_Pair_f<a>_f<b>``,
            ``BBOB_SO_f<fid>`` for ``"a"``/``"b"`` and
            ``BBOB_Mean_f<a>_f<b>`` for ``"mean"``).
        eval_timeout (int): Evaluation timeout in seconds.
        ioh_dir (str): Folder for IOH analyzer logs of the test runs (and
            of all runs with ``full_ioh_log``). Without it nothing is
            logged.
        dependencies (list[str] | None): Packages of the evaluation
            environment (default :data:`DEPENDENCIES`, which includes SciPy).
        logger, full_ioh_log, imports: As for
            :class:`~iohblade.benchmarks.BBOB.bbob_sboxcost.BBOB_SBOX`.
    """

    supports_hpo = False

    def __init__(
        self,
        fid_a: int = 10,
        fid_b: int = 21,
        training_iids_a: Sequence[int] | None = None,
        test_iids_a: Sequence[int] | None = None,
        training_iids_b: Sequence[int] | None = None,
        test_iids_b: Sequence[int] | None = None,
        dims: Sequence[int] = (5, 10),
        budget_factor: int = 2000,
        problem_type=ioh.ProblemClass.BBOB,
        reveal_functions: bool = False,
        seed: int = 0,
        objective: str = "pareto",
        name: str | None = None,
        eval_timeout: int = 600,
        logger=None,
        full_ioh_log: bool = False,
        ioh_dir: str = "",
        dependencies=None,
        imports=None,
    ):
        fid_a, fid_b = int(fid_a), int(fid_b)
        for fid in (fid_a, fid_b):
            if not 1 <= fid <= 24:
                raise ValueError(f"BBOB function ids are 1-24, got {fid}.")
        if objective not in OBJECTIVE_MODES:
            raise ValueError(
                f"objective must be one of {OBJECTIVE_MODES}, got {objective!r}."
            )
        self.objective = objective
        same = fid_a == fid_b
        self.fid_a, self.fid_b = fid_a, fid_b
        self.training_iids_a = _iids(training_iids_a, range(1, 11))
        self.test_iids_a = _iids(test_iids_a, range(11, 21))
        self.training_iids_b = _iids(
            training_iids_b, range(21, 31) if same else self.training_iids_a
        )
        self.test_iids_b = _iids(
            test_iids_b, range(31, 41) if same else self.test_iids_a
        )
        if (
            same
            and objective in ("pareto", "mean")
            and set(self.training_iids_a) & set(self.training_iids_b)
        ):
            raise ValueError(
                "With fid_a == fid_b the two objectives need disjoint "
                "training instances."
            )
        self.reveal_functions = bool(reveal_functions)
        self.seed = int(seed)

        super().__init__(
            logger=logger,
            training_instances=self._instances(test=False),
            test_instances=self._instances(test=True),
            name=name or self._default_name(),
            eval_timeout=eval_timeout,
            dims=[int(d) for d in dims],
            budget_factor=budget_factor,
            problem_type=problem_type,
            full_ioh_log=full_ioh_log,
            ioh_dir=ioh_dir,
            dependencies=list(DEPENDENCIES) if dependencies is None else dependencies,
            imports=imports,
        )

        box = (
            "box-constrained"
            if problem_type == ioh.ProblemClass.SBOX
            else "unconstrained"
        )
        if objective in ("a", "b"):
            fid = fid_a if objective == "a" else fid_b
            families = (
                f"The functions are instances of the {FUNCTION_NAMES[fid - 1]}."
                if self.reveal_functions
                else ""
            )
            evaluated_on = (
                f"The optimization algorithm is evaluated on instances of "
                f"noiseless {box} functions from one family of functions. "
                f"{families}".rstrip()
            )
            tradeoff = ""
        elif self.reveal_functions:
            families = (
                f"The two families are instances of the "
                f"{FUNCTION_NAMES[fid_a - 1]} (family A) and of the "
                f"{FUNCTION_NAMES[fid_b - 1]} (family B)."
            )
        else:
            families = (
                "You are not told which functions they are; the feedback "
                "reports the score on each family separately."
            )
        if objective == "pareto":
            evaluated_on = (
                f"The optimization algorithm is evaluated on instances of "
                f"noiseless {box} functions from two different families of "
                f"functions (family A and family B), and is scored on each "
                f"family separately. {families}"
            )
            tradeoff = (
                "Algorithms can be excellent on one family, on the other, or "
                "good on both; all of these trade-offs are of interest. "
            )
        elif objective == "mean":
            evaluated_on = (
                f"The optimization algorithm is evaluated on instances of "
                f"noiseless {box} functions from two different families of "
                f"functions (family A and family B); its score is the mean of "
                f"its scores on the two families. {families}"
            )
            tradeoff = "Aim for an algorithm that is good on both families. "
        self.task_prompt = textwrap.dedent(f"""
You are a Python expert working on a new optimization algorithm. You can use numpy v2 (as `np`) and scipy (as `scipy`, e.g. `scipy.optimize.minimize` or `scipy.stats`; do not use `from scipy... import ...`), besides `math`.
Your task is to develop a novel heuristic optimization algorithm for continuous optimization problems.
{evaluated_on}
{tradeoff}Your task is to write the optimization algorithm in Python code.
Each of the optimization functions has a search space between -5.0 (lower bound) and 5.0 (upper bound). The dimensionality can be varied.
The code should contain an `__init__(self, budget, dim)` function with optional additional arguments and the function `def __call__(self, func)`, which should optimize the black box function `func` using `self.budget` function evaluations.
The func() can only be called as many times as the budget allows, not more.
""")

    def _default_name(self) -> str:
        if self.objective == "a":
            return f"BBOB_SO_f{self.fid_a}"
        if self.objective == "b":
            return f"BBOB_SO_f{self.fid_b}"
        prefix = "BBOB_Mean" if self.objective == "mean" else "BBOB_Pair"
        return f"{prefix}_f{self.fid_a}_f{self.fid_b}"

    def _instances(self, test: bool) -> list[tuple[int, int]]:
        """(fid, iid) pairs of the evaluated objectives."""
        return [
            (fid, i) for _, fid, iids in self._objective_instances(test) for i in iids
        ]

    def _objective_instances(self, test: bool) -> list[tuple[str, int, list[int]]]:
        """(objective key, fid, iids) of the evaluated objectives."""
        if test:
            both = [
                (OBJECTIVES[0], self.fid_a, self.test_iids_a),
                (OBJECTIVES[1], self.fid_b, self.test_iids_b),
            ]
        else:
            both = [
                (OBJECTIVES[0], self.fid_a, self.training_iids_a),
                (OBJECTIVES[1], self.fid_b, self.training_iids_b),
            ]
        if self.objective == "a":
            return both[:1]
        if self.objective == "b":
            return both[1:]
        return both

    def evaluate(self, solution: Solution, test=False):
        """Score the algorithm on both functions (or one, see ``objective``).

        Sets a :class:`~iohblade.fitness.Fitness` with the mean AOCC per
        function (``obj_a``, ``obj_b``), or a scalar fitness for the other
        ``objective`` modes, and stores the per-run AOCCs in the metadata
        (``performance_data``, ``aucs_a``, ``aucs_b``; only the evaluated
        ones).
        """
        code = solution.code
        algorithm_name = solution.name
        algorithm_id = solution.id
        import scipy  # one of the defined packages (DEPENDENCIES)

        # Separate globals and locals, as in BBOB_SBOX: only the defined
        # packages in safe_globals are visible inside the algorithm's methods.
        safe_globals = {"np": np, "ioh": ioh, "math": math, "scipy": scipy}
        local_env = {}
        exec(code, safe_globals, local_env)
        alg_cls = local_env[algorithm_name]

        # Small test run to catch code errors early.
        try:
            l2_temp = aoc_logger(100, upper=1e2, triggers=[ioh_logger.trigger.ALWAYS])
            problem = get_problem(
                1, instance=1, dimension=2, problem_class=self.problem_type
            )
            problem.attach_logger(l2_temp)
            algorithm = alg_cls(budget=100, dim=2)
            algorithm(BlackBoxFunction(problem))
        except OverBudgetException:
            pass

        performance_data = []
        scores: dict[str, list[float]] = {
            key: [] for key, _, _ in self._objective_instances(test)
        }
        for key, fid, iids in self._objective_instances(test):
            for dim in self.dims:
                for iid in iids:
                    seed = run_seed(self.seed, fid, iid, dim)
                    np.random.seed(seed)
                    random.seed(seed)
                    # IOH analyzer logs need a folder (ioh_dir).
                    log = self.ioh_dir and (test or self.full_ioh_log)
                    log_id = algorithm_id if log else None
                    aocc = float(
                        self._run_once(alg_cls, fid, iid, dim, {}, analyzer_id=log_id)
                    )
                    scores[key].append(aocc)
                    performance_data.append(
                        {
                            "objective": key,
                            "fid": fid,
                            "iid": iid,
                            "dim": dim,
                            "auc": aocc,
                        }
                    )

        means = {key: float(np.mean(values)) for key, values in scores.items()}
        solution.add_metadata("performance_data", performance_data)
        if OBJECTIVES[0] in scores:
            solution.add_metadata("aucs_a", scores[OBJECTIVES[0]])
        if OBJECTIVES[1] in scores:
            solution.add_metadata("aucs_b", scores[OBJECTIVES[1]])
        aocc = "(AOCC, higher is better, 1.0 is the best)"
        if self.objective == "pareto":
            feedback = (
                f"The algorithm {algorithm_name} scored {means['obj_a']:.3f} on "
                f"function family A and {means['obj_b']:.3f} on function "
                f"family B {aocc}."
            )
            solution.set_scores(Fitness(means), feedback)
        elif self.objective == "mean":
            score = (means["obj_a"] + means["obj_b"]) / 2
            feedback = (
                f"The algorithm {algorithm_name} got a score of {score:.3f} "
                f"{aocc}: the mean of {means['obj_a']:.3f} on function family "
                f"A and {means['obj_b']:.3f} on function family B."
            )
            solution.set_scores(score, feedback)
        else:
            (score,) = means.values()
            feedback = (
                f"The algorithm {algorithm_name} got an average Area over the "
                f"convergence curve (AOCC, 1.0 is the best) score of "
                f"{score:.3f}."
            )
            solution.set_scores(score, feedback)
        return solution

    def test(self, solution: Solution):
        """Score the solution on the test instances of both functions."""
        return self.evaluate(solution, True)

    def to_dict(self):
        return {
            "name": self.name,
            "fid_a": self.fid_a,
            "fid_b": self.fid_b,
            "training_iids_a": self.training_iids_a,
            "test_iids_a": self.test_iids_a,
            "training_iids_b": self.training_iids_b,
            "test_iids_b": self.test_iids_b,
            "dims": self.dims,
            "budget_factor": self.budget_factor,
            "problem_type": (
                "SBOX" if self.problem_type == ioh.ProblemClass.SBOX else "BBOB"
            ),
            "reveal_functions": self.reveal_functions,
            "seed": self.seed,
            "objective": self.objective,
        }

    def get_config(self) -> dict[str, Any]:
        from iohblade.tags import (
            NoiseType,
            ObjectiveType,
            PrimaryCategories,
            VariableType,
        )

        extra_config = self.to_dict()
        extra_config.pop("name")
        if self.objective == "pareto":
            extra_config["keys"] = list(OBJECTIVES)
            objective_type = ObjectiveType.MULTI_OBJECTIVE
        else:
            objective_type = ObjectiveType.SINGLE_OBJECTIVE
        extra_config["dependencies"] = self.dependencies
        extra_config["imports"] = self.imports
        return {
            "tags": [
                PrimaryCategories.BBO,
                PrimaryCategories.CO,
                NoiseType.NOISELESS,
                objective_type,
                VariableType.CONTINUOUS,
            ],
            "name": self.name,
            "prompt": self.get_prompt(),
            "minimisation": False,
            "evaluator": inspect.getsource(self.evaluate),
            "config": extra_config,
        }
