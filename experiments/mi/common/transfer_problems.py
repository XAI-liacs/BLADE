"""Circle packing and photonics problems for the transfer tests of exp05.

BLADE's own ``UnitSquarePacking`` and ``Photonics`` have sandbox problems
that would make most generated code fail for reasons unrelated to the
algorithm (checked with probe programs, see the exp05 README):

* both execute the code with separate globals and locals
  (``exec(code, globals, locals)``), so a module-level helper function,
  helper class or import is invisible inside the class's methods
  (``NameError``);
* ``Photonics``' sandbox lacks ``six``, which ``pyGDM2`` imports, and the
  photonics package imports ``pyGDM2`` at import time: every evaluation
  fails;
* ``Photonics`` computes AOCC on the raw cost ``1 - R`` in a log window of
  ``[1e-8, 1e2]``; costs lie in ``[0.165, 1]``, so every algorithm scores
  between 0.20 and 0.28. Its intended bounds (``auc_lower``,
  ``auc_upper``) are computed and never used;
* ``Photonics``' description and algorithmic insights are only in
  ``get_prompt``, which BLADE's LLaMEA wrapper does not use;
* ``Photonics`` gives AOCC 0 and stops evaluating when an algorithm
  overspends the budget (as ``MA_BBOB``; ``BudgetEnforcedMABBOB`` fixes
  this for MA-BBOB).
* ``Photonics`` first runs the code on a 2-D BBOB function; code that
  uses the structure of the photonic problem (``dim // 2`` periods, the
  bounds' shape) can fail there while working on the problem itself.

Unit-square packing is all-or-nothing: an infeasible packing scores
``-inf``. The 8B model's packings are almost all infeasible (96% in the
first transfer screen, by 0.01 to 0.9, not by tolerance), which leaves
LLaMEA without a fitness signal. ``SandboxedUnitSquarePacking`` therefore
scores the *repaired* packing by default (radii shrunk until it is
feasible, see :func:`repair_packing`) and keeps the strict result in the
metadata (``feasible``, ``strict_score``).

The classes here fix these in subclasses (the benchmarks are unchanged):
code runs in one namespace, as a module does, without the 2-D test run; the
sandbox gets ``six`` and
the extended packages of exp05 (``scipy``, ``scikit-learn``); photonics
AOCC is computed on the log *regret* to the known optimum, a run that
overspends is truncated at the budget, and every evaluation is recorded
for the search-behaviour metrics of ``problems.behaviour``.
"""

import sys as _sys
import time

import cloudpickle
import numpy as np

from iohblade.benchmarks.packing.unit_square_packing import UnitSquarePacking
from iohblade.benchmarks.photonics.photonics import Photonics
from iohblade.solution import Solution
from iohblade.utils import OverBudgetException

from .problems import behaviour


def _exec_module(code: str, name: str) -> dict:
    """Run ``code`` in one namespace, as a module, and return it."""
    ns = {"np": np, "__name__": "candidate"}
    exec(compile(code, name, "exec"), ns)
    return ns


class SandboxedUnitSquarePacking(UnitSquarePacking):
    """``UnitSquarePacking`` (AlphaEvolve B.12) evaluated in one namespace.

    The checks are those of ``UnitSquarePacking.evaluate``. With
    ``repair=False`` the score is the benchmark's (sum of radii, ``-inf``
    if infeasible); with ``repair=True`` (default) an output of the right
    shape with finite values scores the sum of the radii of
    :func:`repair_packing`, and the feedback names the violation.
    ``metadata``: ``runtime_s`` (time the candidate took), ``feasible``,
    ``strict_score`` (``-inf`` if infeasible), ``repaired_score``,
    ``violation`` (largest boundary or overlap violation).
    """

    def __init__(
        self,
        n_circles: int = 26,
        best_known: float = 2.635,
        eval_timeout: int = 120,
        extra_dependencies=(),
        repair: bool = True,
    ):
        super().__init__(n_circles=n_circles, best_known=best_known)
        self.eval_timeout = eval_timeout
        self.repair = repair
        # The base adds an unpinned "scipy"; the extended deps pin it.
        if extra_dependencies:
            self.dependencies = [d for d in self.dependencies if d != "scipy"]
        self.dependencies += list(extra_dependencies)
        # The example's body is indented with tabs after a line indented
        # with spaces; code copied from it fails with a TabError.
        self.example_prompt = self.example_prompt.replace("\n\t", "\n        ")

    def evaluate(self, solution: Solution, explogger=None):
        name = solution.name or "UnitSquarePackingSolver"
        t0 = time.time()
        try:
            cls = _exec_module(solution.code, name)[name]
            if self.best_solution is not None:
                circles = cls(self.n_circles, self.best_solution)()
            else:
                circles = cls(self.n_circles)()
        except Exception as e:
            solution.set_scores(float("-inf"), f"exec-error {e}", e)
            return solution
        solution.add_metadata("runtime_s", time.time() - t0)
        n, best = self.n_circles, self.best_known
        try:
            U = np.asarray(circles, dtype=float)
            if U.shape != (n, 3):
                raise ValueError(f"Format error: expected ({n},3), got {U.shape}")
            if not np.isfinite(U).all():
                raise ValueError("Non-finite value in the circles.")
        except Exception as e:
            solution.set_scores(float("-inf"), f"calc-error {e}", e)
            return solution
        problem = None
        try:
            self._check_strict(U)
        except ValueError as e:
            problem = str(e)
        strict = float("-inf") if problem else float(U[:, 2].sum())
        repaired = float(repair_packing(U)[:, 2].sum())
        solution.add_metadata("feasible", problem is None)
        solution.add_metadata("strict_score", strict)
        solution.add_metadata("repaired_score", repaired)
        solution.add_metadata("violation", packing_violation(U))
        if problem is None:
            solution.set_scores(
                strict, f"sum_of_radii={strict:.6f}; n={n}, best known={best}"
            )
        elif not self.repair:
            solution.set_scores(strict, f"calc-error {problem}", ValueError(problem))
        else:
            solution.set_scores(
                repaired,
                f"The packing is infeasible ({problem}). After shrinking radii "
                f"until it is feasible: sum_of_radii={repaired:.6f}; n={n}, "
                f"best known={best}.",
            )
        return solution

    def _check_strict(self, U):
        """Raise ``ValueError`` as ``UnitSquarePacking.evaluate`` would."""
        n, tol = self.n_circles, self.tolerance
        if np.any(U[:, 2] <= 0):
            idx = int(np.where(U[:, 2] <= 0)[0][0])
            raise ValueError(f"Negative radius at index {idx}.")
        x, y, r = U[:, 0], U[:, 1], U[:, 2]
        if (
            np.any(x - r < -tol)
            or np.any(x + r > 1 + tol)
            or np.any(y - r < -tol)
            or np.any(y + r > 1 + tol)
        ):
            raise ValueError("Circle outside the unit square.")
        for i in range(n):
            for j in range(i + 1, n):
                dx, dy = U[i, 0] - U[j, 0], U[i, 1] - U[j, 1]
                if dx * dx + dy * dy < (U[i, 2] + U[j, 2] - tol) ** 2:
                    raise ValueError(f"circles {i} and {j} overlap.")


def packing_violation(U) -> float:
    """Largest boundary or overlap violation of circles ``U`` (n x 3)."""
    x, y, r = U[:, 0], U[:, 1], U[:, 2]
    wall = np.max([r - x, x + r - 1, r - y, y + r - 1])
    d = np.sqrt(((U[:, None, :2] - U[None, :, :2]) ** 2).sum(-1))
    np.fill_diagonal(d, np.inf)
    overlap = np.max(r[:, None] + r[None, :] - d) if len(U) > 1 else -np.inf
    return float(max(wall, overlap, 0.0))


def repair_packing(U) -> np.ndarray:
    """Feasible packing from circles ``U`` (n x 3): centres are clipped to
    the unit square, each radius to ``[0, distance to the nearest wall]``,
    and then each radius is scaled by the smallest
    ``d_ij / (r_i + r_j)`` over its overlapping neighbours (then
    ``r_i' + r_j' <= d_ij`` for every pair)."""
    U = np.array(U, dtype=float)
    U[:, :2] = np.clip(U[:, :2], 0.0, 1.0)
    x, y = U[:, 0], U[:, 1]
    r = np.clip(U[:, 2], 0.0, np.min([x, 1 - x, y, 1 - y], axis=0))
    d = np.sqrt(((U[:, None, :2] - U[None, :, :2]) ** 2).sum(-1))
    s = r[:, None] + r[None, :]
    with np.errstate(divide="ignore", invalid="ignore"):
        f = np.where(s > d, d / s, 1.0)
    np.fill_diagonal(f, 1.0)
    U[:, 2] = r * np.nan_to_num(f, nan=0.0).min(axis=1) * (1 - 1e-12)
    return U


class PairBounds:
    """``func.bounds`` of BLADE PR #271 (``iohblade.benchmarks.blackbox.Bounds``):
    ``lb``/``ub`` arrays of shape ``(dim,)``, and a sequence of
    ``(lower, upper)`` pairs (``len``, indexing, iteration), the form
    ``scipy.optimize`` expects."""

    __slots__ = ("lb", "ub")

    def __init__(self, lb, ub):
        self.lb = np.array(lb, dtype=float)
        self.ub = np.array(ub, dtype=float)

    def __len__(self):
        return len(self.lb)

    def __getitem__(self, i):
        if isinstance(i, slice):
            return [self[j] for j in range(len(self))[i]]
        return (float(self.lb[i]), float(self.ub[i]))

    def __iter__(self):
        return (self[i] for i in range(len(self)))


class _BudgetRecorder:
    """Stand-in for the photonic problem: records every evaluation and
    raises ``OverBudgetException`` instead of exceeding ``budget``."""

    def __init__(self, f, budget: int, pair_bounds: bool = False):
        self._f = f
        self.budget = budget
        self.X, self.y = [], []
        if pair_bounds:  # prompt v2: the interface of BLADE PR #271
            self.bounds = PairBounds(f.bounds.lb, f.bounds.ub)

    def __call__(self, x):
        arr = np.asarray(x, dtype=float)
        rows = arr.reshape(-1, arr.shape[-1]) if arr.ndim > 1 else arr[None]
        if len(self.y) + len(rows) > self.budget:
            raise OverBudgetException
        out = [float(self._f(r)) for r in rows]
        self.X.extend(rows)
        self.y.extend(out)
        return np.array(out) if arr.ndim > 1 else out[0]

    def __getattr__(self, name):
        return getattr(self._f, name)


def regret_aocc(y, budget: int, f_star: float, lower=1e-8, upper=1.0) -> float:
    """AOCC of the best-so-far log regret, in ``[0, 1]`` (1: optimum at
    once). Evaluations not used count with the final best."""
    y = np.asarray(y, dtype=float)[:budget]
    if y.size == 0:
        return 0.0
    y = np.where(np.isfinite(y), y, np.inf)
    r = np.clip(np.minimum.accumulate(y) - f_star, lower, upper)
    c = (np.log10(r) - np.log10(lower)) / (np.log10(upper) - np.log10(lower))
    c = np.concatenate([c, np.full(budget - c.size, c[-1])])
    return float(1.0 - c.mean())


PHOTONICS_DEPENDENCIES = [
    "ioh==0.3.22",
    "pandas==2.2.3",
    "pymoosh==3.2",
    "pyGDM2==1.1.12",
    "six==1.17.0",  # imported by pyGDM2, not declared by it
]
# Best known cost (1 - reflectivity): the quarter-wave stack; differential
# evolution with polishing finds the same value to 1e-13.
F_STAR = {"bragg": 0.164855771904698}


# Bragg prompt of BLADE PR #271 (fix/bragg-prompt, a9cabaf), verbatim: the
# task prompt with the interface of ``func``, BLADE main's description of the
# 10-layer problem and the algorithmic insights with the concrete L-BFGS-B
# hint. Used by ``TracedPhotonics(prompt="v2")`` (problem ``bragg2``).
BRAGG_PROMPT_V2 = {
    "task": "\nYou are a Python developer and AI and physics researcher.\nYour task is to develop a novel heuristic optimization algorithm for photonic optimization problems.\nThe code should contain an `__init__(self, budget, dim)` function with optional additional arguments and the function `def __call__(self, func)`, which should optimize the black box function `func` using `self.budget` function evaluations.\nThe func() can only be called as many times as the budget allows, not more.\nThe interface of `func`:\n- `func(x)` takes a numpy array `x` of shape `(dim,)` and returns a float, which is minimized.\n- `func.bounds.lb` and `func.bounds.ub` are numpy arrays of shape `(dim,)`, one entry per variable. Use them on whole solutions (e.g. `np.clip(x, func.bounds.lb, func.bounds.ub)`), or index them for a single variable (`func.bounds.lb[i]`). `func.bounds` is also a sequence of (lower, upper) pairs, one per variable, so it can be passed to scipy as `bounds=func.bounds`.\n- `func` exists only inside `__call__`: pass it as an argument to helper methods, or store it as `self.func`.\n- numpy and scipy are installed; import every module you use.\n",
    "description": "The task is to maximize the reflectivity at a wavelength of 600 nm of a multilayer structure of 10 layers, in air and on a substrate with refractive index 1.8, that alternate between two materials with refractive indices 1.4 and 1.8; func returns 1 - reflectivity, which is minimized. The variables are the 10 layer thicknesses, each between 0 and about 214 nm (half the wavelength in the material with index 1.4). The landscape has many local minima. ",
    "insights": "For this problem, the optimization landscape contains multiple local minima due to the wave nature of the problem. And periodic solutions are known to provide near-optimal results, suggesting the importance of leveraging constructive interference principles. Here are some suggestions for designing algorithms: 1. Use global optimization algorithms like Differential Evolution (DE) or Genetic Algorithms (GA) to explore the parameter space broadly. 2. Symmetric initialization strategies (e.g., Quasi-Oppositional DE) can improve exploration by evenly sampling the search space. 3. Algorithms should preserve modular characteristics in solutions, as multilayer designs often benefit from distinct functional blocks. 4. Combine global methods with local optimization (e.g., L-BFGS-B with `scipy.optimize.minimize`, whose function evaluations count towards the budget) to fine-tune solutions near promising regions. 5. Encourage periodicity in solutions via tailored cost functions or constraints. ",
}


class TracedPhotonics(Photonics):
    """BLADE's photonics problem (default: mini-Bragg, 10 layers) with the
    fixes listed in the module docstring.

    Fitness: mean over ``seeds`` runs of :func:`regret_aocc` (budget
    ``budget_factor * dim``). ``metadata``: ``aucs`` (per run),
    ``final_regret``, ``aocc_blade`` (BLADE's raw-cost AOCC, for
    reference), ``over_budget_runs``, ``behaviour`` (mean over runs, on
    the design normalised to the unit box) and ``behaviour_per_run``.
    ``np.random`` is seeded with the run index.
    """

    def __init__(
        self,
        problem_type: str = "bragg",
        budget_factor: int = 500,
        seeds: int = 5,
        eval_timeout: int = 300,
        extra_dependencies=(),
        prompt: str = "blade",
    ):
        super().__init__(
            None,
            problem_type=problem_type,
            name=f"Photonics_{problem_type}" + ("2" if prompt == "v2" else ""),
            eval_timeout=eval_timeout,
            budget_factor=budget_factor,
            seeds=seeds,
            dependencies=PHOTONICS_DEPENDENCIES + list(extra_dependencies),
        )
        self.f_star = F_STAR[problem_type]
        self.pair_bounds = prompt == "v2"
        if prompt == "v2":  # BLADE PR #271 (see BRAGG_PROMPT_V2)
            assert problem_type == "bragg", problem_type
            self.task_prompt = BRAGG_PROMPT_V2["task"]
            self.description_prompt = BRAGG_PROMPT_V2["description"]
            self.extra_prompt = BRAGG_PROMPT_V2["insights"]
        # BLADE's LLaMEA wrapper passes task, example and format prompts
        # only, which drops the problem description and the algorithmic
        # insights of ``get_prompt``. Fold them in, in the same order.
        self.task_prompt = self.task_prompt + self.description_prompt
        self.example_prompt = self.example_prompt + self.extra_prompt
        self.description_prompt = self.extra_prompt = ""

    def evaluate(self, solution: Solution, test=False, ioh_dir=""):
        name = solution.name
        ns = _exec_module(solution.code, name)

        dim = self.problem.meta_data.n_variables
        budget = self.budget_factor * dim
        lb = np.asarray(self.problem.bounds.lb, dtype=float)
        ub = np.asarray(self.problem.bounds.ub, dtype=float)
        aucs, finals, blade, beh, over = [], [], [], [], 0
        for seed in self.seeds:
            np.random.seed(seed)
            self.problem.reset()
            target = _BudgetRecorder(self.problem, budget, self.pair_bounds)
            try:
                ns[name](budget=budget, dim=dim)(target)
            except OverBudgetException:
                over += 1  # truncated at the budget, scored below
            y = np.asarray(target.y, dtype=float)
            aucs.append(regret_aocc(y, budget, self.f_star))
            blade.append(regret_aocc(y, budget, 0.0, 1e-8, 1e2))
            ok = np.isfinite(y)
            finals.append(float(y[ok].min() - self.f_star) if ok.any() else None)
            if ok.sum() >= 3:
                X = (np.asarray(target.X, dtype=float)[ok] - lb) / (ub - lb)
                beh.append(behaviour(X, y[ok], lb=0.0, ub=1.0))
        self.problem.reset()

        auc_mean = float(np.mean(aucs))
        beh = [b for b in beh if b]
        solution.add_metadata("aucs", aucs)
        solution.add_metadata("final_regret", finals)
        solution.add_metadata("aocc_blade", float(np.mean(blade)))
        solution.add_metadata("over_budget_runs", over)
        solution.add_metadata(
            "behaviour",
            {k: float(np.mean([b[k] for b in beh])) for k in (beh[0] if beh else {})},
        )
        solution.add_metadata("behaviour_per_run", beh)
        solution.set_scores(
            auc_mean,
            f"The algorithm {name} scored {auc_mean:.3f} on AOCC "
            "(higher is better, 1.0 is the best).",
        )
        return solution


REJECTED_MSG = "The algorithm was rejected before evaluation: it is predicted to fail."


class PreScreenedPhotonics(TracedPhotonics):
    """``TracedPhotonics`` with the probe pre-screen of experiment 1, and a
    threshold that needs no calibration on the problem: a running quantile.

    The solution carries ``metadata["prescreen_score"]`` (set by
    ``common.prescreen.ScreenedHookedLLM``). A child is flagged if its score
    is above the ``1 - share`` quantile of the last ``window`` scores of the
    same run; nothing is flagged before ``warmup`` scores are seen (the
    initial population). The problem is deep-copied per run by BLADE's
    ``Experiment``, so the score history is per run.

    * ``act=False`` (shadow): LLaMEA sees the true result; the flag is
      logged.
    * ``act=True`` (screened): a flagged child is shown to LLaMEA as failed.

    Every child is still evaluated, so ``metadata`` holds the true result
    (``true_fitness``, ``true_error``, ``true_feedback``) and the
    evaluation time (``eval_seconds``).
    """

    def __init__(self, *args, act: bool, share=0.21, window=24, warmup=12, **kwargs):
        super().__init__(*args, **kwargs)
        self.act, self.share, self.window, self.warmup = act, share, window, warmup
        self.scores: list[float] = []
        self.name = f"{self.name}_{'screened' if act else 'shadow'}"

    def __call__(self, solution: Solution, logger=None):
        run_logger, self.logger = self.logger, None  # log once, below
        t0 = time.perf_counter()
        try:
            if run_logger is not None and run_logger.budget_exhausted():
                self.logger = run_logger
                return super().__call__(solution)
            solution = super().__call__(solution)
        finally:
            self.logger = run_logger
        seconds = time.perf_counter() - t0
        score = solution.metadata.get("prescreen_score")
        flagged = False
        if score is not None:
            hist = self.scores[-self.window :]
            if len(hist) >= self.warmup:
                flagged = bool(score > np.quantile(hist, 1 - self.share))
            self.scores.append(float(score))
        fit = solution.fitness
        fit = float(fit) if isinstance(fit, (int, float)) and np.isfinite(fit) else None
        solution.add_metadata("prescreen_flagged", flagged)
        solution.add_metadata("prescreen_act", bool(self.act))
        solution.add_metadata("true_fitness", fit)
        solution.add_metadata("true_error", solution.error or "")
        solution.add_metadata("true_feedback", solution.feedback)
        solution.add_metadata("eval_seconds", seconds)
        if flagged and self.act:
            solution.set_scores(-np.inf, feedback=REJECTED_MSG, error=REJECTED_MSG)
        if self.logger is not None:
            self.logger.log_individual(solution)
        return solution


# The evaluation sandbox only has BLADE's repo root on its path; ship this
# module inside the pickle so the subclasses can be loaded there.
cloudpickle.register_pickle_by_value(_sys.modules[__name__])
