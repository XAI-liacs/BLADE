"""Multi-objective continuous benchmarks: ZDT, DTLZ, WFG (pymoo) and COCO.

The LLM designs a **multi-objective optimiser**. It is a class with the BBOB
interface, ``__init__(self, budget, dim)`` and ``__call__(self, func)``, where
``func(x)`` returns the vector of objective values (all minimised).

BLADE records every evaluation, as COCO's observer does, so a candidate
cannot misreport its front. The score of a run is the area under the
normalised hypervolume curve over the evaluation budget, the multi-objective
counterpart of AOCC:

* objectives are normalised with the ideal and nadir points of the known
  Pareto front, ``f' = (f - ideal) / (nadir - ideal)``;
* the hypervolume reference point is ``1.1`` in every objective;
* at ``checkpoints`` evaluation counts spread over the budget, the
  hypervolume of everything evaluated so far is divided by the hypervolume
  of the reference front (clipped to 1); the score is their mean.
* As in COCO's bi-objective indicator, while no evaluated point lies inside
  the reference box (hypervolume 0), the value is based on the distance
  ``d`` of the closest point to the box (normalised space): ``-d / (1 + d)``,
  which is bounded but never saturates, so weak algorithms are still
  ranked. Scores are in (-1, 1].

Problems and Pareto fronts come from `pymoo <https://pymoo.org>`_; the
indicators (hypervolume, IGD+) from `moocore
<https://multi-objective.github.io/moocore/python/>`_. The bi-objective BBOB
functions come from `COCO <https://coco-platform.org>`_ (``bbob-biobj``,
package ``coco-experiment``, only needed in the evaluation environment). They
have no known Pareto front: they are normalised with COCO's ideal and nadir
points and the reference point is the nadir point (1.0, as in COCO). They
are scored on COCO's log scale: a checkpoint's value is
``-log10(max(gap, 1e-5)) / 5`` for the gap between COCO's reference
hypervolume of the instance (functions 1-55, instances 1-10) and the
hypervolume reached, so 0.2 per tenfold smaller gap and 1 at COCO's
smallest target. IGD+ is not available for them (NaN).
"""

from __future__ import annotations

import json
import math
import re
import textwrap
import time
import urllib.error
from pathlib import Path
from types import SimpleNamespace
from typing import Any, NamedTuple

import numpy as np

from iohblade.misc.prepare_namespace import code_namespace, run_as_module
from iohblade.problem import Problem
from iohblade.solution import Solution
from iohblade.utils import OverBudgetException, first_class_name

#: Packages the evaluation environment needs (problems and indicators).
MO_DEPENDENCIES = ["pymoo>=0.6.1,<0.7", "moocore>=0.1.7,<1"]

#: Hypervolume reference point in the normalised objective space.
REFERENCE_POINT = 1.1

#: At most this many points of a run's final non-dominated set are kept in
#: the solution's metadata (for Pareto-front and attainment plots).
MAX_FRONT_POINTS = 100

#: Default evaluations per run: ``BUDGET_FACTOR * n_var`` (as for BBOB).
BUDGET_FACTOR = 2000

#: Seconds allowed per function evaluation for the default ``eval_timeout``
#: (generous: candidates often evaluate point by point in Python, and the
#: hypervolume is computed at every checkpoint).
SECONDS_PER_EVALUATION = 2e-3
MIN_EVAL_TIMEOUT = 300

#: Packages the evaluation environment needs for COCO's bbob-biobj functions
#: (coco-experiment has no Python 3.11 wheels after 2.8.2).
COCO_DEPENDENCIES = [
    "coco-experiment>=2.7.3,<3; python_version >= '3.12'",
    "coco-experiment>=2.7.3,<2.8.3; python_version < '3.12'",
]

#: Smallest gap to COCO's reference hypervolume that counts (COCO's
#: smallest bi-objective target): on COCO functions a checkpoint scores
#: ``-log10(max(gap, COCO_PRECISION)) / 5``, from 0 (a hypervolume of 0) to
#: 1 (within 1e-5 of the reference hypervolume, or better), 0.2 per decade.
COCO_PRECISION = 1e-5

#: COCO's bbob-biobj functions with a reference hypervolume.
COCO_FUNCTIONS = range(1, 56)
COCO_INSTANCES = range(1, 11)
COCO_DIMENSIONS = (2, 3, 5, 10, 20, 40)

#: Search space given to candidates on COCO functions (BBOB's region of
#: interest, as for BLADE's BBOB problems; COCO's optima lie in it).
COCO_BOUNDS = (-5.0, 5.0)

#: Function families and their default pymoo arguments.
FAMILIES: dict[str, dict[str, Any]] = {
    "zdt": {},
    "dtlz": {"n_obj": 3},
    "wfg": {"n_var": 10, "n_obj": 2},
}

_EXAMPLE_CODE = textwrap.dedent("""\
    import numpy as np


    class RandomSearch:
        def __init__(self, budget=1000, dim=10):
            self.budget = budget
            self.dim = dim

        def __call__(self, func):
            lb, ub = func.bounds.lb, func.bounds.ub
            # Evaluate the whole budget as one batch; func returns one row
            # of objective values (all minimised) per point. BLADE scores
            # everything that was evaluated, so nothing needs to be returned.
            X = np.random.uniform(lb, ub, size=(self.budget, self.dim))
            F = func(X)
            return X, F
    """)


_COCO_ID = re.compile(r"bbob-biobj_f(\d+)_i(\d+)_d(\d+)$")


def function_spec(entry: str | dict) -> dict[str, Any]:
    """A function as ``{"name": ..., <arguments>}``.

    pymoo functions: ``"zdt1"`` or ``{"name": "dtlz2", "n_obj": 3,
    "n_var": 12}``; the family defaults of :data:`FAMILIES` fill in what is
    missing (DTLZ: 3 objectives; WFG: 10 variables and 2 objectives).

    COCO bbob-biobj functions: the COCO id ``"bbob-biobj_f01_i01_d05"`` or
    ``{"name": "bbob-biobj", "function": 1, "instance": 1, "dimension": 5}``
    (functions 1-55, instances 1-10, dimensions 2, 3, 5, 10, 20 or 40).
    """
    spec = {"name": entry} if isinstance(entry, str) else dict(entry)
    name = str(spec.get("name", "")).lower()
    if not name:
        raise ValueError(f"A function needs a 'name' (got {entry!r}).")
    if name.startswith("bbob-biobj"):
        return _coco_spec(name, spec)
    family = next((f for f in FAMILIES if name.startswith(f)), None)
    if family is None:
        raise ValueError(
            f"Unknown multi-objective function {name!r}; use a ZDT, DTLZ or "
            "WFG function, e.g. 'zdt1', 'dtlz2' or 'wfg4', or a COCO "
            "bbob-biobj function, e.g. 'bbob-biobj_f01_i01_d05'."
        )
    return {**FAMILIES[family], **spec, "name": name}


def _coco_spec(name: str, spec: dict) -> dict[str, Any]:
    match = _COCO_ID.match(name)
    if match:
        if set(spec) != {"name"}:
            raise ValueError(
                f"Give a COCO function either as its id ({name!r}) or as "
                "name 'bbob-biobj' with function, instance and dimension."
            )
        function, instance, dimension = (int(g) for g in match.groups())
    elif name == "bbob-biobj":
        unknown = set(spec) - {"name", "function", "instance", "dimension"}
        if unknown:
            raise ValueError(
                f"Unknown arguments {sorted(unknown)} for a bbob-biobj "
                "function; use function, instance and dimension."
            )
        try:
            function = int(spec["function"])
            instance = int(spec.get("instance", 1))
            dimension = int(spec.get("dimension", 5))
        except KeyError:
            raise ValueError("A bbob-biobj function needs a 'function' (1-55).")
        except (TypeError, ValueError):
            raise ValueError(
                f"function, instance and dimension must be integers (got {spec!r})."
            ) from None
    else:
        raise ValueError(
            f"Unknown COCO function {name!r}; use an id such as "
            "'bbob-biobj_f01_i01_d05'."
        )
    for value, allowed, label in (
        (function, COCO_FUNCTIONS, "function"),
        (instance, COCO_INSTANCES, "instance"),
        (dimension, COCO_DIMENSIONS, "dimension"),
    ):
        if value not in allowed:
            raise ValueError(
                f"bbob-biobj {label} {value} is not available; use "
                f"{_describe(allowed)} (those with a COCO reference "
                "hypervolume)."
            )
    return {
        "name": "bbob-biobj",
        "function": function,
        "instance": instance,
        "dimension": dimension,
    }


def _describe(allowed) -> str:
    if isinstance(allowed, range):
        return f"{allowed.start}-{allowed.stop - 1}"
    return ", ".join(str(a) for a in allowed)


def is_coco(spec: dict) -> bool:
    """Whether ``spec`` is a COCO bbob-biobj function."""
    return spec.get("name") == "bbob-biobj"


def _label(spec: dict) -> str:
    if is_coco(spec):
        return (
            f"bbob-biobj_f{spec['function']:02d}_i{spec['instance']:02d}"
            f"_d{spec['dimension']:02d}"
        )
    extra = ",".join(f"{k}={v}" for k, v in spec.items() if k != "name")
    return f"{spec['name']}({extra})" if extra else spec["name"]


def n_variables(spec: dict) -> int:
    """Number of decision variables of a function."""
    if is_coco(spec):
        return int(spec["dimension"])
    return int(_pymoo_problem(spec).n_var)


def _pymoo_problem(spec: dict):
    from pymoo.problems import get_problem

    kwargs = {k: v for k, v in spec.items() if k != "name"}
    try:
        return get_problem(spec["name"], **kwargs)
    except Exception as e:
        raise ValueError(
            f"pymoo cannot create the function {_label(spec)}: "
            f"{type(e).__name__}: {e}"
        ) from None


class Reference(NamedTuple):
    """How a function's objective vectors are normalised and scored.

    ``f' = (f - ideal) / (nadir - ideal)``; the hypervolume (reference point
    ``reference_point`` in every objective) is divided by ``hypervolume``.
    ``front`` is the normalised reference front (for IGD+), or None.
    ``scale`` is how a checkpoint is scored once a point is inside the
    reference box: ``"linear"`` (the normalised hypervolume) or ``"log"``
    (COCO's: ``-log10(hypervolume - HV) / 5``, see :data:`COCO_PRECISION`).
    """

    ideal: np.ndarray
    nadir: np.ndarray
    reference_point: float
    hypervolume: float
    front: np.ndarray | None
    scale: str = "linear"


def front_reference(front: np.ndarray) -> Reference:
    """The reference of a function with a known Pareto front (pymoo)."""
    import moocore

    front = np.asarray(front, dtype=float)
    ideal, nadir = front.min(axis=0), front.max(axis=0)
    span = np.where(nadir - ideal > 0, nadir - ideal, 1.0)
    front_n = (front - ideal) / span
    ref = np.full(front.shape[1], REFERENCE_POINT)
    return Reference(
        ideal,
        ideal + span,
        REFERENCE_POINT,
        float(moocore.hypervolume(front_n, ref=ref)),
        front_n,
    )


_COCO_HYPERVOLUMES: dict | None = None

# Seconds to wait before each new attempt to download a Pareto front.
DOWNLOAD_RETRY_DELAYS = (1, 2, 4, 8, 16)


def coco_reference_hypervolume(function: int, instance: int, dimension: int) -> float:
    """COCO's reference hypervolume of a bbob-biobj instance (normalised)."""
    global _COCO_HYPERVOLUMES
    if _COCO_HYPERVOLUMES is None:
        path = Path(__file__).with_name("bbob_biobj_hypervolumes.json")
        _COCO_HYPERVOLUMES = json.loads(path.read_text())["values"]
    return float(_COCO_HYPERVOLUMES[str(dimension)][function - 1][instance - 1])


class _CocoFunction:
    """A COCO bbob-biobj function with the interface of a pymoo problem."""

    def __init__(self, spec: dict):
        try:
            import cocoex
        except ImportError:
            raise ImportError(
                "COCO's bbob-biobj functions need the package coco-experiment "
                "(pip install coco-experiment, or uv sync --group "
                "multiobjective)."
            ) from None
        suite = cocoex.Suite("bbob-biobj", "", "")
        self._problem = suite.get_problem_by_function_dimension_instance(
            spec["function"], spec["dimension"], spec["instance"]
        )
        self.n_var = int(spec["dimension"])
        self.n_obj = 2
        # The two single-objective BBOB functions it combines give the ideal
        # point (e.g. "bbob_f001_i02_d05__bbob_f001_i04_d05").
        parts = re.findall(r"bbob_f(\d+)_i(\d+)_d(\d+)", self._problem.name)
        self.ideal = np.array(
            [
                float(cocoex.BareProblem("bbob", int(f), int(d), int(i)).best_value())
                for f, i, d in parts
            ]
        )
        self.nadir = np.array(self._problem.largest_fvalues_of_interest, dtype=float)
        self.hypervolume = coco_reference_hypervolume(
            spec["function"], spec["instance"], spec["dimension"]
        )

    def bounds(self):
        lb, ub = COCO_BOUNDS
        return np.full(self.n_var, lb), np.full(self.n_var, ub)

    def evaluate(self, X):
        return np.array([self._problem(x) for x in np.asarray(X, dtype=float)])


def _pareto_front(problem) -> np.ndarray:
    """The Pareto front of a pymoo problem.

    pymoo downloads some fronts (DTLZ5 to DTLZ7 with 3 objectives) on first
    use. The download is repeated when the server is overloaded or cannot be
    reached.
    """
    for delay in (*DOWNLOAD_RETRY_DELAYS, None):
        try:
            return problem.pareto_front()
        except urllib.error.URLError as e:  # includes HTTPError
            status = getattr(e, "code", None)
            permanent = status is not None and status < 500 and status != 429
            if permanent or delay is None:
                raise
            time.sleep(delay)


def make_function(spec: dict):
    """The function and its :class:`Reference`.

    Returns:
        tuple: An object with ``n_var``, ``n_obj``, ``bounds()`` and
        ``evaluate(X)`` (a pymoo problem, or a COCO function with that
        interface), and its reference.
    """
    if is_coco(spec):
        function = _CocoFunction(spec)
        return function, Reference(
            function.ideal, function.nadir, 1.0, function.hypervolume, None, "log"
        )
    problem = _pymoo_problem(spec)
    return problem, front_reference(_pareto_front(problem))


class MultiObjectiveFunction:
    """The black-box view of a multi-objective problem given to a candidate.

    * ``func(x)``: evaluate one point (shape ``(dim,)``, returns
      ``(n_objectives,)``) or a batch (shape ``(k, dim)``, returns
      ``(k, n_objectives)``). Every point counts towards the budget; points
      are clipped to the bounds. All objectives are minimised.
    * ``func.bounds.lb`` / ``func.bounds.ub``, ``func.meta_data.n_variables``,
      ``func.meta_data.n_objectives``, ``func.state.evaluations``.

    Calls beyond the budget raise
    :class:`~iohblade.utils.OverBudgetException` (the points that still fit
    are evaluated first).

    Every evaluated objective vector is recorded, in order, for scoring. The
    record is not an attribute of this object (a candidate could otherwise
    add made-up points to it): the harness creates the function with
    :meth:`create`, which also returns a :class:`EvaluationRecord`, and only
    the function is given to the candidate. As for
    :class:`~iohblade.benchmarks.blackbox.BlackBoxFunction`, this removes the
    documented ways to tamper with the score; code in the same process can
    still reach closures by introspection.
    """

    __slots__ = ("_evaluate", "_progress", "bounds", "meta_data")

    @classmethod
    def create(cls, problem, budget: int):
        """The function for the candidate and the record for the harness.

        Returns:
            tuple[MultiObjectiveFunction, EvaluationRecord]: Give only the
            function to the candidate; score with the record.
        """
        record = EvaluationRecord()
        return cls(problem, budget, _record=record), record

    def __init__(self, problem, budget: int, _record: "EvaluationRecord | None" = None):
        lb, ub = (np.array(b, dtype=float) for b in problem.bounds())
        n_var, n_obj = int(problem.n_var), int(problem.n_obj)
        # Kept only in closures (and in the harness's EvaluationRecord).
        archive: list[np.ndarray] = []
        count = [0]
        if _record is not None:
            _record._attach(archive, count, n_obj)

        def evaluate(x):
            X = np.asarray(x, dtype=float)
            single = X.ndim == 1
            X = np.atleast_2d(X)
            if X.ndim != 2 or X.shape[1] != n_var:
                raise ValueError(
                    f"func expects points of dimension {n_var} (one point, "
                    f"or a batch of shape (k, {n_var})); got shape "
                    f"{np.shape(x)}."
                )
            if not np.all(np.isfinite(X)):
                raise ValueError("func got a point with NaN or inf values.")
            allowed = budget - count[0]
            over = len(X) > allowed
            X = np.clip(X[: max(allowed, 0)], lb, ub)
            F = np.empty((0, n_obj))
            if len(X):
                F = np.asarray(problem.evaluate(X), dtype=float).reshape(len(X), n_obj)
                archive.extend(F.copy())
                count[0] += len(X)
            if over:
                raise OverBudgetException(
                    f"The budget of {budget} evaluations is exhausted."
                )
            return F[0].copy() if single else F.copy()

        def progress():
            return SimpleNamespace(evaluations=count[0])

        self._evaluate = evaluate
        self._progress = progress
        self.bounds = SimpleNamespace(lb=lb.copy(), ub=ub.copy())
        self.meta_data = SimpleNamespace(n_variables=n_var, n_objectives=n_obj)

    def __call__(self, x):
        return self._evaluate(x)

    @property
    def state(self) -> SimpleNamespace:
        """Number of evaluations used so far."""
        return self._progress()

    def __repr__(self) -> str:
        return (
            f"MultiObjectiveFunction(dim={self.meta_data.n_variables}, "
            f"n_objectives={self.meta_data.n_objectives})"
        )


class EvaluationRecord:
    """The harness's view of a :class:`MultiObjectiveFunction`'s evaluations.

    Created by :meth:`MultiObjectiveFunction.create`; never given to the
    candidate.
    """

    __slots__ = ("_archive", "_count", "_n_obj")

    def __init__(self):
        self._archive: list[np.ndarray] = []
        self._count = [0]
        self._n_obj = 0

    def _attach(self, archive: list, count: list, n_obj: int) -> None:
        self._archive, self._count, self._n_obj = archive, count, n_obj

    @property
    def evaluations(self) -> int:
        """Number of evaluations so far."""
        return self._count[0]

    def objectives(self) -> np.ndarray:
        """A copy of the evaluated objective vectors, in order."""
        if not self._archive:
            return np.empty((0, self._n_obj))
        return np.array(self._archive, dtype=float)


def anytime_hypervolume(
    F: np.ndarray,
    front: np.ndarray | None = None,
    budget: int | None = None,
    checkpoints: int = 50,
    *,
    reference: Reference | None = None,
) -> dict[str, Any]:
    """Score a run from its evaluated objective vectors (in order).

    Args:
        F: Objective vectors, shape ``(n_evaluations, n_objectives)``,
            all minimised.
        front: The reference Pareto front of the problem (or give
            ``reference``).
        budget: The evaluation budget of the run.
        checkpoints: Number of equal parts of the budget; the hypervolume is
            measured at the end of each (``budget / checkpoints``, ...,
            ``budget``).
        reference: The normalisation and reference hypervolume (see
            :class:`Reference`); default: from ``front``.

    Returns:
        dict: ``area`` (the score: the mean over the checkpoints of the
        normalised hypervolume, or for ``reference.scale == "log"`` of
        ``-log10(max(gap, 1e-5)) / 5`` with ``gap`` the reference
        hypervolume minus the hypervolume; while the hypervolume is 0, of
        ``-d / (1 + d)`` for the distance ``d`` to the reference box; in
        (-1, 1]), ``gap`` (the final gap; log scale only), ``final_hv``
        (normalised hypervolume at the end), ``distance`` (distance of the
        closest final point to the reference box, 0 once inside),
        ``igd_plus`` (IGD+ of the final set to the reference front,
        normalised space; NaN without a front), ``n_nondominated``, ``curve``
        (``fraction`` of the budget, ``hv`` and ``igd_plus`` at each
        checkpoint, and ``gap`` on the log scale) and ``front`` (the final
        non-dominated points in the
        normalised space, at most :data:`MAX_FRONT_POINTS`).
    """
    import moocore

    if reference is None:
        if front is None:
            raise ValueError("Give the reference front or a Reference.")
        reference = front_reference(front)
    if budget is None:
        raise ValueError("Give the evaluation budget of the run.")
    ideal = np.asarray(reference.ideal, dtype=float)
    span = np.asarray(reference.nadir, dtype=float) - ideal
    span = np.where(span > 0, span, 1.0)
    n_obj = len(ideal)
    ref = np.full(n_obj, reference.reference_point)
    front_n = reference.front
    log = reference.scale == "log"
    F = np.asarray(F, dtype=float).reshape(-1, n_obj)
    if len(F) == 0:
        empty = {
            "area": -1.0,
            "final_hv": 0.0,
            "distance": math.inf,
            "igd_plus": math.inf if front_n is not None else math.nan,
            "n_nondominated": 0,
            "curve": {"fraction": [], "hv": [], "igd_plus": []},
            "front": [],
        }
        if log:
            empty["gap"] = reference.hypervolume
            empty["curve"]["gap"] = []
        return empty
    F_n = (F - ideal) / span
    # Distance of each point to the reference box [ideal, ref] (0 inside),
    # and the running minimum over the evaluations.
    closest = np.minimum.accumulate(np.linalg.norm(np.maximum(F_n - ref, 0.0), axis=1))
    # Ends of ``checkpoints`` equal parts of the budget: budget/C, ..., budget.
    steps = np.unique(
        np.ceil(np.arange(1, checkpoints + 1) * budget / checkpoints).astype(int)
    )
    values, hvs, gaps, igds, hv, gap = [], [], [], [], 0.0, 0.0
    for t in steps:
        n = min(t, len(F_n))
        raw = float(moocore.hypervolume(F_n[:n], ref=ref))
        hv = min(1.0, raw / reference.hypervolume)
        gap = max(reference.hypervolume - raw, 0.0)
        d = float(closest[n - 1])
        outside = -d / (1.0 + d)
        hvs.append(hv if hv > 0 else outside)
        gaps.append(gap)
        if hv <= 0:
            values.append(outside)
        elif log:
            values.append(min(1.0, -math.log10(max(gap, COCO_PRECISION)) / 5.0))
        else:
            values.append(hv)
        igds.append(
            float(moocore.igd_plus(moocore.filter_dominated(F_n[:n]), ref=front_n))
            if front_n is not None
            else math.nan
        )
    final = moocore.filter_dominated(F_n)
    result = {
        "area": float(np.mean(values)),
        "final_hv": hv,
        "distance": float(closest[-1]),
        "igd_plus": igds[-1],
        "n_nondominated": int(len(final)),
        "curve": {
            "fraction": [float(t) / budget for t in steps],
            "hv": hvs,
            "igd_plus": igds,
        },
        "front": _thin(final, MAX_FRONT_POINTS).tolist(),
    }
    if log:
        result["gap"] = gap
        result["curve"]["gap"] = gaps
    return result


def improving_evaluations(F: np.ndarray) -> np.ndarray:
    """Indices of the evaluations not dominated by any earlier one.

    The other evaluations never change the non-dominated set, so these are
    enough to compute any Pareto-compliant indicator (hypervolume, IGD+, ...)
    at every evaluation count.
    """
    F = np.asarray(F, dtype=float)
    keep, nondominated = [], np.empty((0, F.shape[1] if F.ndim == 2 else 0))
    for i, f in enumerate(F):
        if len(nondominated) and np.any(np.all(nondominated <= f, axis=1)):
            continue
        keep.append(i)
        if len(nondominated):
            nondominated = nondominated[~np.all(f <= nondominated, axis=1)]
        nondominated = np.vstack([nondominated, f])
    return np.array(keep, dtype=int)


def _thin(points: np.ndarray, limit: int) -> np.ndarray:
    """At most ``limit`` points, evenly spread along the first objective."""
    if len(points) <= limit:
        return points
    order = np.lexsort(points.T[::-1])
    keep = np.unique(np.linspace(0, len(points) - 1, limit).round().astype(int))
    return points[order[keep]]


def _objective_counts(specs) -> str:
    counts = sorted({2 if is_coco(s) else int(s.get("n_obj", 2)) for s in specs})
    return " or ".join(str(c) for c in counts)


def _suites(specs) -> str:
    names = []
    for spec in specs:
        name = (
            "COCO's bi-objective BBOB suite bbob-biobj"
            if is_coco(spec)
            else spec["name"].rstrip("0123456789").upper()
        )
        if name not in names:
            names.append(name)
    pymoo = [n for n in names if not n.startswith("COCO")]
    coco = [n for n in names if n.startswith("COCO")]
    parts = []
    if pymoo:
        joined = ", ".join(pymoo[:-1]) + (" and " if len(pymoo) > 1 else "") + pymoo[-1]
        parts.append(
            f"functions from the {joined} suite{'s' if len(pymoo) > 1 else ''}"
        )
    parts += coco
    return "; ".join(parts)


class MultiObjectiveBenchmark(Problem):
    """Design multi-objective optimisers for ZDT, DTLZ, WFG or COCO functions.

    The fitness of a candidate is the mean, over the functions and runs, of
    the area under its normalised hypervolume curve (see
    :func:`anytime_hypervolume`); higher is better, 1.0 is the best, and
    negative values mean no evaluated point reached the reference box.

    Args:
        training_instances: Functions to design on, e.g.
            ``["zdt1", {"name": "dtlz2", "n_obj": 3}]`` (see
            :func:`function_spec`), or COCO bbob-biobj functions such as
            ``"bbob-biobj_f01_i01_d05"``. Default: ZDT1 and ZDT2.
        test_instances: Functions for the final test. Default: ZDT3.
        budget_factor: Evaluations per run = ``budget_factor * n_var`` of the
            function (default 2000, as for BBOB): e.g. 60 000 for the
            30-variable ZDT1, 20 000 for a 10-variable DTLZ or WFG function.
        runs: Independent runs per function (seeds ``0..runs-1``).
        checkpoints: Number of equal parts of each run's budget at whose end
            the hypervolume is measured.
        name: Problem name.
        eval_timeout: Seconds per evaluation of a candidate. Default: from
            the number of function evaluations of the larger of the training
            and test sets (2 ms each, at least 300 s).
        record_trajectory: Also keep, per run, the evaluations not dominated
            by an earlier one (``trajectory``: their evaluation numbers, raw
            objective vectors and the function's normalisation), from which
            any indicator can be computed at every evaluation count. Used by
            :func:`iohblade.mo_analysis.export_iohinspector`; off by default,
            because a good algorithm leaves thousands of such points per run.
        logger, dependencies, imports: See :class:`~iohblade.problem.Problem`.
    """

    minimisation = False

    def __init__(
        self,
        training_instances=None,
        test_instances=None,
        budget_factor: int = BUDGET_FACTOR,
        runs: int = 3,
        checkpoints: int = 50,
        name: str = "MO-ZDT",
        eval_timeout: int | None = None,
        logger=None,
        dependencies=None,
        imports=None,
        record_trajectory: bool = False,
    ):
        if training_instances is None:
            training_instances = ["zdt1", "zdt2"]
        if test_instances is None:
            test_instances = ["zdt3"]
        for value, label in (
            (budget_factor, "budget_factor"),
            (runs, "runs"),
            (checkpoints, "checkpoints"),
        ):
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ValueError(f"'{label}' must be an integer >= 1 (got {value!r}).")
        train = [function_spec(e) for e in training_instances]
        test = [function_spec(e) for e in test_instances]
        n_vars = {}
        for spec in train + test:  # fail early on a wrong name or argument
            n_vars[_label(spec)] = n_variables(spec)
        if eval_timeout is None:
            evaluations = max(
                sum(runs * budget_factor * n_vars[_label(s)] for s in specs)
                for specs in (train, test)
            )
            eval_timeout = max(
                MIN_EVAL_TIMEOUT, math.ceil(evaluations * SECONDS_PER_EVALUATION)
            )
        super().__init__(
            logger=logger,
            training_instances=train,
            test_instances=test,
            name=name,
            eval_timeout=eval_timeout,
            dependencies=(
                list(dependencies)
                if dependencies
                else list(MO_DEPENDENCIES)
                + (COCO_DEPENDENCIES if any(map(is_coco, train + test)) else [])
            ),
            imports=imports or "import numpy as np\n",
        )
        self.budget_factor = budget_factor
        self.runs = runs
        self.checkpoints = checkpoints
        self.record_trajectory = bool(record_trajectory)
        self.task_prompt = textwrap.dedent("""
            You are a Python expert working on a new multi-objective optimization algorithm. You can use numpy v2.
            Your task is to develop a novel heuristic optimization algorithm for continuous multi-objective optimization problems with {n_obj} conflicting objectives, all to be minimized ({suites}).
            The code should contain an `__init__(self, budget, dim)` function with optional additional arguments and the function `def __call__(self, func)`, which should optimize the black box function `func` using `self.budget` function evaluations (the budget is proportional to `dim`).
            `func(x)` takes one point (a numpy array of length `dim`) and returns a numpy array with one value per objective; it also takes a batch of points (shape `(k, dim)`) and returns one row per point. Every point counts towards the budget, and func() can only be called as many times as the budget allows, not more.
            The search space is `func.bounds.lb` to `func.bounds.ub` (points are clipped to it), and `func.meta_data.n_objectives` is the number of objectives.
            The goal is a good approximation of the whole Pareto front, found early: the score is the area under the hypervolume curve of all evaluated points over the budget (normalised, 1.0 is best; negative while no point is close enough to the Pareto front to add hypervolume).{coco}
            """).format(
            coco=(
                " On COCO functions the hypervolume counts on a log scale, as in COCO: -log10(reference hypervolume - hypervolume) / 5, so each tenfold smaller gap to the best known front adds 0.2, up to 1.0 at a gap of 1e-5."
                if any(map(is_coco, train + test))
                else ""
            ),
            n_obj=_objective_counts(train + test),
            suites=_suites(train + test),
        )
        self.example_prompt = (
            "\nAn example of such code (a simple random search), is as follows:\n"
            "```python\n" + _EXAMPLE_CODE.rstrip("\n") + "\n```\n"
        )
        self.format_prompt = textwrap.dedent("""
            Give an excellent and novel heuristic algorithm to solve this task and also give it a one-line description, describing the main idea. Give the response in the format:
            # Description: <short-description>
            # Code:
            ```python
            <code>
            ```
            """)

    def get_prompt(self) -> str:
        return self.task_prompt + self.example_prompt + self.format_prompt

    def _run(self, alg_cls, spec: dict, seed: int) -> dict[str, Any]:
        problem, reference = make_function(spec)
        budget = self.budget_factor * int(problem.n_var)
        func, record = MultiObjectiveFunction.create(problem, budget)
        np.random.seed(seed)
        algorithm = alg_cls(budget=budget, dim=int(problem.n_var))
        try:
            algorithm(func)
        except OverBudgetException:
            pass
        F = record.objectives()
        result = anytime_hypervolume(
            F, budget=budget, checkpoints=self.checkpoints, reference=reference
        )
        run = {
            "function": _label(spec),
            "spec": dict(spec),
            "seed": seed,
            "budget": budget,
            "evaluations": len(F),
            **result,
        }
        if self.record_trajectory:
            keep = improving_evaluations(F)
            run["trajectory"] = {
                "evaluations": (keep + 1).tolist(),
                "objectives": F[keep].tolist(),
                "ideal": np.asarray(reference.ideal, dtype=float).tolist(),
                "nadir": np.asarray(reference.nadir, dtype=float).tolist(),
                "reference_point": reference.reference_point,
                "reference_hypervolume": reference.hypervolume,
            }
        return run

    def evaluate(self, solution: Solution, test: bool = False) -> Solution:
        """Run the candidate on the training (or test) functions and score it.

        Raises:
            Exception: Errors of the candidate code propagate; BLADE turns
                them into the failure fitness with the error as feedback.
        """
        namespace = code_namespace(solution.code, self.dependencies, self.imports)
        namespace.setdefault("np", np)
        namespace.setdefault("math", math)
        run_as_module(solution.code, namespace)
        name = solution.name or first_class_name(solution.code)
        alg_cls = namespace.get(name) or namespace.get(
            first_class_name(solution.code) or ""
        )
        if alg_cls is None:
            raise ValueError(f"Class {name!r} not found in the generated code.")
        specs = self.test_instances if test else self.training_instances
        runs = [
            self._run(alg_cls, spec, seed)
            for spec in specs
            for seed in range(self.runs)
        ]
        if all(r["evaluations"] == 0 for r in runs):
            raise ValueError(
                "The algorithm never called func, so nothing was evaluated."
            )
        score = float(np.mean([r["area"] for r in runs]))
        solution.add_metadata("performance_data", runs)
        lines = []
        for spec in specs:
            rows = [r for r in runs if r["function"] == _label(spec)]
            lines.append(
                f"{_label(spec)}: area {np.mean([r['area'] for r in rows]):.3f}, "
                f"final HV {np.mean([r['final_hv'] for r in rows]):.3f}, "
                + (
                    "gap to COCO's reference hypervolume "
                    f"{np.mean([r['gap'] for r in rows]):.2e}, "
                    if all("gap" in r for r in rows)
                    else ""
                )
                + (
                    f"IGD+ {np.mean([r['igd_plus'] for r in rows]):.4f}, "
                    if not any(math.isnan(r["igd_plus"]) for r in rows)
                    else ""
                )
                + (
                    f"closest distance to the reference box "
                    f"{np.mean([r['distance'] for r in rows]):.3f}, "
                    if any(r["final_hv"] == 0 for r in rows)
                    else ""
                )
                + f"{np.mean([r['n_nondominated'] for r in rows]):.0f} non-dominated "
                f"points, {np.mean([r['evaluations'] for r in rows]):.0f}/"
                f"{rows[0]['budget']} evaluations"
            )
        coco = any(map(is_coco, specs))
        feedback = (
            f"The algorithm {solution.name} scored {score:.3f} on the area under "
            "the normalised hypervolume curve (higher is better, 1.0 is the "
            "best; negative while no point reaches the reference box around "
            "the Pareto front"
            + (
                "; on COCO functions the curve is -log10(gap)/5 for the gap to "
                "COCO's reference hypervolume, 1.0 for a gap of 1e-5 or less"
                if coco
                else ""
            )
            + ").\nPer function (mean over runs): "
            + "; ".join(lines)
            + "."
        )
        return solution.set_scores(score, feedback)

    def test(self, solution: Solution) -> Solution:
        """Score the solution on the test functions."""
        return self.evaluate(solution, test=True)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "training_instances": self.training_instances,
            "test_instances": self.test_instances,
            "budget_factor": self.budget_factor,
            "runs": self.runs,
            "checkpoints": self.checkpoints,
        }

    def get_config(self) -> dict[str, Any]:
        import inspect

        from iohblade.tags import (
            NoiseType,
            ObjectiveType,
            PrimaryCategories,
            VariableType,
        )

        return {
            "tags": [
                PrimaryCategories.BBO,
                ObjectiveType.MULTI_OBJECTIVE,
                NoiseType.NOISELESS,
                VariableType.CONTINUOUS,
            ],
            "name": self.name,
            "prompt": self.get_prompt(),
            "minimisation": self.minimisation,
            "evaluator": inspect.getsource(anytime_hypervolume),
            "config": {
                **self.to_dict(),
                "score": "area under the normalised hypervolume curve"
                + (
                    " (bbob-biobj: under -log10(gap to COCO's reference "
                    "hypervolume) / 5)"
                    if any(map(is_coco, self.training_instances + self.test_instances))
                    else ""
                ),
                "reference_point": (
                    "1.0 (COCO's nadir point) for bbob-biobj, otherwise "
                    f"{REFERENCE_POINT}"
                    if any(map(is_coco, self.training_instances + self.test_instances))
                    else REFERENCE_POINT
                ),
                "dependencies": self.dependencies,
            },
        }


def _suite(train, test, name, budget_factor, runs, eval_timeout=None):
    return [
        MultiObjectiveBenchmark(
            training_instances=train,
            test_instances=test,
            budget_factor=budget_factor,
            runs=runs,
            name=name,
            eval_timeout=eval_timeout,
        )
    ]


def mo_quick(budget_factor: int = BUDGET_FACTOR, runs: int = 2) -> list[Problem]:
    """A small multi-objective suite: design on ZDT1 and ZDT2, test on ZDT3."""
    return _suite(["zdt1", "zdt2"], ["zdt3"], "MO-quick", budget_factor, runs)


def mo_zdt(budget_factor: int = BUDGET_FACTOR, runs: int = 3) -> list[Problem]:
    """ZDT (2 objectives): design on ZDT1-3, test on ZDT4 and ZDT6."""
    return _suite(
        ["zdt1", "zdt2", "zdt3"], ["zdt4", "zdt6"], "MO-ZDT", budget_factor, runs
    )


#: :func:`mo_dtlz`'s split. The functions come in pairs with the same kind
#: of front, one of each pair in each set: DTLZ1 / DTLZ3 (multimodal, a
#: linear and a concave front), DTLZ2 / DTLZ4 (concave; DTLZ4 biases the
#: density of solutions) and DTLZ6 / DTLZ5 (degenerate front; DTLZ6 is
#: biased and harder). Each set has one multimodal and one biased function,
#: so they are about equally hard. DTLZ7 (disconnected front) has no
#: partner and is a training function, so designs see a disconnected front.
DTLZ_TRAINING = (1, 2, 6, 7)
DTLZ_TEST = (3, 4, 5)


def mo_dtlz(
    budget_factor: int = BUDGET_FACTOR, runs: int = 3, n_obj: int = 3
) -> list[Problem]:
    """DTLZ (3 objectives by default): design on DTLZ1, 2, 6 and 7, test on
    DTLZ3, 4 and 5 (see :data:`DTLZ_TRAINING`)."""
    train = [{"name": f"dtlz{i}", "n_obj": n_obj} for i in DTLZ_TRAINING]
    test = [{"name": f"dtlz{i}", "n_obj": n_obj} for i in DTLZ_TEST]
    return _suite(train, test, "MO-DTLZ", budget_factor, runs)


def mo_wfg(
    budget_factor: int = BUDGET_FACTOR, runs: int = 3, n_obj: int = 2
) -> list[Problem]:
    """WFG (2 objectives, 10 variables): design on WFG1-5, test on WFG6-9."""
    train = [{"name": f"wfg{i}", "n_var": 10, "n_obj": n_obj} for i in range(1, 6)]
    test = [{"name": f"wfg{i}", "n_var": 10, "n_obj": n_obj} for i in range(6, 10)]
    return _suite(train, test, "MO-WFG", budget_factor, runs)


#: :func:`mo_bbob_biobj`'s instances: design on the first five, test on the
#: other five.
BBOB_BIOBJ_TRAINING_INSTANCES = (1, 2, 3, 4, 5)
BBOB_BIOBJ_TEST_INSTANCES = (6, 7, 8, 9, 10)


def mo_bbob_biobj(
    budget_factor: int = BUDGET_FACTOR,
    runs: int = 1,
    dimension: int = 5,
    functions=None,
) -> list[Problem]:
    """COCO bbob-biobj as a suite: one problem per function.

    Each problem designs on instances 1-5 of its function and tests on
    instances 6-10 (``runs`` runs per instance; COCO repeats over instances,
    so 1 by default). The problems are named ``MO-bbob-biobj-f01`` to
    ``MO-bbob-biobj-f55``.

    Needs ``coco-experiment`` in the evaluation environment (added to the
    problems' dependencies) and, to run a problem in-process, in BLADE's
    environment (``uv sync --group multiobjective``).

    Args:
        budget_factor: Evaluations per run = ``budget_factor * dimension``.
        runs: Runs per instance.
        dimension: 2, 3, 5, 10, 20 or 40.
        functions: The bbob-biobj functions (default: all 55, 1-55).
    """
    functions = list(COCO_FUNCTIONS if functions is None else functions)
    if not functions:
        raise ValueError("Give at least one bbob-biobj function.")

    def specs(function, instances):
        return [
            {
                "name": "bbob-biobj",
                "function": function,
                "instance": instance,
                "dimension": dimension,
            }
            for instance in instances
        ]

    return [
        problem
        for function in functions
        for problem in _suite(
            specs(function, BBOB_BIOBJ_TRAINING_INSTANCES),
            specs(function, BBOB_BIOBJ_TEST_INSTANCES),
            f"MO-bbob-biobj-f{int(function):02d}",
            budget_factor,
            runs,
        )
    ]
