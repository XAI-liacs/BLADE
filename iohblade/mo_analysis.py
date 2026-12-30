"""Analysis of multi-objective optimiser design (``multiobjective`` problems).

The multi-objective benchmarks (:mod:`iohblade.benchmarks.multiobjective`)
store, for every evaluation run of a candidate, its normalised hypervolume
and IGD+ curves over the budget and its final non-dominated front (in the
normalised objective space). This module reads them from the best solution
of every BLADE run (``ExperimentLogger.get_data()``) and offers:

* :func:`mo_runs`: one row per (method, BLADE run, function, evaluation run);
* :func:`mo_summary` / :func:`mo_summary_table`: mean, standard deviation and
  significance per method and function, for the area under the hypervolume
  curve, the final hypervolume, IGD+ or (COCO) the gap to the reference
  hypervolume;
* :func:`plot_mo_anytime`: hypervolume, IGD+ or the gap over the budget;
* :func:`plot_mo_fronts`: the methods' fronts against the reference front
  (2D, 3D, or parallel coordinates for more objectives);
* :func:`plot_mo_attainment` and :func:`plot_mo_eaf_difference`: empirical
  attainment surfaces and EAF differences (2 objectives, via moocore);
* :func:`export_iohinspector`: re-run the best solutions with every
  improving evaluation recorded, and write an `iohinspector
  <https://github.com/IOHprofiler/IOHinspector>`_ dataset for its anytime
  indicator, Pareto-front and EAF analyses.

All plots use the normalised objective space: ideal point 0 and nadir point 1
of the reference front, hypervolume reference point 1.1 (for COCO's
bbob-biobj functions: COCO's ideal and nadir points, reference point 1; they
have no reference front and no IGD+).
"""

from __future__ import annotations

import math
from typing import Any, Iterable

import numpy as np
import pandas as pd

from .plots import add_method_labels

#: Metrics in ``performance_data`` and whether higher is better.
METRICS: dict[str, bool] = {
    "area": True,
    "final_hv": True,
    "igd_plus": False,
    "gap": False,
    "n_nondominated": True,
}

_LABELS = {
    "area": "area under HV curve",
    "final_hv": "final normalised HV",
    "igd_plus": "IGD+",
    "gap": "gap to COCO's reference HV",
    "n_nondominated": "non-dominated points",
    "hv": "normalised hypervolume",
}


# ---------------------------------------------------------------- data


def _solution_metadata(solution: Any) -> dict:
    if isinstance(solution, dict):
        return solution.get("metadata") or {}
    return getattr(solution, "metadata", None) or {}


def _is_mo_run(record: Any) -> bool:
    return (
        isinstance(record, dict)
        and "curve" in record
        and "front" in record
        and "function" in record
    )


def mo_runs(logger, problem_name: str | None = None) -> pd.DataFrame:
    """Per-run results of the multi-objective benchmarks.

    Reads ``performance_data`` from the best solution of every BLADE run.

    Args:
        logger: An :class:`~iohblade.loggers.ExperimentLogger` (or anything
            with ``get_data()``).
        problem_name: Only this problem (default: all problems with
            multi-objective data).

    Returns:
        pd.DataFrame: One row per (method, BLADE run, function, evaluation
        run) with ``problem_name``, ``method_label``, ``seed`` (of the BLADE
        run), ``eval_seed``, ``function``, ``spec``, ``budget``,
        ``evaluations``, the :data:`METRICS`, ``curve`` and ``front``. Empty
        if there is no multi-objective data.
    """
    data = logger.get_data()
    if data is None or data.empty or "solution" not in data.columns:
        return pd.DataFrame()
    data = data.copy()
    if problem_name is not None:
        data = data[data["problem_name"] == problem_name]
    if data.empty:
        return pd.DataFrame()
    add_method_labels(data)
    rows = []
    for _, run in data.iterrows():
        records = _solution_metadata(run["solution"]).get("performance_data") or []
        for record in records:
            if not _is_mo_run(record):
                continue
            rows.append(
                {
                    "problem_name": run["problem_name"],
                    "method_label": run["method_label"],
                    "seed": run.get("seed"),
                    "eval_seed": record.get("seed"),
                    "function": record["function"],
                    "spec": record.get("spec"),
                    "budget": record.get("budget"),
                    "evaluations": record.get("evaluations"),
                    **{m: _number(record.get(m)) for m in METRICS},
                    "curve": record["curve"],
                    "front": record["front"],
                }
            )
    return pd.DataFrame(rows)


def _number(value) -> float:
    """A metric as a float (the log writes NaN, e.g. IGD+ of COCO, as text)."""
    try:
        return float(value)
    except (TypeError, ValueError):
        return math.nan


def mo_problems(logger) -> list[str]:
    """Names of the problems with multi-objective data in the log."""
    runs = mo_runs(logger)
    if runs.empty:
        return []
    return sorted(runs["problem_name"].unique())


def _per_blade_run(runs: pd.DataFrame, metric: str) -> pd.DataFrame:
    """Mean of ``metric`` over the evaluation runs of each BLADE run."""
    return (
        runs.groupby(["method_label", "function", "seed"], dropna=False)[metric]
        .mean()
        .reset_index()
    )


# ---------------------------------------------------------------- tables


def mo_summary(
    logger, problem_name: str, metric: str = "area", alpha: float = 0.05
) -> pd.DataFrame:
    """Mean, standard deviation and significance per method and function.

    The metric is first averaged over the evaluation runs of each BLADE run;
    the statistics are over the BLADE runs (seeds). Each method is compared
    with the best method of the function (two-sided Mann-Whitney U test).

    Args:
        logger: The experiment logger.
        problem_name: The problem.
        metric: One of :data:`METRICS`.
        alpha: Significance level for ``significantly_worse``.

    Returns:
        pd.DataFrame: Columns ``method_label``, ``function``, ``mean``,
        ``std``, ``n``, ``best`` (the best method of the function),
        ``p_value`` (against the best; NaN for the best itself) and
        ``significantly_worse``.
    """
    if metric not in METRICS:
        raise ValueError(f"metric must be one of {sorted(METRICS)} (got {metric!r}).")
    from scipy.stats import mannwhitneyu

    runs = mo_runs(logger, problem_name)
    if runs.empty:
        return pd.DataFrame()
    per_run = _per_blade_run(runs, metric)
    higher = METRICS[metric]
    rows = []
    for function, group in per_run.groupby("function", sort=False):
        if group[metric].isna().all():  # e.g. IGD+ of a COCO function
            continue
        stats = group.groupby("method_label")[metric].agg(["mean", "std", "count"])
        best = stats["mean"].idxmax() if higher else stats["mean"].idxmin()
        best_values = group.loc[group["method_label"] == best, metric].dropna()
        for method, row in stats.iterrows():
            p_value = math.nan
            if method != best:
                values = group.loc[group["method_label"] == method, metric].dropna()
                if (
                    len(values)
                    and len(best_values)
                    and not (
                        np.all(values.values == best_values.values[0])
                        and np.all(best_values.values == best_values.values[0])
                    )
                ):
                    p_value = float(
                        mannwhitneyu(
                            values, best_values, alternative="two-sided"
                        ).pvalue
                    )
            rows.append(
                {
                    "method_label": method,
                    "function": function,
                    "mean": float(row["mean"]),
                    "std": float(row["std"]) if row["count"] > 1 else math.nan,
                    "n": int(row["count"]),
                    "best": best,
                    "p_value": p_value,
                    "significantly_worse": bool(p_value < alpha),
                }
            )
    return pd.DataFrame(rows)


def mo_summary_table(
    logger, problem_name: str, metric: str = "area", alpha: float = 0.05
) -> pd.DataFrame:
    """:func:`mo_summary` as a table: methods x functions, ``mean ± std``.

    The best method of each function is marked with ``*``; methods that are
    not significantly worse than it (``p >= alpha``) with ``(=)``.
    """
    summary = mo_summary(logger, problem_name, metric, alpha)
    if summary.empty:
        return summary
    cells = {}
    for _, row in summary.iterrows():
        text = f"{row['mean']:.3f}"
        if not math.isnan(row["std"]):
            text += f" ± {row['std']:.3f}"
        if row["method_label"] == row["best"]:
            text += " *"
        elif not row["significantly_worse"]:
            text += " (=)"
        cells[(row["method_label"], row["function"])] = text
    methods = list(dict.fromkeys(summary["method_label"]))
    functions = list(dict.fromkeys(summary["function"]))
    table = pd.DataFrame(
        [[cells.get((m, f), "") for f in functions] for m in methods],
        index=pd.Index(methods, name="method"),
        columns=functions,
    )
    return table


# ---------------------------------------------------------------- plots


def _functions(runs: pd.DataFrame, functions: Iterable[str] | None) -> list[str]:
    available = list(dict.fromkeys(runs["function"]))
    if functions is None:
        return available
    missing = [f for f in functions if f not in available]
    if missing:
        raise ValueError(f"No data for function(s) {missing}; available: {available}.")
    return list(functions)


def _grid(n: int, projection: str | None = None, size: float = 4.0):
    import matplotlib.pyplot as plt

    cols = min(n, 3)
    rows = math.ceil(n / cols)
    fig = plt.figure(figsize=(size * cols, size * rows * 0.85))
    axes = [fig.add_subplot(rows, cols, i + 1, projection=projection) for i in range(n)]
    return fig, axes


def _colours(methods: list[str]) -> dict[str, Any]:
    import matplotlib.pyplot as plt

    cycle = plt.rcParams["axes.prop_cycle"].by_key().get("color", ["C0"])
    return {m: cycle[i % len(cycle)] for i, m in enumerate(methods)}


def plot_mo_anytime(
    logger,
    problem_name: str,
    indicator: str = "hv",
    functions: Iterable[str] | None = None,
):
    """Hypervolume (or IGD+) over the budget, per function.

    The median over all runs (BLADE runs x evaluation runs) of each method's
    best solutions, with the interquartile range shaded. The x-axis is the
    fraction of the budget used.

    Args:
        logger: The experiment logger.
        problem_name: The problem.
        indicator: ``"hv"`` (normalised hypervolume; negative while no point
            reached the reference box), ``"igd_plus"`` or ``"gap"`` (the gap
            to COCO's reference hypervolume, COCO functions only; log scale).
        functions: The functions to show (default: all).

    Returns:
        matplotlib.figure.Figure: The figure.
    """
    if indicator not in ("hv", "igd_plus", "gap"):
        raise ValueError(
            f"indicator must be 'hv', 'igd_plus' or 'gap' (got {indicator!r})."
        )
    runs = mo_runs(logger, problem_name)
    if runs.empty:
        raise ValueError(f"No multi-objective data for problem {problem_name!r}.")
    functions = _functions(runs, functions)
    methods = list(dict.fromkeys(runs["method_label"]))
    colours = _colours(methods)
    fig, axes = _grid(len(functions))
    for ax, function in zip(axes, functions):
        subset = runs[runs["function"] == function]
        for method in methods:
            curves = [
                c
                for c in subset.loc[subset["method_label"] == method, "curve"]
                if c and c.get(indicator)
            ]
            if not curves:
                continue
            x = np.asarray(curves[0]["fraction"], dtype=float)
            values = np.array(
                [np.asarray(c[indicator], dtype=float)[: len(x)] for c in curves]
            )
            median = np.median(values, axis=0)
            low, high = np.percentile(values, [25, 75], axis=0)
            ax.plot(x, median, label=method, color=colours[method])
            ax.fill_between(x, low, high, color=colours[method], alpha=0.2)
        ax.set_title(function)
        ax.set_xlabel("fraction of the budget")
        ax.set_ylabel(_LABELS[indicator])
        if indicator == "hv":
            ax.axhline(0.0, color="grey", lw=0.5)
            ax.set_ylim(top=1.02)
        else:
            ax.set_yscale("log")
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize="small")
    fig.suptitle(f"{problem_name}: {_LABELS[indicator]} over the budget")
    fig.tight_layout()
    return fig


def _reference_front(spec: dict | None) -> np.ndarray | None:
    """The normalised reference front of a function, or None (e.g. COCO)."""
    if not spec:
        return None
    try:
        from .benchmarks.multiobjective.mo_benchmark import is_coco, make_function

        if is_coco(dict(spec)):
            return None
        _, reference = make_function(dict(spec))
    except Exception:
        return None
    return reference.front


def _method_front(fronts: Iterable) -> np.ndarray:
    """The non-dominated union of several fronts."""
    import moocore

    points = [np.asarray(f, dtype=float) for f in fronts if len(f)]
    if not points:
        return np.empty((0, 0))
    return moocore.filter_dominated(np.vstack(points))


def plot_mo_fronts(
    logger,
    problem_name: str,
    functions: Iterable[str] | None = None,
    limit: float = 1.5,
):
    """The methods' Pareto fronts against the reference front, per function.

    For each method, the non-dominated union of the final fronts of its best
    solutions (all BLADE runs and evaluation runs). Two objectives: a
    scatter plot; three: a 3D scatter plot; more: parallel coordinates.

    Args:
        logger: The experiment logger.
        problem_name: The problem.
        functions: The functions to show (default: all).
        limit: Axis limit in the normalised space (points beyond it are not
            shown); the hypervolume reference point is at 1.1.

    Returns:
        matplotlib.figure.Figure: The figure.
    """
    runs = mo_runs(logger, problem_name)
    if runs.empty:
        raise ValueError(f"No multi-objective data for problem {problem_name!r}.")
    functions = _functions(runs, functions)
    methods = list(dict.fromkeys(runs["method_label"]))
    colours = _colours(methods)
    n_obj = {
        f: len(
            next((p for p in runs.loc[runs["function"] == f, "front"] if p), [[0, 0]])[
                0
            ]
        )
        for f in functions
    }
    if any(n > 3 for n in n_obj.values()):
        return _plot_parallel(runs, functions, methods, colours, problem_name)
    three_d = any(n == 3 for n in n_obj.values())
    fig, axes = _grid(
        len(functions),
        projection="3d" if three_d else None,
        size=6.0 if three_d else 4.0,
    )
    for ax, function in zip(axes, functions):
        subset = runs[runs["function"] == function]
        reference = _reference_front(next(iter(subset["spec"]), None))
        if reference is not None:
            if three_d:
                ax.scatter(
                    *reference.T, s=2, color="lightgrey", label="reference front"
                )
            else:
                order = np.argsort(reference[:, 0])
                ax.plot(
                    *reference[order].T,
                    ".",
                    ms=2,
                    color="grey",
                    label="reference front",
                )
        for method in methods:
            front = _method_front(subset.loc[subset["method_label"] == method, "front"])
            if not front.size:
                continue
            front = front[np.all(front <= limit, axis=1)]
            if three_d:
                ax.scatter(*front.T, s=10, color=colours[method], label=method)
            else:
                order = np.argsort(front[:, 0])
                ax.plot(*front[order].T, "o", ms=4, color=colours[method], label=method)
        ax.set_title(function)
        ax.set_xlabel("f1 (normalised)")
        ax.set_ylabel("f2 (normalised)")
        ax.set_xlim(-0.05, limit)
        ax.set_ylim(-0.05, limit)
        if three_d:
            ax.set_zlabel("f3 (normalised)")
            ax.set_zlim(-0.05, limit)
        else:
            ax.grid(alpha=0.3)
    axes[0].legend(fontsize="small")
    fig.suptitle(f"{problem_name}: Pareto fronts", fontsize="medium")
    fig.tight_layout()
    return fig


def _plot_parallel(runs, functions, methods, colours, problem_name):
    fig, axes = _grid(len(functions))
    for ax, function in zip(axes, functions):
        subset = runs[runs["function"] == function]
        for method in methods:
            front = _method_front(subset.loc[subset["method_label"] == method, "front"])
            for k, point in enumerate(front):
                ax.plot(
                    range(len(point)),
                    point,
                    color=colours[method],
                    alpha=0.4,
                    label=method if k == 0 else None,
                )
        ax.set_title(function)
        ax.set_xlabel("objective")
        ax.set_ylabel("normalised value")
    axes[0].legend(fontsize="small")
    fig.suptitle(f"{problem_name}: Pareto fronts (parallel coordinates)")
    fig.tight_layout()
    return fig


def _eaf_input(subset: pd.DataFrame, method: str) -> np.ndarray:
    """Points of a method's fronts with a set index column (moocore format)."""
    sets = []
    for k, front in enumerate(subset.loc[subset["method_label"] == method, "front"]):
        front = np.asarray(front, dtype=float)
        if front.size:
            sets.append(np.column_stack([front, np.full(len(front), k + 1)]))
    if not sets:
        return np.empty((0, 3))
    return np.vstack(sets)


def _require_two_objectives(subset: pd.DataFrame, function: str) -> None:
    for front in subset["front"]:
        if front and len(front[0]) != 2:
            raise ValueError(
                f"Attainment plots need 2 objectives; {function} has {len(front[0])}."
            )


def plot_mo_attainment(
    logger,
    problem_name: str,
    function: str,
    methods: Iterable[str] | None = None,
    percentiles: Iterable[float] = (50,),
    limit: float = 1.5,
):
    """Empirical attainment surfaces of the methods for one function.

    Each run's final front is one set; the ``percentiles`` attainment
    surfaces (default: the median) of every method are drawn as steps.
    Two objectives only.

    Returns:
        matplotlib.figure.Figure: The figure.
    """
    import matplotlib.pyplot as plt
    import moocore

    runs = mo_runs(logger, problem_name)
    if runs.empty:
        raise ValueError(f"No multi-objective data for problem {problem_name!r}.")
    _functions(runs, [function])
    subset = runs[runs["function"] == function]
    _require_two_objectives(subset, function)
    methods = list(methods or dict.fromkeys(subset["method_label"]))
    colours = _colours(methods)
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    reference = _reference_front(next(iter(subset["spec"]), None))
    if reference is not None:
        order = np.argsort(reference[:, 0])
        ax.plot(*reference[order].T, ".", ms=2, color="grey", label="reference front")
    styles = ["-", "--", ":", "-."]
    for method in methods:
        data = _eaf_input(subset, method)
        if not len(data):
            continue
        eaf = moocore.eaf(data[:, :2], data[:, 2], percentiles=list(percentiles))
        for i, p in enumerate(percentiles):
            surface = eaf[eaf[:, -1] == p][:, :2]
            surface = surface[np.argsort(surface[:, 0])]
            ax.step(
                surface[:, 0],
                surface[:, 1],
                where="post",
                ls=styles[i % len(styles)],
                color=colours[method],
                label=f"{method} ({p:g}%)",
            )
    ax.set_xlim(-0.05, limit)
    ax.set_ylim(-0.05, limit)
    ax.set_xlabel("f1 (normalised)")
    ax.set_ylabel("f2 (normalised)")
    ax.set_title(f"{problem_name}, {function}: attainment surfaces")
    ax.grid(alpha=0.3)
    ax.legend(fontsize="small")
    fig.tight_layout()
    return fig


def plot_mo_eaf_difference(
    logger,
    problem_name: str,
    function: str,
    method_a: str,
    method_b: str,
    intervals: int = 5,
    limit: float = 1.5,
):
    """Where one method attains the objective space more often than another.

    Left: regions attained more often by ``method_a``; right: by
    ``method_b`` (darker = larger difference in attainment probability).
    Two objectives only (moocore ``eafdiff``).

    Returns:
        matplotlib.figure.Figure: The figure.
    """
    import matplotlib.pyplot as plt
    import moocore
    from matplotlib.patches import Rectangle

    runs = mo_runs(logger, problem_name)
    if runs.empty:
        raise ValueError(f"No multi-objective data for problem {problem_name!r}.")
    _functions(runs, [function])
    subset = runs[runs["function"] == function]
    _require_two_objectives(subset, function)
    a, b = _eaf_input(subset, method_a), _eaf_input(subset, method_b)
    if not len(a) or not len(b):
        raise ValueError(f"No fronts for {method_a!r} or {method_b!r} on {function}.")
    rectangles = moocore.eafdiff(a, b, intervals=intervals, rectangles=True)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), sharey=True)
    for ax, sign, method in ((axes[0], 1, method_a), (axes[1], -1, method_b)):
        for x1, y1, x2, y2, diff in np.asarray(rectangles):
            if sign * diff <= 0:
                continue
            x2, y2 = min(x2, limit), min(y2, limit)
            if x2 <= x1 or y2 <= y1:
                continue
            ax.add_patch(
                Rectangle(
                    (x1, y1),
                    x2 - x1,
                    y2 - y1,
                    color="tab:blue" if sign > 0 else "tab:red",
                    alpha=min(1.0, abs(diff) / intervals),
                    lw=0,
                )
            )
        for m, colour in ((method_a, "black"), (method_b, "dimgrey")):
            data = _eaf_input(subset, m)
            median = moocore.eaf(data[:, :2], data[:, 2], percentiles=[50])[:, :2]
            median = median[np.argsort(median[:, 0])]
            ax.step(
                *median.T,
                where="post",
                color=colour,
                lw=1,
                ls="-" if m == method else ":",
            )
        ax.set_xlim(-0.05, limit)
        ax.set_ylim(-0.05, limit)
        ax.set_xlabel("f1 (normalised)")
        ax.set_title(f"attained more often by {method}")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("f2 (normalised)")
    fig.suptitle(f"{problem_name}, {function}: EAF difference")
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------- export


def export_iohinspector(
    logger,
    path,
    problem_name: str,
    instances: str = "training",
    runs: int | None = None,
    methods: Iterable[str] | None = None,
    isolated: bool = True,
    normalise: bool = True,
    overwrite: bool = False,
    dataset_id: str | None = None,
) -> dict:
    """Write the best solutions' runs as an iohinspector dataset.

    The experiment log keeps a summary of each evaluation run (the curves at
    the checkpoints and the final front), not every evaluation. This
    re-runs the best solution of every BLADE run of ``problem_name`` on the
    problem's functions with the evaluations recorded (with the same seeds
    as the experiment, so the training runs are reproduced exactly for
    deterministic algorithms), and writes them in iohinspector's dataset
    format v1. Only evaluations not dominated by an earlier one of the same
    run are written: the others change no Pareto-compliant indicator.

    The trace has the objective values ``raw_y`` (objective 1) and ``y1``,
    ``y2``, ...: normalised as BLADE scores them (ideal point 0, nadir point
    1; see :mod:`iohblade.benchmarks.multiobjective`), or the raw values
    with ``normalise=False``. Each run has the descriptors
    ``algorithm_name`` (the method label), ``blade_seed``, ``eval_seed``,
    ``llm``, ``reference_point`` (in the normalised space) and
    ``reference_hypervolume``: iohinspector's ``HyperVolume`` with that
    reference point, divided by the reference hypervolume (and clipped to
    1), is BLADE's normalised hypervolume. Load the dataset with
    ``iohinspector.DataManager().add_dataset(path)``.

    Needs the ``iohinspector`` package (``uv sync --group multiobjective``).

    Args:
        logger: The experiment logger.
        path: Directory of the dataset (created).
        problem_name: The multi-objective problem.
        instances: ``"training"`` or ``"test"``: the functions to run on.
        runs: Evaluation runs per function (default: the problem's).
        methods: Only these method labels (default: all).
        isolated: Evaluate in the problem's isolated environment (as the
            experiment did). False runs the code in this process.
        normalise: Write normalised objective values (default) instead of
            the raw ones.
        overwrite: Replace an existing dataset at ``path``.
        dataset_id: The dataset id (default: the name of ``path``).

    Returns:
        dict: The dataset's manifest.

    Raises:
        ValueError: Unknown problem, not a multi-objective benchmark, or no
            solution could be evaluated.
    """
    import os
    import re
    import warnings
    from pathlib import Path

    try:
        import polars as pl
        from iohinspector.format import (
            descriptor_frame,
            file_entry,
            new_manifest,
            run_id,
        )
        from iohinspector.format.writer import write_dataset
    except ImportError:
        raise ImportError(
            "export_iohinspector needs iohinspector (pip install iohinspector, "
            "or uv sync --group multiobjective)."
        ) from None
    from .benchmarks.multiobjective.mo_benchmark import (
        MultiObjectiveBenchmark,
        is_coco,
        n_variables,
    )
    from .solution import Solution

    if instances not in ("training", "test"):
        raise ValueError(f"instances must be 'training' or 'test' (got {instances!r}).")
    data = logger.get_data()
    if data is None or data.empty:
        raise ValueError("The experiment log has no runs.")
    data = data[data["problem_name"] == problem_name].copy()
    if data.empty:
        raise ValueError(f"No runs of problem {problem_name!r} in the log.")
    add_method_labels(data)
    if methods is not None:
        data = data[data["method_label"].isin(list(methods))]
    config = data.iloc[0]["problem"] or {}
    if "budget_factor" not in config or "training_instances" not in config:
        raise ValueError(
            f"Problem {problem_name!r} is not a multi-objective benchmark "
            "(iohblade.benchmarks.multiobjective)."
        )
    specs = config[f"{instances}_instances"]
    problem = MultiObjectiveBenchmark(
        training_instances=specs,
        test_instances=config["test_instances"],
        budget_factor=config["budget_factor"],
        runs=runs or config.get("runs", 3),
        checkpoints=config.get("checkpoints", 50),
        name=problem_name,
        record_trajectory=True,
    )
    function_ids = {
        spec_label: i + 1
        for i, spec_label in enumerate(
            r["function"] for r in _labels(problem.training_instances)
        )
    }

    path = Path(path)
    dataset_id = dataset_id or re.sub(r"[^A-Za-z0-9._-]+", "-", path.name) or "blade"
    source = "experimentlog.jsonl"
    run_rows, trace, descriptors = [], [], []
    for _, row in data.iterrows():
        logged = row["solution"] or {}
        if not logged.get("code"):
            continue
        solution = Solution(code=logged["code"], name=logged.get("name") or "")
        evaluated = problem(solution) if isolated else problem.evaluate(solution)
        if getattr(evaluated, "error", None):
            warnings.warn(
                f"Skipped {row['method_label']} (seed {row.get('seed')}): "
                f"{evaluated.error}"
            )
            continue
        for record in evaluated.metadata.get("performance_data") or []:
            trajectory = record.get("trajectory")
            if not trajectory or not trajectory["evaluations"]:
                continue
            index = len(run_rows)
            rid = run_id(dataset_id, source, index)
            spec = record["spec"]
            objectives = np.asarray(trajectory["objectives"], dtype=float)
            n_obj = objectives.shape[1]
            if normalise:
                ideal = np.asarray(trajectory["ideal"], dtype=float)
                span = np.asarray(trajectory["nadir"], dtype=float) - ideal
                objectives = (objectives - ideal) / np.where(span > 0, span, 1.0)
            run_rows.append(
                {
                    "suite": "bbob-biobj" if is_coco(spec) else "pymoo",
                    "function_id": function_ids[record["function"]],
                    "function_name": record["function"],
                    "instance": spec.get("instance") if is_coco(spec) else None,
                    "dimension": n_variables(spec),
                    "maximization": False,
                    "budget": int(record["budget"]),
                    "evals_used": int(record["evaluations"]),
                    "n_objectives": n_obj,
                    "source_file": source,
                    "source_run_index": index,
                }
            )
            frame = {
                "run_id": [rid] * len(objectives),
                "row": list(range(len(objectives))),
                "evaluations": [int(e) for e in trajectory["evaluations"]],
                "raw_y": objectives[:, 0].tolist(),
            }
            for k in range(1, n_obj):
                frame[f"y{k}"] = objectives[:, k].tolist()
            trace.append(pl.DataFrame(frame))
            seed = row.get("seed")
            descriptors += [
                (rid, "algorithm_name", str(row["method_label"]), "algorithm"),
                (rid, "llm", str(row.get("llm_name") or ""), "run"),
                (rid, "eval_seed", int(record["seed"]), "run"),
                (
                    rid,
                    "reference_point",
                    float(trajectory["reference_point"]),
                    "run",
                ),
                (
                    rid,
                    "reference_hypervolume",
                    float(trajectory["reference_hypervolume"]),
                    "run",
                ),
            ]
            if seed is not None and not (isinstance(seed, float) and math.isnan(seed)):
                descriptors.append((rid, "blade_seed", int(seed), "run"))
    if not run_rows:
        raise ValueError(f"No solution of problem {problem_name!r} could be evaluated.")
    log_files = [
        os.path.join(d, source)
        for d in getattr(logger, "dirs", [getattr(logger, "dirname", "")])
        if os.path.exists(os.path.join(d, source))
    ]
    sources = [file_entry(log_files[0], source)] if log_files else [{"path": source}]
    manifest = new_manifest(dataset_id, "iohblade", _blade_version(), sources=sources)
    max_obj = max(r["n_objectives"] for r in run_rows)
    trace = [
        t.with_columns(
            [
                pl.lit(None, dtype=pl.Float64).alias(f"y{k}")
                for k in range(1, max_obj)
                if f"y{k}" not in t.columns
            ]
        )
        for t in trace
    ]
    return write_dataset(
        path,
        manifest,
        pl.DataFrame(run_rows),
        pl.concat(trace, how="diagonal_relaxed"),
        descriptors=descriptor_frame(descriptors),
        overwrite=overwrite,
    )


def _labels(specs) -> list[dict]:
    from .benchmarks.multiobjective.mo_benchmark import _label

    return [{"function": _label(s)} for s in specs]


def _blade_version() -> str:
    from importlib.metadata import PackageNotFoundError, version

    try:
        return version("iohblade")
    except PackageNotFoundError:
        return "unknown"
