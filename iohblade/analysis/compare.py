"""Compare groups of runs, e.g. the languages of one method and benchmark.

Runs in different languages share seeds but not their LLM samples, so the
comparisons here are unpaired: Mann-Whitney U, Cliff's delta and a bootstrap
confidence interval of the difference of the means.
"""

from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import kruskal, mannwhitneyu

from ..utils import cliffs_delta


def search_curves(candidates: pd.DataFrame, budget: int | None = None) -> pd.DataFrame:
    """Best-so-far fitness of each run over its candidates (LLM samples).

    Failed candidates never improve the curve; before a run's first valid
    candidate the curve is NaN.

    Args:
        candidates: :func:`.candidates.load_candidates` (needs ``run``,
            ``_id`` and ``fitness``; failures have NaN fitness).
        budget: Number of candidates to cover (default: the longest run).
            Shorter runs carry their last value forward.

    Returns:
        pd.DataFrame: ``run``, ``eval`` (1, 2, ...) and ``best_so_far``,
        plus the run's ``method_name``, ``problem_name``, ``language`` and
        ``seed`` where present.
    """
    keep = [
        c
        for c in ("method_name", "problem_name", "language", "seed")
        if c in candidates
    ]
    if budget is None:
        budget = int(candidates.groupby("run").size().max()) if len(candidates) else 0
    frames = []
    for run, group in candidates.groupby("run", sort=False):
        group = group.sort_values("_id")
        best = group["fitness"].fillna(-np.inf).cummax().replace(-np.inf, np.nan)
        best = best.to_numpy(dtype=float)[:budget]
        values = np.full(budget, np.nan)
        values[: len(best)] = best
        if len(best) and len(best) < budget:
            values[len(best) :] = best[-1]
        frame = pd.DataFrame(
            {"run": run, "eval": np.arange(1, budget + 1), "best_so_far": values}
        )
        for column in keep:
            frame[column] = group[column].iloc[0]
        frames.append(frame)
    if not frames:
        return pd.DataFrame(columns=["run", "eval", "best_so_far", *keep])
    return pd.concat(frames, ignore_index=True)


def search_auc(curves: pd.DataFrame, fill: float = 0.0) -> pd.DataFrame:
    """Normalised area under each run's best-so-far curve (the mean of the
    curve over its evaluations; NaN before the first valid candidate counts
    as ``fill``).

    Returns:
        pd.DataFrame: One row per run with ``search_auc`` and the run
        columns of ``curves``.
    """
    keep = [
        c for c in ("method_name", "problem_name", "language", "seed") if c in curves
    ]
    rows = []
    for run, group in curves.groupby("run", sort=False):
        row = {
            "run": run,
            "search_auc": float(group["best_so_far"].fillna(fill).mean()),
        }
        for column in keep:
            row[column] = group[column].iloc[0]
        rows.append(row)
    return pd.DataFrame(rows)


def bootstrap_mean_diff_ci(
    a, b, n_boot: int = 10000, alpha: float = 0.05, rng=0
) -> tuple[float, float]:
    """Bootstrap confidence interval of ``mean(a) - mean(b)`` for two
    independent samples (each resampled on its own)."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if len(a) == 0 or len(b) == 0:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(rng)
    ma = rng.choice(a, (n_boot, len(a)), replace=True).mean(axis=1)
    mb = rng.choice(b, (n_boot, len(b)), replace=True).mean(axis=1)
    diff = ma - mb
    return (
        float(np.percentile(diff, 100 * alpha / 2)),
        float(np.percentile(diff, 100 * (1 - alpha / 2))),
    )


def compare_groups(
    data: pd.DataFrame,
    value: str,
    group: str = "language",
    by: list[str] | None = None,
    reference: str | None = None,
    n_boot: int = 10000,
    alpha: float = 0.05,
    rng: int = 0,
) -> pd.DataFrame:
    """Pairwise comparison of the groups of ``group`` on ``value``.

    Args:
        data: One row per run (e.g. :func:`search_auc` or
            :func:`.candidates.run_summary`).
        value: The column to compare (e.g. ``"search_auc"`` or
            ``"best_fitness"``).
        group: The column whose values are compared (default: language).
        by: Columns to compare within (e.g. ``["method_name",
            "problem_name"]``); default: none.
        reference: Compare every group with this one only (e.g.
            ``"python"``); default: all pairs.
        n_boot: Bootstrap samples for the confidence interval.
        alpha: Significance level of the interval (two-sided).
        rng: Seed of the bootstrap.

    Returns:
        pd.DataFrame: Per pair: the ``by`` columns, ``a`` and ``b``,
        ``n_a``/``n_b``, ``mean_a``/``mean_b``, ``median_a``/``median_b``,
        ``mean_diff`` (a - b), ``ci_low``/``ci_high``, ``cliffs_delta``
        (positive: a larger), ``mannwhitney_u`` and ``p_value``
        (two-sided; NaN with fewer than two runs in a group), and
        ``kruskal_p`` over all groups of the ``by`` cell.
    """
    by = list(by or [])
    rows = []
    cells = data.groupby(by, sort=True) if by else [((), data)]
    for key, cell in cells:
        key = key if isinstance(key, tuple) else (key,)
        samples = {
            g: s[value].dropna().to_numpy(dtype=float)
            for g, s in cell.groupby(group, sort=True)
        }
        names = list(samples)
        usable = [samples[g] for g in names if len(samples[g]) > 1]
        try:
            kw_p = float(kruskal(*usable).pvalue) if len(usable) > 1 else np.nan
        except ValueError:  # all values equal
            kw_p = np.nan
        if reference is not None:
            pairs = [(g, reference) for g in names if g != reference]
        else:
            pairs = list(combinations(names, 2))
        for a_name, b_name in pairs:
            a = samples.get(a_name, np.array([]))
            b = samples.get(b_name, np.array([]))
            if len(a) > 1 and len(b) > 1:
                try:
                    test = mannwhitneyu(a, b, alternative="two-sided")
                    u, p = float(test.statistic), float(test.pvalue)
                except ValueError:
                    u, p = np.nan, np.nan
            else:
                u, p = np.nan, np.nan
            low, high = bootstrap_mean_diff_ci(a, b, n_boot, alpha, rng)
            row = dict(zip(by, key))
            row.update(
                {
                    "a": a_name,
                    "b": b_name,
                    "n_a": len(a),
                    "n_b": len(b),
                    "mean_a": float(a.mean()) if len(a) else np.nan,
                    "mean_b": float(b.mean()) if len(b) else np.nan,
                    "median_a": float(np.median(a)) if len(a) else np.nan,
                    "median_b": float(np.median(b)) if len(b) else np.nan,
                    "mean_diff": (
                        float(a.mean() - b.mean()) if len(a) and len(b) else np.nan
                    ),
                    "ci_low": low,
                    "ci_high": high,
                    "cliffs_delta": (
                        float(cliffs_delta(a, b)) if len(a) and len(b) else np.nan
                    ),
                    "mannwhitney_u": u,
                    "p_value": p,
                    "kruskal_p": kw_p,
                }
            )
            rows.append(row)
    return pd.DataFrame(rows)
