"""Figures for comparing languages: validity, cost and quality against cost.

Each language keeps one colour in every figure (Okabe-Ito, distinguishable
with colour-vision deficiencies), and the languages are always in the order
of :data:`LANGUAGE_ORDER`.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .failures import CATEGORIES

LANGUAGE_ORDER = ("python", "cpp", "rust", "go")
LANGUAGE_LABELS = {"python": "Python", "cpp": "C++", "rust": "Rust", "go": "Go"}
LANGUAGE_COLOURS = {
    "python": "#0072B2",
    "cpp": "#D55E00",
    "rust": "#E69F00",
    "go": "#009E73",
}
# Paul Tol's muted scheme, so no category shares a colour with a language.
CATEGORY_COLOURS = {
    "valid": "#332288",
    "no_code": "#BBBBBB",
    "compile_error": "#882255",
    "runtime_error": "#CC6677",
    "timeout": "#DDCC77",
    "budget_misuse": "#88CCEE",
    "harness_error": "#000000",
    "not_evaluated": "#DDDDDD",
    "other": "#666666",
}


def _languages(data: pd.DataFrame) -> list[str]:
    present = list(dict.fromkeys(data["language"]))
    return [l for l in LANGUAGE_ORDER if l in present] + [
        l for l in present if l not in LANGUAGE_ORDER
    ]


def plot_categories(candidates: pd.DataFrame, ax=None, title: str = ""):
    """Stacked bars: share of each failure category per language."""
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 3.5))
    langs = _languages(candidates)
    counts = pd.crosstab(candidates["language"], candidates["category"]).reindex(langs)
    shares = counts.div(counts.sum(axis=1), axis=0).fillna(0)
    bottom = np.zeros(len(langs))
    x = np.arange(len(langs))
    for category in CATEGORIES:
        if category not in shares or not shares[category].any():
            continue
        values = shares[category].to_numpy()
        ax.bar(
            x,
            values,
            bottom=bottom,
            width=0.6,
            color=CATEGORY_COLOURS[category],
            edgecolor="white",
            linewidth=1,
            label=category.replace("_", " "),
        )
        bottom += values
    ax.set_xticks(x, [LANGUAGE_LABELS.get(l, l) for l in langs])
    ax.set_ylabel("share of candidates")
    ax.set_ylim(0, 1)
    ax.legend(frameon=False, fontsize=8, bbox_to_anchor=(1.01, 1), loc="upper left")
    ax.set_title(title)
    ax.spines[["top", "right"]].set_visible(False)
    return ax


def plot_by_language(
    data: pd.DataFrame,
    value: str,
    ax=None,
    log: bool = False,
    ylabel: str | None = None,
    title: str = "",
):
    """Box plot of ``value`` per language, with the individual points."""
    if ax is None:
        _, ax = plt.subplots(figsize=(5, 3.5))
    langs = _languages(data)
    samples = [data.loc[data["language"] == l, value].dropna() for l in langs]
    parts = ax.boxplot(
        samples,
        widths=0.5,
        showfliers=False,
        patch_artist=True,
        medianprops={"color": "black"},
    )
    for patch, lang in zip(parts["boxes"], langs):
        patch.set_facecolor(LANGUAGE_COLOURS.get(lang, "#999999"))
        patch.set_alpha(0.35)
    rng = np.random.default_rng(0)
    for i, (sample, lang) in enumerate(zip(samples, langs), start=1):
        ax.scatter(
            i + rng.uniform(-0.12, 0.12, len(sample)),
            sample,
            s=10,
            color=LANGUAGE_COLOURS.get(lang, "#999999"),
            alpha=0.6,
            linewidths=0,
        )
    ax.set_xticks(range(1, len(langs) + 1), [LANGUAGE_LABELS.get(l, l) for l in langs])
    if log:
        ax.set_yscale("log")
    ax.set_ylabel(ylabel or value)
    ax.set_title(title)
    ax.spines[["top", "right"]].set_visible(False)
    return ax


def plot_quality_vs_cost(
    data: pd.DataFrame,
    x: str = "cpu_s",
    y: str = "fitness",
    ax=None,
    xlabel: str = "CPU time of the candidate's runs (s)",
    ylabel: str = "AOCC",
    title: str = "",
):
    """Scatter of quality (``y``) against cost (``x``, log scale) per
    language; only rows with both values."""
    if ax is None:
        _, ax = plt.subplots(figsize=(5.5, 4))
    for lang in _languages(data):
        rows = data[(data["language"] == lang) & data[x].gt(0) & data[y].notna()]
        ax.scatter(
            rows[x],
            rows[y],
            s=12,
            alpha=0.6,
            color=LANGUAGE_COLOURS.get(lang, "#999999"),
            label=LANGUAGE_LABELS.get(lang, lang),
            linewidths=0,
        )
    ax.set_xscale("log")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.legend(frameon=False, fontsize=8)
    ax.set_title(title)
    ax.spines[["top", "right"]].set_visible(False)
    return ax


def plot_search_curves(
    curves: pd.DataFrame, ax=None, title: str = "", fill: float = 0.0
):
    """Mean best-so-far fitness over the candidates per language, with the
    range of the runs shaded.

    Before a run's first valid candidate its curve counts as ``fill`` (as in
    :func:`.compare.search_auc`), so runs that have not found a valid
    algorithm yet pull the mean down instead of being left out.
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(5.5, 4))
    for lang in _languages(curves):
        rows = curves[curves["language"] == lang]
        values = rows["best_so_far"].fillna(fill)
        stats = values.groupby(rows["eval"]).agg(["mean", "min", "max"])
        colour = LANGUAGE_COLOURS.get(lang, "#999999")
        ax.plot(
            stats.index,
            stats["mean"],
            color=colour,
            lw=2,
            label=LANGUAGE_LABELS.get(lang, lang),
        )
        ax.fill_between(
            stats.index, stats["min"], stats["max"], color=colour, alpha=0.12, lw=0
        )
    ax.set_xlabel("candidates (LLM samples)")
    ax.set_ylabel("best AOCC so far")
    ax.legend(frameon=False, fontsize=8)
    ax.set_title(title)
    ax.spines[["top", "right"]].set_visible(False)
    return ax
