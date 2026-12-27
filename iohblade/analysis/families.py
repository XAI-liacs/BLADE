"""Algorithm-family labels for generated algorithms, assigned by an LLM.

Most generated algorithms combine several search mechanisms, so the labels
are multi-label: :func:`parse_family` gives the set of families an algorithm
uses (``labels``, from :data:`LABELS`), next to the one ``family`` the LLM
names as its main mechanism (which may be ``"hybrid"``). :func:`label_table`
compares how often each label occurs per language, and :func:`label_matrix`
gives a 0/1 column per label for further analysis. The labels are meant to
be checked by hand on a sample (:func:`review_sample`,
:func:`label_agreement`).
"""

from __future__ import annotations

import json
import re

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, fisher_exact

FAMILIES = (
    "CMA-ES-like",
    "evolution strategy",
    "differential evolution",
    "particle swarm",
    "genetic algorithm",
    "local search",
    "simplex / Nelder-Mead",
    "simulated annealing",
    "surrogate-based",
    "hybrid",
    "random search",
    "other",
)

# The multi-label vocabulary: every family except "hybrid", which only says
# that an algorithm has two or more labels.
LABELS = tuple(f for f in FAMILIES if f != "hybrid")

_PROMPT = """You classify optimisation algorithms by family. Below is an
algorithm for continuous black-box optimisation, written in {language}.

Pick the ONE family that describes its main search mechanism:
{families}

Definitions:
- CMA-ES-like: samples from a multivariate normal whose covariance matrix is
  adapted (CMA-ES and variants, including sep-CMA or restarts).
- evolution strategy: mutation-based ES without full covariance adaptation
  ((1+1)-ES, (mu,lambda)-ES with step-size control).
- differential evolution: mutation by scaled differences of population
  members (DE, SHADE, JADE, ...).
- particle swarm: velocities pulled towards personal and global bests.
- genetic algorithm: crossover and mutation of a population.
- local search: coordinate, pattern or gradient-free hill climbing,
  Powell-like line searches.
- simplex / Nelder-Mead: a simplex with reflection, expansion, contraction.
- simulated annealing: acceptance of worse points with a temperature.
- surrogate-based: a fitted model (GP, RBF, quadratic) chooses the points.
- hybrid: two or more of the above with a substantial share each (e.g. DE
  with a CMA-ES or Nelder-Mead phase).
- random search: independent random sampling, possibly shrinking a region.
- other: none of the above.

Answer with JSON only, in this form:
{{"family": "<one of the families>", "components": ["<family>", ...],
"reason": "<one sentence>"}}
"components" lists every family the algorithm uses (for a hybrid at least
two).

```{fence}
{code}
```
"""

_FENCES = {"python": "python", "cpp": "cpp", "rust": "rust", "go": "go"}
_DISPLAY = {"python": "Python", "cpp": "C++", "rust": "Rust", "go": "Go"}


def family_prompt(code: str, language: str = "python") -> str:
    """The prompt that asks for the family of ``code``."""
    return _PROMPT.format(
        language=_DISPLAY.get(language, language),
        families="\n".join(f"- {f}" for f in FAMILIES),
        fence=_FENCES.get(language, ""),
        code=code,
    )


def parse_family(reply: str) -> dict:
    """Read the LLM's JSON answer.

    Unknown families become ``"other"``; a reply without JSON gives
    ``family: None`` and no labels.

    Returns:
        dict: ``family`` (the main family, possibly ``"hybrid"``),
        ``components`` (the families the LLM listed), ``labels`` (the
        multi-label set: the components and the main family, without
        ``"hybrid"``, in the order of :data:`LABELS`) and ``reason``.
    """
    match = re.search(r"\{.*\}", reply or "", re.DOTALL)
    if not match:
        return {"family": None, "components": [], "labels": [], "reason": ""}
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError:
        return {"family": None, "components": [], "labels": [], "reason": ""}
    lookup = {f.lower(): f for f in FAMILIES}
    family = lookup.get(str(data.get("family", "")).strip().lower(), "other")
    components = [
        lookup[c.strip().lower()]
        for c in data.get("components", []) or []
        if isinstance(c, str) and c.strip().lower() in lookup
    ]
    return {
        "family": family,
        "components": components,
        "labels": to_labels(components + [family]),
        "reason": str(data.get("reason", "")),
    }


def to_labels(values) -> list[str]:
    """A label set from a list or a comma-separated string of families:
    known labels only (case-insensitive), without ``"hybrid"``, without
    repeats, in the order of :data:`LABELS`."""
    if values is None or (isinstance(values, float) and np.isnan(values)):
        return []
    if isinstance(values, str):
        values = values.split(",")
    wanted = {str(v).strip().lower() for v in values}
    return [label for label in LABELS if label.lower() in wanted]


def label_family(llm, code: str, language: str = "python") -> dict:
    """Ask ``llm`` (an :class:`iohblade.llm.LLM`) for the family of ``code``.

    Returns:
        dict: :func:`parse_family` of the reply, plus ``reply``.
    """
    reply = llm.query([{"role": "user", "content": family_prompt(code, language)}])
    result = parse_family(reply)
    result["reply"] = reply
    return result


def label_families(llm, data: pd.DataFrame) -> pd.DataFrame:
    """Label every row of ``data`` (columns ``code`` and ``language``).

    Returns:
        pd.DataFrame: ``data`` with ``family``, ``components``, ``labels``,
        ``family_reason`` and ``family_reply``.
    """
    results = [
        label_family(llm, code, language or "python")
        for code, language in zip(data["code"], data["language"])
    ]
    data = data.copy()
    data["family"] = [r["family"] for r in results]
    data["components"] = [r["components"] for r in results]
    data["labels"] = [r["labels"] for r in results]
    data["family_reason"] = [r["reason"] for r in results]
    data["family_reply"] = [r["reply"] for r in results]
    return data


def label_matrix(data: pd.DataFrame, column: str = "labels") -> pd.DataFrame:
    """A 0/1 column per label of :data:`LABELS`.

    Args:
        data: Rows with a label set in ``column`` (a list, or a
            comma-separated string).
        column: The column with the label sets.

    Returns:
        pd.DataFrame: Same index as ``data``, one int column per label.
    """
    sets = [set(to_labels(v)) for v in data[column]]
    return pd.DataFrame(
        {label: [int(label in s) for s in sets] for label in LABELS},
        index=data.index,
    )


def _holm(p_values) -> np.ndarray:
    p = np.asarray(p_values, dtype=float)
    adjusted = np.full(len(p), np.nan)
    finite = np.flatnonzero(~np.isnan(p))
    running = 0.0
    for rank, i in enumerate(finite[np.argsort(p[finite])]):
        running = max(running, (len(finite) - rank) * p[i])
        adjusted[i] = min(1.0, running)
    return adjusted


def label_table(
    data: pd.DataFrame,
    by: str = "language",
    column: str = "labels",
    reference: str | None = None,
) -> pd.DataFrame:
    """How often each label occurs per group, with a test per label.

    Each label is tested on its own (present or absent in an algorithm):
    a chi-square test over all groups, or with ``reference`` a Fisher exact
    test of every other group against it. P-values are Holm-adjusted over
    the labels (and groups) tested.

    Args:
        data: Rows with a label set in ``column`` and the ``by`` column.
        by: The column to group by.
        column: The column with the label sets.
        reference: A group to compare the others with (e.g. ``"python"``).

    Returns:
        pd.DataFrame: One row per label with its share per group, ``n``
        (algorithms with the label), and ``p_value``/``p_holm`` (without
        ``reference``), or ``odds_<group>``, ``p_<group>`` and
        ``p_holm_<group>`` per other group (with ``reference``). Labels
        nobody used are left out.
    """
    matrix = label_matrix(data, column)
    groups = data[by]
    order = list(dict.fromkeys(groups))
    sizes = groups.value_counts()
    rows = []
    for label in LABELS:
        present = matrix[label]
        if not present.any():
            continue
        counts = present.groupby(groups).sum()
        row = {"label": label, "n": int(present.sum())}
        for g in order:
            row[g] = counts.get(g, 0) / sizes[g]
        if reference is None:
            table = np.array(
                [
                    [counts.get(g, 0) for g in order],
                    [sizes[g] - counts.get(g, 0) for g in order],
                ]
            )
            try:
                row["p_value"] = float(chi2_contingency(table).pvalue)
            except ValueError:  # a label in every algorithm
                row["p_value"] = np.nan
        else:
            ref_yes = counts.get(reference, 0)
            ref_no = sizes[reference] - ref_yes
            for g in order:
                if g == reference:
                    continue
                yes = counts.get(g, 0)
                odds, p = fisher_exact([[yes, sizes[g] - yes], [ref_yes, ref_no]])
                row[f"odds_{g}"] = float(odds)
                row[f"p_{g}"] = float(p)
        rows.append(row)
    result = pd.DataFrame(rows).set_index("label")
    if reference is None:
        result["p_holm"] = _holm(result["p_value"])
    else:
        others = [g for g in order if g != reference]
        flat = _holm(np.concatenate([result[f"p_{g}"].to_numpy() for g in others]))
        for i, g in enumerate(others):
            result[f"p_holm_{g}"] = flat[i * len(result) : (i + 1) * len(result)]
    return result


def review_sample(
    labelled: pd.DataFrame, n: int = 20, by: str = "language", seed: int = 0
) -> pd.DataFrame:
    """A sample of labelled algorithms to check by hand: about ``n`` rows,
    spread evenly over the values of ``by``, with an empty ``human_labels``
    column (a list of labels) to fill in."""
    groups = labelled.groupby(by, sort=True)
    per_group = max(1, n // max(1, groups.ngroups))
    sample = groups.apply(
        lambda g: g.sample(min(len(g), per_group), random_state=seed),
        include_groups=False,
    ).reset_index(level=0)
    sample["human_labels"] = [[] for _ in range(len(sample))]
    return sample.reset_index(drop=True)


def label_agreement(
    reviewed: pd.DataFrame, llm: str = "labels", human: str = "human_labels"
) -> dict:
    """Agreement of the LLM's label sets with the hand labels.

    Rows with an empty human label set are skipped.

    Returns:
        dict: ``n`` (rows compared), ``exact`` (share of identical sets),
        ``jaccard`` (mean Jaccard index of the two sets) and ``per_label``
        (a DataFrame with, per label, ``tp``/``fp``/``fn``/``tn``,
        ``precision``, ``recall``, ``f1`` and Cohen's ``kappa`` of the
        LLM against the human).
    """
    pairs = [
        (set(to_labels(a)), set(to_labels(h)))
        for a, h in zip(reviewed[llm], reviewed[human])
        if to_labels(h)
    ]
    if not pairs:
        return {"n": 0, "exact": np.nan, "jaccard": np.nan, "per_label": pd.DataFrame()}
    jaccard = [len(a & h) / len(a | h) for a, h in pairs]
    rows = []
    for label in LABELS:
        tp = sum(label in a and label in h for a, h in pairs)
        fp = sum(label in a and label not in h for a, h in pairs)
        fn = sum(label not in a and label in h for a, h in pairs)
        tn = len(pairs) - tp - fp - fn
        if tp + fp + fn == 0:
            continue
        n = len(pairs)
        observed = (tp + tn) / n
        expected = ((tp + fp) * (tp + fn) + (fn + tn) * (fp + tn)) / n**2
        rows.append(
            {
                "label": label,
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "tn": tn,
                "precision": tp / (tp + fp) if tp + fp else np.nan,
                "recall": tp / (tp + fn) if tp + fn else np.nan,
                "f1": 2 * tp / (2 * tp + fp + fn),
                "kappa": (
                    (observed - expected) / (1 - expected) if expected < 1 else np.nan
                ),
            }
        )
    return {
        "n": len(pairs),
        "exact": float(np.mean([a == h for a, h in pairs])),
        "jaccard": float(np.mean(jaccard)),
        "per_label": pd.DataFrame(rows).set_index("label"),
    }
