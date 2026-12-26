"""Failure categories of evaluated candidates, and repair after a failure.

Every candidate gets one category from its code and the error BLADE stored
for it (``Solution.error``, the same text as the feedback for the LLM). The
categories are the same for Python and the native languages:

* ``valid``: the evaluation finished without error.
* ``no_code``: the reply contained no code.
* ``compile_error``: native code that did not compile or link, or was not
  registered; Python code with a syntax error (Python's compile step).
* ``runtime_error``: an exception, a Rust or Go panic, or a crash (e.g. a
  segmentation fault) while the algorithm ran.
* ``timeout``: the evaluation did not finish within ``eval_timeout``.
* ``budget_misuse``: the algorithm kept evaluating after the budget was used
  up (native code; a Python algorithm doing so ends as a timeout).
* ``harness_error``: the benchmark or its environment failed before the code
  was used (not the candidate's fault).
* ``not_evaluated``: the method's budget was used up before the evaluation.
* ``other``: anything else.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

from ..problem import HARNESS_ERROR_PREFIX

CATEGORIES = (
    "valid",
    "no_code",
    "compile_error",
    "runtime_error",
    "timeout",
    "budget_misuse",
    "harness_error",
    "not_evaluated",
    "other",
)

_PY_COMPILE = ("SyntaxError", "IndentationError", "TabError")
_PY_EXCEPTION = re.compile(r"\b([A-Za-z_][\w.]*(?:Error|Exception|Warning|Exit))\b")
_SIGNAL = re.compile(r"crashed \(([^)]*)\)")


# BLADE replaces a reply without code by a placeholder that fails with this
# message (a raise in Python, compile_error! in Rust, ...).
_NO_CODE = "Could not extract generated code"


def failure_category(
    error: str | None, code: str | None = None, language: str = "python"
) -> tuple[str, str]:
    """The failure category of one candidate.

    Args:
        error: The candidate's error text (``Solution.error``; empty or None
            for a valid candidate).
        code: The candidate's code (empty or None when the reply had none).
        language: The candidate's language.

    Returns:
        tuple[str, str]: The category (one of :data:`CATEGORIES`) and a
        detail: the Python exception type, ``"library"`` or ``"interface"``
        for compile errors outside the language or of the registration,
        ``"panic"``/``"exception"``/``"crash"`` for native runtime errors,
        or "".
    """
    error = str(error or "").strip()
    if not code or not str(code).strip() or _NO_CODE in str(code):
        return ("no_code", "")
    if not error:
        return ("valid", "")
    if error.startswith(HARNESS_ERROR_PREFIX.strip()[:40]):
        return ("harness_error", "")
    if error.startswith("Budget is exhausted"):
        return ("not_evaluated", "")
    if "timed out" in error or "did not finish within the time limit" in error:
        return ("timeout", "")
    if "kept evaluating after the budget" in error:
        return ("budget_misuse", "")

    native = language not in ("python", "", None)
    if native:
        if "did not compile" in error:
            detail = "library" if "Only these libraries are available" in error else ""
            return ("compile_error", detail)
        if "was not registered" in error or "could not be loaded" in error:
            return ("compile_error", "interface")
        if "raised an error" in error:
            detail = "panic" if "panic" in error.lower() else "exception"
            return ("runtime_error", detail)
        if "crashed" in error or "stopped the process" in error:
            match = _SIGNAL.search(error)
            return ("runtime_error", "crash" if match else "exit")
        if "unexpected status" in error or "stopped before all runs" in error:
            return ("runtime_error", "other")
        return ("other", "")

    match = _PY_EXCEPTION.search(error)
    exc = match.group(1).rsplit(".", 1)[-1] if match else ""
    if exc in _PY_COMPILE:
        return ("compile_error", exc)
    if exc:
        return ("runtime_error", exc)
    return ("other", "")


def add_failure_categories(data: pd.DataFrame) -> pd.DataFrame:
    """Add ``category`` and ``category_detail`` columns to candidate rows
    (with ``error``, ``code`` and ``language`` columns; a missing language
    is Python)."""
    data = data.copy()
    languages = (
        data["language"] if "language" in data else pd.Series("python", data.index)
    )
    pairs = [
        failure_category(err, code, lang or "python")
        for err, code, lang in zip(
            data.get("error", pd.Series("", data.index)),
            data.get("code", pd.Series("", data.index)),
            languages.fillna("python"),
        )
    ]
    data["category"] = [p[0] for p in pairs]
    data["category_detail"] = [p[1] for p in pairs]
    return data


def category_table(data: pd.DataFrame, by: str = "language") -> pd.DataFrame:
    """Fraction of candidates per category, per value of ``by``.

    Args:
        data: Candidate rows with a ``category`` column
            (:func:`add_failure_categories`).
        by: Column to group by (e.g. ``"language"`` or ``"problem_name"``).

    Returns:
        pd.DataFrame: One row per group, a column per category (fractions)
        and ``n`` (number of candidates).
    """
    counts = pd.crosstab(data[by], data["category"])
    for category in CATEGORIES:
        if category not in counts:
            counts[category] = 0
    counts = counts[list(CATEGORIES)]
    n = counts.sum(axis=1)
    table = counts.div(n.replace(0, np.nan), axis=0)
    table = table.loc[:, (counts.sum(axis=0) > 0).values]
    table["n"] = n
    return table


def _parents(value) -> list[str]:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return []
    if isinstance(value, str):
        value = value.strip()
        if not value or value == "[]":
            return []
        return [v.strip(" '\"") for v in value.strip("[]").split(",") if v.strip()]
    return [str(v) for v in value]


def repair_table(data: pd.DataFrame, by: str = "language") -> pd.DataFrame:
    """How often the child of a candidate is valid, by the parent's category.

    A child is counted once per parent it has (LLaMEA's mutation has one).
    Repair success after a compile error is the ``valid_rate`` in the rows
    with ``parent_category == "compile_error"``; compare it with the rows of
    ``runtime_error`` (for Python: tracebacks).

    Args:
        data: Candidate rows with ``id``, ``parent_ids``, ``category`` and
            the ``by`` column; ids are looked up within the same run
            (column ``run`` when present).
        by: Column to group by besides the parent's category.

    Returns:
        pd.DataFrame: Columns ``by``, ``parent_category``, ``children``,
        ``valid`` and ``valid_rate``.
    """
    run_col = "run" if "run" in data else None
    lookup = {}
    for row in data.itertuples(index=False):
        key = (getattr(row, run_col) if run_col else None, str(row.id))
        lookup[key] = row.category
    rows = []
    for row in data.itertuples(index=False):
        run = getattr(row, run_col) if run_col else None
        for parent in _parents(row.parent_ids):
            category = lookup.get((run, parent))
            if category is None:
                continue
            rows.append(
                {
                    by: getattr(row, by),
                    "parent_category": category,
                    "child_valid": row.category == "valid",
                }
            )
    columns = [by, "parent_category", "children", "valid", "valid_rate"]
    if not rows:
        return pd.DataFrame(columns=columns)
    pairs = pd.DataFrame(rows)
    table = (
        pairs.groupby([by, "parent_category"])["child_valid"]
        .agg(children="size", valid="sum")
        .reset_index()
    )
    table["valid_rate"] = table["valid"] / table["children"]
    return table[columns]
