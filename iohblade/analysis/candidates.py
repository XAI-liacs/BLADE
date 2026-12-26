"""One table of all candidates of an experiment, with their cost.

:func:`load_candidates` reads an experiment folder (read only) and returns a
row per evaluated candidate with the run it belongs to, its language,
fitness, failure category (:mod:`.failures`), code metrics
(:mod:`.code_metrics`), LLM tokens, compile time and the CPU and wall-clock
time of its runs. :func:`run_summary` aggregates these per run.
"""

from __future__ import annotations

import json
import math
import os

import numpy as np
import pandas as pd

from .code_metrics import code_metrics
from .failures import add_failure_categories

# Lines of code used to recognise a candidate in the LLM's reply.
_MATCH_CHARS = 400


def _read_jsonl(path: str) -> list[dict]:
    rows = []
    if not os.path.exists(path):
        return rows
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:  # a line that is being written
                continue
    return rows


def _number(value) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return float("nan")
    return number


def llm_replies(conversation_log: str) -> list[dict]:
    """The LLM replies of a run's ``conversationlog.jsonl``, each with the
    tokens of its prompt (the client message before it) and of the reply.

    Returns:
        list[dict]: ``content``, ``prompt_tokens`` and ``completion_tokens``
        per reply, in order.
    """
    replies = []
    prompt_tokens = float("nan")
    for entry in _read_jsonl(conversation_log):
        if entry.get("role") == "client":
            prompt_tokens = _number(entry.get("tokens"))
            continue
        replies.append(
            {
                "content": str(entry.get("content", "")),
                "prompt_tokens": prompt_tokens,
                "completion_tokens": _number(entry.get("tokens")),
            }
        )
        prompt_tokens = float("nan")
    return replies


def match_tokens(codes: list[str], replies: list[dict]) -> list[tuple[float, float]]:
    """Prompt and completion tokens for each candidate.

    A candidate is matched to the first unused reply that contains the start
    of its code (methods may log evaluations in another order than the
    replies came in). Candidates without code, or whose code is not found,
    get the unused replies in order.

    Args:
        codes: The candidates' code, in logging order.
        replies: :func:`llm_replies` of the same run.

    Returns:
        list[tuple[float, float]]: (prompt, completion) tokens per
        candidate; NaN when no reply is left.
    """
    used = [False] * len(replies)
    result: list[tuple[float, float] | None] = [None] * len(codes)
    for i, code in enumerate(codes):
        key = (code or "").strip()[:_MATCH_CHARS]
        if not key:
            continue
        for j, reply in enumerate(replies):
            if not used[j] and key in reply["content"]:
                used[j] = True
                result[i] = (reply["prompt_tokens"], reply["completion_tokens"])
                break
    free = (j for j in range(len(replies)) if not used[j])
    for i in range(len(codes)):
        if result[i] is None:
            j = next(free, None)
            if j is None:
                result[i] = (float("nan"), float("nan"))
            else:
                used[j] = True
                result[i] = (
                    replies[j]["prompt_tokens"],
                    replies[j]["completion_tokens"],
                )
    return result  # type: ignore[return-value]


def _timing(metadata) -> dict[str, float]:
    metadata = metadata if isinstance(metadata, dict) else {}
    runs = metadata.get("performance_data") or []
    cpu = [_number(r.get("cpu_s")) for r in runs if isinstance(r, dict)]
    wall = [_number(r.get("wall_s")) for r in runs if isinstance(r, dict)]
    build = metadata.get("build") or {}
    return {
        "n_func_runs": float(len(runs)),
        "cpu_s": float(np.nansum(cpu)) if cpu else float("nan"),
        "wall_s": float(np.nansum(wall)) if wall else float("nan"),
        "build_cpu_s": _number(build.get("build_cpu_s")),
        "build_wall_s": _number(build.get("build_wall_s")),
        "build_cached": (
            bool(build["build_cached"]) if "build_cached" in build else np.nan
        ),
    }


def _fitness(value) -> float:
    if isinstance(value, dict):
        return float("nan")
    number = _number(value)
    return number if math.isfinite(number) else float("nan")


def load_candidates(
    experiment_dir: str, include_running: bool = False, metrics: bool = True
) -> pd.DataFrame:
    """All candidates of an experiment, one row each.

    Args:
        experiment_dir: The experiment folder (with ``experiment.log``).
        include_running: Also read runs that are not finished.
        metrics: Add the code metrics of :func:`.code_metrics.code_metrics`.

    Returns:
        pd.DataFrame: Columns of the logged solutions (``id``, ``name``,
        ``code``, ``error``, ``parent_ids``, ``generation``, ...), the run
        (``method_name``, ``problem_name``, ``seed``, ``run``, ``_id``),
        ``language``, ``fitness`` (NaN for failures), ``category`` and
        ``category_detail``, ``prompt_tokens`` and ``completion_tokens``,
        ``n_func_runs``, ``cpu_s`` and ``wall_s`` (summed over the
        candidate's BBOB runs), ``build_cpu_s``, ``build_wall_s``,
        ``build_cached`` and, with ``metrics``, the code metrics.
    """
    from ..loggers import ExperimentLogger

    logger = ExperimentLogger(experiment_dir, read=True)
    _, problems = logger.get_methods_problems()
    if include_running:  # problems whose runs have not finished yet
        progress = getattr(logger, "progress", None) or {}
        for entry in progress.get("runs", []) or []:
            name = entry.get("problem_name")
            if name and name not in problems:
                problems.append(name)
    frames = []
    for problem in problems:
        data = logger.get_problem_data(problem, include_running=include_running)
        if len(data):
            frames.append(data)
    if not frames:
        return pd.DataFrame()
    data = pd.concat(frames, ignore_index=True)
    if "language" not in data:
        data["language"] = "python"
    data["language"] = data["language"].fillna("python")
    data["fitness"] = [_fitness(v) for v in data["fitness"]]
    data = add_failure_categories(data)
    data.loc[data["category"] != "valid", "fitness"] = float("nan")

    tokens = pd.DataFrame(
        index=data.index, columns=["prompt_tokens", "completion_tokens"]
    )
    for run, rows in data.groupby("run", sort=False):
        run_dir = run
        if not os.path.isdir(run_dir):  # relative to the experiment folder
            run_dir = os.path.join(experiment_dir, run)
        replies = llm_replies(os.path.join(run_dir, "conversationlog.jsonl"))
        matched = match_tokens(list(rows["code"].fillna("")), replies)
        tokens.loc[rows.index] = matched
    data["prompt_tokens"] = tokens["prompt_tokens"].astype(float)
    data["completion_tokens"] = tokens["completion_tokens"].astype(float)

    timing = pd.DataFrame(
        [_timing(m) for m in data.get("metadata", [None] * len(data))]
    )
    data = pd.concat([data.reset_index(drop=True), timing], axis=1)
    if metrics:
        rows = [
            code_metrics(code or "", lang)
            for code, lang in zip(data["code"].fillna(""), data["language"])
        ]
        data = pd.concat([data, pd.DataFrame(rows)], axis=1)
    return data


def run_summary(candidates: pd.DataFrame) -> pd.DataFrame:
    """Per run: the best fitness, the share of valid candidates and the
    summed cost.

    Args:
        candidates: :func:`load_candidates`.

    Returns:
        pd.DataFrame: One row per run with ``method_name``, ``problem_name``,
        ``language``, ``seed``, ``candidates``, ``valid_rate``,
        ``best_fitness``, ``prompt_tokens``, ``completion_tokens``,
        ``build_wall_s`` (uncached builds), ``cpu_s`` and ``wall_s``, and
        ``cpu_s_best`` (the CPU time of the best candidate's runs).
    """
    rows = []
    for run, group in candidates.groupby("run", sort=False):
        valid = group["category"] == "valid"
        best = group["fitness"].idxmax() if valid.any() else None
        uncached = group["build_cached"] == False  # noqa: E712 (NaN-safe)
        rows.append(
            {
                "run": run,
                "method_name": group["method_name"].iloc[0],
                "problem_name": group["problem_name"].iloc[0],
                "language": group["language"].iloc[0],
                "seed": group["seed"].iloc[0],
                "candidates": len(group),
                "valid_rate": float(valid.mean()),
                "best_fitness": (
                    float(group.loc[best, "fitness"]) if best is not None else np.nan
                ),
                "prompt_tokens": float(group["prompt_tokens"].sum()),
                "completion_tokens": float(group["completion_tokens"].sum()),
                "build_wall_s": float(group.loc[uncached, "build_wall_s"].sum()),
                "cpu_s": float(group["cpu_s"].sum()),
                "wall_s": float(group["wall_s"].sum()),
                "cpu_s_best": (
                    float(group.loc[best, "cpu_s"]) if best is not None else np.nan
                ),
            }
        )
    return pd.DataFrame(rows)
