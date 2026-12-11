"""Summarise the P2 baselines and compare them with the main LLaMEA-MO runs.

Usage::

    uv run python papers/mo-algorithm-discovery/analysis/baselines.py \
        papers/mo-algorithm-discovery/results

Reads ``baselines/so`` (LLaMEA-SO on single functions and on the mean of a
pair), ``baselines/rs`` (RandomSearch, both objectives) and
``main/shard-*`` (LLaMEA-MO), and writes to ``baselines/``:

* ``summary_so.csv``: per SO problem, the best training AOCC of each run
  (median / min / max over runs); for the mean problems also the two
  per-function scores of each run's best candidate;
* ``summary_rs.csv``: per pair, median HV and front size of RandomSearch
  (same reconstruction as ``fronts.py``);
* ``comparison.csv``: per cross-group pair, MO vs RS hypervolume, the best
  per-function score of MO vs SO-a / SO-b, and whether the SO-mean best
  candidates are dominated by the pooled MO front of that pair.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

import pandas as pd
from fronts import OBJECTIVES, hypervolume, load_run, pareto_mask


def finite(x) -> float:
    try:
        x = float(x)
    except (TypeError, ValueError):
        return math.nan
    return x if math.isfinite(x) else math.nan


def run_problem(run: Path) -> str:
    return re.match(r"run-.+?-(BBOB_[A-Za-z]+_f\d+(?:_f\d+)?)-\d+$", run.name)[1]


def pair_key(problem: str) -> str:
    return "_".join(re.findall(r"f\d+", problem))


def so_runs(folder: Path) -> pd.DataFrame:
    rows = []
    for log in sorted(folder.glob("run-*/log.jsonl")):
        best, best_meta = math.nan, {}
        n = valid = 0
        with open(log) as fh:
            for line in fh:
                entry = json.loads(line)
                n += 1
                fit = finite(entry.get("fitness"))
                if math.isnan(fit):
                    continue
                valid += 1
                if math.isnan(best) or fit > best:
                    best, best_meta = fit, entry.get("metadata") or {}
        if isinstance(best_meta, str):
            best_meta = json.loads(best_meta or "{}")
        aucs = {}
        for d in best_meta.get("performance_data", []):
            aucs.setdefault(d["objective"], []).append(d["auc"])
        rows.append(
            {
                "problem": run_problem(log.parent),
                "run": log.parent.name,
                "best": best,
                "best_a": sum(aucs["obj_a"]) / len(aucs["obj_a"])
                if "obj_a" in aucs
                else math.nan,
                "best_b": sum(aucs["obj_b"]) / len(aucs["obj_b"])
                if "obj_b" in aucs
                else math.nan,
                "valid": valid / n if n else math.nan,
                "n": n,
            }
        )
    return pd.DataFrame(rows)


def mo_runs(folders: list[Path]) -> tuple[pd.DataFrame, dict]:
    """Per-run HV / front size, and the pooled valid points per pair."""
    rows, points = [], {}
    for folder in folders:
        for log in sorted(folder.glob("run-*/log.jsonl")):
            df = load_run(log)
            valid = df.dropna(subset=list(OBJECTIVES))
            valid = valid[
                valid.obj_a.map(math.isfinite) & valid.obj_b.map(math.isfinite)
            ]
            pts = list(zip(valid.obj_a, valid.obj_b))
            pair = pair_key(run_problem(log.parent))
            points.setdefault(pair, []).extend(pts)
            rows.append(
                {
                    "pair": pair,
                    "run": log.parent.name,
                    "hv": hypervolume(pts),
                    "front": sum(pareto_mask(pts)),
                    "uniq": len({p for p, m in zip(pts, pareto_mask(pts)) if m}),
                    "best_a": valid.obj_a.max(),
                    "best_b": valid.obj_b.max(),
                    "valid": len(valid) / len(df) if len(df) else math.nan,
                }
            )
    return pd.DataFrame(rows), points


def dominated(p, front) -> bool:
    return any(a >= p[0] and b >= p[1] and (a, b) != tuple(p) for a, b in front)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    args = parser.parse_args()
    base = args.results / "baselines"

    so = so_runs(base / "so")
    so_sum = (
        so.groupby("problem")
        .agg(
            best_med=("best", "median"),
            best_min=("best", "min"),
            best_max=("best", "max"),
            a_med=("best_a", "median"),
            b_med=("best_b", "median"),
            valid=("valid", "mean"),
            n=("best", "size"),
        )
        .round(4)
    )
    so_sum.to_csv(base / "summary_so.csv")
    print("SO (best training AOCC per run, over runs):")
    print(so_sum.to_string())

    rs, _ = mo_runs([base / "rs"])
    rs_sum = (
        rs.groupby("pair")
        .agg(
            hv_med=("hv", "median"),
            hv_min=("hv", "min"),
            hv_max=("hv", "max"),
            front_med=("front", "median"),
            uniq_med=("uniq", "median"),
            best_a=("best_a", "max"),
            best_b=("best_b", "max"),
            valid=("valid", "mean"),
            n=("hv", "size"),
        )
        .round(4)
    )
    rs_sum.to_csv(base / "summary_rs.csv")
    print("\nRandomSearch (per pair):")
    print(rs_sum.to_string())

    mo, mo_points = mo_runs(sorted((args.results / "main").glob("shard-*")))
    so_best = so.groupby("problem").best.median()
    rows = []
    for pair in rs_sum.index:
        fa, fb = pair.split("_")
        mo_pair = mo[mo.pair == pair]
        pts = mo_points.get(pair, [])
        front = [p for p, m in zip(pts, pareto_mask(pts)) if m]
        means = so[so.problem == f"BBOB_Mean_{pair}"]
        rows.append(
            {
                "pair": pair,
                "hv_mo": mo_pair.hv.median(),
                "hv_rs": rs_sum.loc[pair, "hv_med"],
                "best_a_mo": mo_pair.best_a.median(),
                "best_a_so": so_best.get(f"BBOB_SO_{fa}", math.nan),
                "best_b_mo": mo_pair.best_b.median(),
                "best_b_so": so_best.get(f"BBOB_SO_{fb}", math.nan),
                "mean_so": means.best.median(),
                "mean_mo_best": max(((a + b) / 2 for a, b in pts), default=math.nan),
                "so_mean_dominated": f"{sum(dominated((r.best_a, r.best_b), front) for r in means.itertuples())}/{len(means)}",
            }
        )
    comp = pd.DataFrame(rows).set_index("pair").round(4)
    comp.to_csv(base / "comparison.csv")
    print("\nComparison (medians over runs; mean_mo_best pooled over MO runs):")
    print(comp.to_string())


if __name__ == "__main__":
    main()
