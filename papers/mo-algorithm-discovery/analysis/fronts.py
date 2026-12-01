"""Rebuild the Pareto fronts of LLaMEA-MO runs from their logs.

BLADE only test-evaluates one representative per run, so the fronts are
reconstructed from every candidate in ``run-*/log.jsonl``.

Usage::

    uv run python papers/mo-algorithm-discovery/analysis/fronts.py \
        papers/mo-algorithm-discovery/results/pilot

Prints, per run, the number of candidates (valid / total), the front size,
the hypervolume (reference point (0, 0), objectives are AOCC in [0, 1]) and
the front members; writes ``fronts.csv`` (all candidates with a
``on_front`` column) to the results folder.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import pandas as pd

OBJECTIVES = ("obj_a", "obj_b")


def load_run(log_path: Path) -> pd.DataFrame:
    rows = []
    with open(log_path) as fh:
        for i, line in enumerate(fh):
            entry = json.loads(line)
            fitness = entry.get("fitness")
            values = {}
            for key in OBJECTIVES:
                value = fitness.get(key) if isinstance(fitness, dict) else None
                try:
                    value = float(value)
                except (TypeError, ValueError):
                    value = math.nan
                values[key] = value
            rows.append(
                {
                    "index": i,
                    "id": entry.get("id"),
                    "name": entry.get("name"),
                    "generation": entry.get("generation"),
                    "parent_ids": entry.get("parent_ids"),
                    "description": entry.get("description"),
                    "error": bool(entry.get("error")),
                    **values,
                }
            )
    return pd.DataFrame(rows)


def pareto_mask(points: list[tuple[float, float]]) -> list[bool]:
    """Non-dominated points (maximisation of both objectives)."""
    mask = []
    for i, (a, b) in enumerate(points):
        dominated = any(
            (a2 >= a and b2 >= b) and (a2 > a or b2 > b)
            for j, (a2, b2) in enumerate(points)
            if j != i
        )
        mask.append(not dominated)
    return mask


def hypervolume(front: list[tuple[float, float]], ref=(0.0, 0.0)) -> float:
    """2-D hypervolume of a maximisation front w.r.t. ``ref``."""
    pts = sorted({p for p in front if p[0] > ref[0] and p[1] > ref[1]}, reverse=True)
    hv, last_b = 0.0, ref[1]
    for a, b in pts:  # a descending, b ascending along the front
        if b > last_b:
            hv += (a - ref[0]) * (b - last_b)
            last_b = b
    return hv


def problem_of(run_dir: Path) -> str:
    """The problem name, from the run folder name (run-<method>-<problem>-<seed>)."""
    for part in run_dir.name.split("-"):
        if part.startswith("BBOB_Pair"):
            return part
    return run_dir.name


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    args = parser.parse_args()

    tables = []
    for log in sorted(args.results.glob("run-*/log.jsonl")):
        run = log.parent
        df = load_run(log)
        if df.empty:
            continue
        valid = df.dropna(subset=list(OBJECTIVES))
        valid = valid[
            valid[list(OBJECTIVES)].apply(lambda r: all(map(math.isfinite, r)), axis=1)
        ]
        points = list(zip(valid.obj_a, valid.obj_b))
        mask = pareto_mask(points)
        df["on_front"] = False
        df.loc[valid.index[mask], "on_front"] = True
        df["run"] = run.name
        df["problem"] = problem_of(run)
        front = valid[mask].sort_values("obj_a")
        print(
            f"{run.name}: {len(valid)}/{len(df)} valid, front {len(front)}, "
            f"HV {hypervolume(points):.4f}, best a {valid.obj_a.max():.3f}, "
            f"best b {valid.obj_b.max():.3f}"
        )
        for _, row in front.iterrows():
            print(
                f"    a={row.obj_a:.3f} b={row.obj_b:.3f} gen={row.generation} "
                f"{row['name']}"
            )
        tables.append(df)
    if tables:
        out = args.results / "fronts.csv"
        pd.concat(tables).to_csv(out, index=False)
        print(f"wrote {out}")
    else:
        print("no runs with log.jsonl found")


if __name__ == "__main__":
    main()
