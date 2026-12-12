"""Export the MO-study results as JSON tables for the results dashboard.

Usage::

    uv run python papers/mo-algorithm-discovery/analysis/export_dashboard.py \
        <results folder> <output folder>

Reads ``main/shard-*`` (LLaMEA-MO), ``baselines/rs`` (RandomSearch) and
``baselines/so`` (LLaMEA-SO) and writes, each as ``{"rows": [...], "meta":
[...]}`` with this script's own text in ``meta``:

* ``points.json``: every valid candidate (finite score on both functions) of
  the MO and RS runs, and the best candidate of each SO-mean run, with its
  scores, generation, name, short id (``r<run>.c<call>``, ``so<run>.c<call>``
  for LLaMEA-SO: line ``call`` of that run's ``log.jsonl``), whether it is on
  its own run's front and on the front pooled over all runs of that method
  and pair;
* ``runs.json``: per run: hypervolume (raw and normalised), front size,
  distinct front points, valid share, best score per function;
* ``progress.json``: per run, the hypervolume of the front so far after every
  10 LLM calls;
* ``specialists.json``: per function, the best training AOCC of each
  single-function LLaMEA-SO run;
* ``human.json``: per pair, the scores of the human-designed baselines
  (``results/human_baselines/aocc.csv`` of ``run_human_baselines.py``), one
  row per algorithm and repetition.

Normalised hypervolume divides each objective by the best AOCC any method
(the human baselines included) reached on that function (training
instances), so that pairs with a hard function (f15) are comparable with the
others.
"""

from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path

import pandas as pd
from fronts import hypervolume, load_run, pareto_mask

from iohblade.benchmarks.BBOB.bbob_pair import BBOB_Pair

STEP = 10  # LLM calls between progress points


def finite(x) -> float:
    try:
        x = float(x)
    except (TypeError, ValueError):
        return math.nan
    return x if math.isfinite(x) else math.nan


def parse_run(run: Path) -> tuple[str, str, int]:
    """(method, problem, run index) from run-<method>-<model>-<problem>-<k>."""
    m = re.match(r"run-(.+?)-qwen.*?-(BBOB_[A-Za-z]+_f\d+(?:_f\d+)?)-(\d+)$", run.name)
    return m[1], m[2], int(m[3])


def pair_of(problem: str) -> str:
    return "/".join(re.findall(r"f\d+", problem))


def two_objective_runs(folder: Path, method: str):
    for log in sorted(folder.glob("run-*/log.jsonl")):
        _, problem, k = parse_run(log.parent)
        df = load_run(log)
        df["valid"] = df.obj_a.map(math.isfinite) & df.obj_b.map(math.isfinite)
        yield pair_of(problem), k, df


def so_runs(folder: Path):
    for log in sorted(folder.glob("run-*/log.jsonl")):
        _, problem, k = parse_run(log.parent)
        best, best_entry = math.nan, None
        with open(log) as fh:
            for i, line in enumerate(fh):
                entry = json.loads(line)
                fit = finite(entry.get("fitness"))
                if not math.isnan(fit) and (math.isnan(best) or fit > best):
                    best, best_entry = fit, (i, entry)
        yield problem, k, best, best_entry


def mean_aucs(entry: dict) -> dict:
    meta = entry.get("metadata") or {}
    if isinstance(meta, str):
        meta = json.loads(meta or "{}")
    aucs = {}
    for d in meta.get("performance_data", []):
        aucs.setdefault(d["objective"], []).append(d["auc"])
    return {k: sum(v) / len(v) for k, v in aucs.items()}


def main():
    results, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    code = Path(__file__).read_text()

    points, runs, progress = [], [], []
    pooled: dict[tuple[str, str], list[int]] = {}
    sources = [(f, "LLaMEA-MO") for f in sorted((results / "main").glob("shard-*"))]
    sources.append((results / "baselines" / "rs", "RandomSearch"))
    for folder, method in sources:
        for pair, k, df in two_objective_runs(folder, method):
            valid = df[df.valid]
            pts = list(zip(valid.obj_a, valid.obj_b))
            mask = pareto_mask(pts)
            for (idx, row), on_front in zip(valid.iterrows(), mask):
                pooled.setdefault((method, pair), []).append(len(points))
                points.append(
                    {
                        "method": method,
                        "pair": pair,
                        "run": k,
                        "call": int(row["index"]) + 1,
                        "id": f"r{k}.c{int(row['index']) + 1}",
                        "gen": int(finite(row.generation))
                        if not math.isnan(finite(row.generation))
                        else None,
                        "name": row["name"],
                        "a": round(row.obj_a, 5),
                        "b": round(row.obj_b, 5),
                        "front_run": bool(on_front),
                        "front_pooled": False,
                    }
                )
            front = {p for p, m in zip(pts, mask) if m}
            runs.append(
                {
                    "method": method,
                    "pair": pair,
                    "run": k,
                    "hv": round(hypervolume(pts), 5),
                    "front": int(sum(mask)),
                    "distinct": len(front),
                    "valid": round(len(valid) / len(df), 4) if len(df) else None,
                    "best_a": round(valid.obj_a.max(), 5) if len(valid) else None,
                    "best_b": round(valid.obj_b.max(), 5) if len(valid) else None,
                    "_pts": pts,
                }
            )
            for n in range(STEP, len(df) + 1, STEP):
                part = df.iloc[:n]
                part = part[part.valid]
                progress.append(
                    {
                        "method": method,
                        "pair": pair,
                        "run": k,
                        "calls": n,
                        "hv": round(hypervolume(list(zip(part.obj_a, part.obj_b))), 5),
                    }
                )

    for idxs in pooled.values():
        pts = [(points[i]["a"], points[i]["b"]) for i in idxs]
        for i, m in zip(idxs, pareto_mask(pts)):
            points[i]["front_pooled"] = bool(m)

    specialists, so_mean = [], []
    for problem, k, best, entry in so_runs(results / "baselines" / "so"):
        if problem.startswith("BBOB_SO_"):
            specialists.append(
                {
                    "function": problem.removeprefix("BBOB_SO_"),
                    "run": k,
                    "best": round(best, 5),
                }
            )
        elif entry is not None:
            aucs = mean_aucs(entry[1])
            so_mean.append(
                {
                    "method": "LLaMEA-SO (mean)",
                    "pair": pair_of(problem),
                    "run": k,
                    "call": entry[0] + 1,
                    "id": f"so{k}.c{entry[0] + 1}",
                    "gen": int(finite(entry[1].get("generation"))),
                    "name": entry[1].get("name"),
                    "a": round(aucs["obj_a"], 5),
                    "b": round(aucs["obj_b"], 5),
                    "front_run": True,
                    "front_pooled": False,
                }
            )
    by_pair: dict[str, list[dict]] = {}
    for p in so_mean:
        by_pair.setdefault(p["pair"], []).append(p)
    for group in by_pair.values():
        for p, m in zip(group, pareto_mask([(p["a"], p["b"]) for p in group])):
            p["front_pooled"] = bool(m)
    points += so_mean

    # Human-designed baselines (run_human_baselines.py): one point per pair,
    # algorithm and repetition, on the same instances as the objectives.
    human = []
    human_csv = results / "human_baselines" / "aocc.csv"
    if human_csv.exists():
        aocc = pd.read_csv(human_csv)
        for pair_t in sorted({p["pair"] for p in points}):
            fa, fb = (int(f[1:]) for f in pair_t.split("/"))
            problem = BBOB_Pair(fid_a=fa, fid_b=fb, dims=[10])
            inst = {
                key: (fid, set(iids))
                for key, fid, iids in problem._objective_instances(False)
            }
            for (alg, rep), g in aocc.groupby(["algorithm", "rep"]):
                score = {
                    key: g[(g.fid == fid) & g.iid.isin(iids)].aocc.mean()
                    for key, (fid, iids) in inst.items()
                }
                human.append(
                    {
                        "algorithm": alg,
                        "pair": pair_t,
                        "rep": int(rep),
                        "a": round(float(score["obj_a"]), 5),
                        "b": round(float(score["obj_b"]), 5),
                    }
                )

    # Normalise each function by the best AOCC any method reached on it.
    best_f: dict[str, float] = {}
    for h in human:
        fa, fb = h["pair"].split("/")
        best_f[fa] = max(best_f.get(fa, 0), h["a"])
        best_f[fb] = max(best_f.get(fb, 0), h["b"])
    for p in points:
        fa, fb = p["pair"].split("/")
        best_f[fa] = max(best_f.get(fa, 0), p["a"])
        best_f[fb] = max(best_f.get(fb, 0), p["b"])
    for s in specialists:
        best_f[s["function"]] = max(best_f.get(s["function"], 0), s["best"])
    for r in runs:
        fa, fb = r["pair"].split("/")
        pts = [(a / best_f[fa], b / best_f[fb]) for a, b in r.pop("_pts")]
        r["hv_norm"] = round(hypervolume(pts), 5)
        r["ref_a"], r["ref_b"] = round(best_f[fa], 5), round(best_f[fb], 5)

    meta = [
        {
            "label": "export_dashboard.py",
            "value": code,
            "type": "code",
            "lang": "python",
        },
        {
            "label": "Input",
            "value": "results/main/shard-*, results/baselines/{rs,so} run-*/log.jsonl",
        },
    ]
    for name, rows in [
        ("points", points),
        ("runs", runs),
        ("progress", progress),
        ("specialists", specialists),
        ("human", human),
    ]:
        with open(out / f"{name}.json", "w") as fh:
            json.dump({"rows": rows, "meta": meta}, fh, separators=(",", ":"))
        print(
            f"{name}: {len(rows)} rows, {(out / f'{name}.json').stat().st_size / 1e3:.0f} kB"
        )


if __name__ == "__main__":
    main()
