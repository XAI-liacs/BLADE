"""CodeBLEU similarity of the algorithms on the LLaMEA-MO Pareto fronts.

Usage::

    uv run python papers/mo-algorithm-discovery/analysis/code_similarity.py \
        <results folder> <output folder> [--n-jobs 32]

For every pair, takes the algorithms on each run's front (distinct code) and
computes the CodeBLEU of every two of them (Python grammar; the mean of both
directions, since CodeBLEU is not symmetric). Writes, each as ``{"rows",
"meta"}`` JSON with this script's text in ``meta``:

* ``sim_members.json``: the algorithms on the pooled front of each pair
  (index in order of the score on function A, short id ``r<run>.c<call>``
  (line ``call`` of that run's ``log.jsonl``), name, run, scores);
* ``sim_matrix.json``: CodeBLEU of every two pooled-front algorithms;
* ``sim_summary.json``: per pair, the mean CodeBLEU of two run-front
  algorithms from the same run and from different runs, of two pooled-front
  algorithms, and Spearman's rho between CodeBLEU and the distance of the
  two algorithms in objective space;
* ``sim_dist.json``: per pair, the mean CodeBLEU of run-front algorithm
  pairs binned by their distance in objective space.

Also writes ``code_similarity.csv`` (the summary) to the output folder.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd
from fronts import load_run, pareto_mask
from joblib import Parallel, delayed
from scipy.stats import spearmanr

BINS = [0, 0.05, 0.1, 0.2, 0.3, 0.5, 1.5]


def _codebleu():
    """calc_codebleu with the installed Python grammar (no download)."""
    import codebleu.codebleu as cbm
    import tree_sitter_python
    from tree_sitter import Language

    language = Language(tree_sitter_python.language())
    cbm.get_tree_sitter_language = lambda lang: language
    return cbm.calc_codebleu


def similarity_block(
    jobs: list[tuple[int, int, str, str]]
) -> list[tuple[int, int, float]]:
    calc = _codebleu()
    out = []
    for i, j, ci, cj in jobs:
        s1 = calc([ci], [cj], "python")["codebleu"]
        s2 = calc([cj], [ci], "python")["codebleu"]
        out.append((i, j, (s1 + s2) / 2))
    return out


def front_members(results: Path) -> pd.DataFrame:
    """Distinct-code algorithms on each LLaMEA-MO run's front."""
    rows = []
    for log in sorted((results / "main").glob("shard-*/run-*/log.jsonl")):
        m = re.search(r"BBOB_Pair_f(\d+)_f(\d+)-(\d+)$", log.parent.name)
        pair, run = f"f{m[1]}/f{m[2]}", int(m[3])
        df = load_run(log)
        codes = [json.loads(line).get("code", "") for line in open(log)]
        df["code"] = codes
        df = df[df.obj_a.map(math.isfinite) & df.obj_b.map(math.isfinite)]
        mask = pareto_mask(list(zip(df.obj_a, df.obj_b)))
        front = df[mask].drop_duplicates("code")
        for _, r in front.iterrows():
            rows.append(
                {
                    "pair": pair,
                    "run": run,
                    "name": r["name"],
                    "call": int(r["index"]) + 1,
                    "a": r.obj_a,
                    "b": r.obj_b,
                    "code": r.code,
                }
            )
    members = pd.DataFrame(rows)
    # pooled front of the pair (over its runs)
    members["pooled"] = False
    for pair, g in members.groupby("pair"):
        mask = pareto_mask(list(zip(g.a, g.b)))
        members.loc[g.index[mask], "pooled"] = True
    return members.reset_index(drop=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--n-jobs", type=int, default=16)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    code_text = Path(__file__).read_text()

    members = front_members(args.results)
    print(members.groupby("pair").size().to_string())
    jobs = []
    for pair, g in members.groupby("pair"):
        for i, j in itertools.combinations(g.index, 2):
            jobs.append((i, j, members.code[i], members.code[j]))
    print(f"{len(jobs)} algorithm pairs")
    chunks = [jobs[k : k + 200] for k in range(0, len(jobs), 200)]
    parts = Parallel(n_jobs=args.n_jobs, verbose=2)(
        delayed(similarity_block)(c) for c in chunks
    )
    sims = pd.DataFrame([s for part in parts for s in part], columns=["i", "j", "cb"])
    sims["pair"] = members.pair[sims.i].values
    sims["same_run"] = members.run[sims.i].values == members.run[sims.j].values
    sims["both_pooled"] = members.pooled[sims.i].values & members.pooled[sims.j].values
    sims["dist"] = np.hypot(
        members.a[sims.i].values - members.a[sims.j].values,
        members.b[sims.i].values - members.b[sims.j].values,
    )

    summary, dist_rows = [], []
    for pair, g in sims.groupby("pair"):
        rho, p = spearmanr(g.cb, g.dist) if len(g) > 2 else (math.nan, math.nan)
        summary.append(
            {
                "pair": pair,
                "n_front": int((members.pair == pair).sum()),
                "n_pooled": int(((members.pair == pair) & members.pooled).sum()),
                "within_run": round(g[g.same_run].cb.mean(), 4),
                "between_run": round(g[~g.same_run].cb.mean(), 4),
                "pooled": round(g[g.both_pooled].cb.mean(), 4)
                if g.both_pooled.any()
                else None,
                "rho_dist": round(float(rho), 4),
                "p_dist": float(p),
            }
        )
        g = g.assign(bin=pd.cut(g.dist, BINS, right=False))
        for interval, h in g.groupby("bin", observed=True):
            dist_rows.append(
                {
                    "pair": pair,
                    "dist_lo": interval.left,
                    "dist_hi": interval.right,
                    "cb": round(h.cb.mean(), 4),
                    "n": len(h),
                }
            )

    pooled = members[members.pooled].copy()
    pooled["idx"] = pooled.groupby("pair").a.rank(method="first").astype(int) - 1
    idx = pooled.idx.to_dict()
    member_rows = [
        {
            "pair": r.pair,
            "idx": int(r.idx),
            "id": f"r{int(r.run)}.c{int(r.call)}",
            "name": r["name"],
            "run": int(r.run),
            "call": int(r.call),
            "a": round(r.a, 5),
            "b": round(r.b, 5),
        }
        for _, r in pooled.sort_values(["pair", "idx"]).iterrows()
    ]
    matrix_rows = []
    for _, r in sims[sims.both_pooled].iterrows():
        for x, y in ((r.i, r.j), (r.j, r.i)):
            matrix_rows.append(
                {"pair": r.pair, "i": idx[x], "j": idx[y], "cb": round(r.cb, 4)}
            )

    meta = [
        {
            "label": "code_similarity.py",
            "value": code_text,
            "type": "code",
            "lang": "python",
        },
        {"label": "Input", "value": "results/main/shard-*/run-*/log.jsonl"},
    ]
    for name, rows in [
        ("sim_members", member_rows),
        ("sim_matrix", matrix_rows),
        ("sim_summary", summary),
        ("sim_dist", dist_rows),
    ]:
        with open(args.out / f"{name}.json", "w") as fh:
            json.dump({"rows": rows, "meta": meta}, fh, separators=(",", ":"))
    pd.DataFrame(summary).to_csv(args.out / "code_similarity.csv", index=False)
    print(pd.DataFrame(summary).to_string(index=False))


if __name__ == "__main__":
    main()
