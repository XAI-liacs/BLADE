"""Do Pareto-front shapes follow the ELA differences of the function pairs?

Usage::

    uv run python papers/mo-algorithm-discovery/analysis/ela_fronts.py \\
        <results folder> <ela_features.csv> <output folder>

**Problem difference.** From the cheap ELA features of ``ela_features.py``:
mean over samples per instance; features with a missing value or no
variance are dropped; every feature is z-scored over the instances of all
functions; then, while two retained features correlate with |Pearson r| >
``CORR_MAX``, the feature with the most such correlations is dropped. The
ELA distance of two objectives is the Euclidean distance of their mean
z-vectors (over the objective's instances), divided by the square root of
the number of features (the root-mean-square difference per feature, in
standard deviations). Per feature group the same distance on that group's
retained features is reported too.

**Front shape and algorithm behaviour** per pair, with each function's
AOCC divided by the best AOCC any method reached on it (as for the
normalised hypervolume of the dashboard):

* ``width``: distance between the two end points of a run's front (the best
  algorithm on A and the best on B), mean over runs; ``width_pooled`` the
  same for the front pooled over runs;
* ``conflict``: 1 - normalised hypervolume of a run's front, mean over runs
  (0: one algorithm is best on both functions);
* ``cb_ends``: CodeBLEU of the two end algorithms of a run's front (1 if
  they are the same code), mean over runs;
* ``rank_corr_rs`` / ``rank_corr_mo``: Spearman correlation of the scores
  on A and on B over all valid RandomSearch (an unselected sample of
  generated algorithms; run on 10 of the 15 pairs) and LLaMEA-MO
  candidates: do the same algorithms do well on both functions?

**Tests.** Spearman's rho between ELA distance and each measure over the 15
pairs, with an exact permutation (Mantel) test: the 8 function labels are
permuted (all 8! orders) and the ELA distance of every pair recomputed from
the permuted labels, which respects that the pairs share functions.

Writes (``{"rows", "meta"}`` JSON, this script's text in ``meta``):
``ela_pairs.json`` (one row per pair), ``ela_tests.json`` (one row per
measure and feature set), ``ela_dist.json`` (function x function ELA
distance; the diagonal is instances 1-10 vs 21-30), ``ela_profile.json``
(mean z-value per function and retained feature), and ``ela_fronts.csv``.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from code_similarity import _codebleu
from export_dashboard import pair_of, parse_run, so_runs
from fronts import hypervolume, load_run, pareto_mask
from scipy.stats import rankdata, spearmanr

from iohblade.benchmarks.BBOB.bbob_pair import BBOB_Pair

CORR_MAX = 0.9
GROUPS = ["ela_meta", "ela_distr", "ela_level", "disp", "ic", "nbc", "pca"]
MEASURES = ["width", "width_pooled", "conflict", "cb_ends", "rank_corr_rs"]
MEASURES += ["rank_corr_mo"]


# ---------------------------------------------------------------- ELA ---
def select_features(inst: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """z-scored, decorrelated features (rows: instances)."""
    X = inst.replace([np.inf, -np.inf], np.nan).dropna(axis=1)
    X = X.loc[:, X.std() > 1e-9]
    Z = (X - X.mean()) / X.std()
    keep = list(Z.columns)
    while True:
        C = Z[keep].corr().abs().to_numpy()
        np.fill_diagonal(C, 0)
        high = (C > CORR_MAX).sum(axis=0)
        if high.max() == 0:
            break
        keep.pop(int(high.argmax()))
    return Z[keep], keep


def ela_vectors(path: Path):
    raw = pd.read_csv(path)
    inst = raw.drop(columns="sample").groupby(["fid", "iid"]).mean()
    Z, keep = select_features(inst)
    Z = Z.reset_index()
    Z["set"] = np.where(Z.iid <= 10, "train", "test")
    vec = Z.drop(columns="iid").groupby(["fid", "set"]).mean()
    return vec, keep, len(inst.columns)


def distance(u: np.ndarray, v: np.ndarray) -> float:
    return float(np.sqrt(np.mean((u - v) ** 2)))


# ------------------------------------------------------- front shapes ---
def pair_measures(results: Path) -> tuple[pd.DataFrame, dict[str, float]]:
    runs = {}
    for log in sorted((results / "main").glob("shard-*/run-*/log.jsonl")):
        _, problem, k = parse_run(log.parent)
        df = load_run(log)
        df["code"] = [json.loads(line).get("code", "") for line in open(log)]
        df = df[df.obj_a.map(math.isfinite) & df.obj_b.map(math.isfinite)]
        runs[(pair_of(problem), k)] = df
    rs = {}
    for log in sorted((results / "baselines" / "rs").glob("run-*/log.jsonl")):
        _, problem, _ = parse_run(log.parent)
        df = load_run(log)
        df = df[df.obj_a.map(math.isfinite) & df.obj_b.map(math.isfinite)]
        rs.setdefault(pair_of(problem), []).append(df)

    # reference: best AOCC of any method per function (as the dashboard)
    best: dict[str, float] = {}

    def see(f, x):
        best[f] = max(best.get(f, 0.0), float(x))

    for (pair, _), df in runs.items():
        fa, fb = pair.split("/")
        see(fa, df.obj_a.max()), see(fb, df.obj_b.max())
    for pair, dfs in rs.items():
        fa, fb = pair.split("/")
        for df in dfs:
            see(fa, df.obj_a.max()), see(fb, df.obj_b.max())
    for problem, _, b, _ in so_runs(results / "baselines" / "so"):
        if problem.startswith("BBOB_SO_") and not math.isnan(b):
            see(problem.removeprefix("BBOB_SO_"), b)
    human = results / "human_baselines" / "aocc.csv"
    if human.exists():
        h = pd.read_csv(human)
        for pair in {p for p, _ in runs}:
            fa, fb = (int(f[1:]) for f in pair.split("/"))
            inst = BBOB_Pair(fid_a=fa, fid_b=fb, dims=[10])._objective_instances(False)
            for key, fid, iids in inst:
                s = h[(h.fid == fid) & h.iid.isin(iids)]
                for m in s.groupby(["algorithm", "rep"]).aocc.mean():
                    see(f"f{fid}", m)

    calc = _codebleu()
    per_run, pooled = [], {}
    for (pair, k), df in runs.items():
        fa, fb = pair.split("/")
        a, b = df.obj_a / best[fa], df.obj_b / best[fb]
        pts = list(zip(a, b))
        mask = np.array(pareto_mask(pts))
        front = df[mask].assign(a=a[mask], b=b[mask])
        ea, eb = front.loc[front.a.idxmax()], front.loc[front.b.idxmax()]
        if ea.code == eb.code:
            cb = 1.0
        else:
            cb = 0.5 * (
                calc([ea.code], [eb.code], "python")["codebleu"]
                + calc([eb.code], [ea.code], "python")["codebleu"]
            )
        per_run.append(
            {
                "pair": pair,
                "run": k,
                "width": math.hypot(ea.a - eb.a, ea.b - eb.b),
                "conflict": 1 - hypervolume(pts),
                "cb_ends": cb,
            }
        )
        pooled.setdefault(pair, []).extend(pts)
        pooled.setdefault(pair + "#mo", []).append(df.assign(a=a, b=b))

    rows = pd.DataFrame(per_run).groupby("pair")[["width", "conflict", "cb_ends"]]
    out = rows.mean()
    for pair in out.index:
        pts = np.array(pooled[pair])
        m = np.array(pareto_mask([tuple(p) for p in pts]))
        f = pts[m]
        ea, eb = f[f[:, 0].argmax()], f[f[:, 1].argmax()]
        out.loc[pair, "width_pooled"] = math.hypot(*(ea - eb))
        mo = pd.concat(pooled[pair + "#mo"])
        out.loc[pair, "rank_corr_mo"] = spearmanr(mo.a, mo.b)[0]
        if pair in rs:  # RandomSearch ran on 10 of the 15 pairs
            r = pd.concat(rs[pair])
            out.loc[pair, "rank_corr_rs"] = spearmanr(r.obj_a, r.obj_b)[0]
            out.loc[pair, "n_rs"] = len(r)
    return out.reset_index(), best


# ---------------------------------------------------------------- main ---
def pair_distance(vec, cols, pair: str) -> float:
    fa, fb = (int(f[1:]) for f in pair.split("/"))
    sb = "test" if fa == fb else "train"
    return distance(
        vec.loc[(fa, "train"), cols].to_numpy(), vec.loc[(fb, sb), cols].to_numpy()
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("ela", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    vec, keep, n_all = ela_vectors(args.ela)
    print(f"{len(keep)} of {n_all} features kept:", ", ".join(keep))
    sets = {"all": keep}
    for g in GROUPS:
        cols = [c for c in keep if c.startswith(g + ".")]
        if cols:
            sets[g] = cols

    pairs, best = pair_measures(args.results)
    for name, cols in sets.items():
        key = "ela" if name == "all" else f"ela_{name}"
        pairs[key] = [pair_distance(vec, cols, p) for p in pairs.pair]

    fids = sorted({int(f) for f in vec.index.get_level_values(0)})
    pos = {f: i for i, f in enumerate(fids)}
    ia = np.array([pos[int(p.split("/")[0][1:])] for p in pairs.pair])
    ib = np.array([pos[int(p.split("/")[1][1:])] for p in pairs.pair])
    perms = np.array(list(itertools.permutations(range(len(fids)))))
    tests = []
    for name, cols in sets.items():
        key = "ela" if name == "all" else f"ela_{name}"
        # D[i, j]: train(i) vs train(j); diagonal: train(i) vs test(i)
        D = np.array(
            [
                [
                    distance(
                        vec.loc[(fa, "train"), cols].to_numpy(),
                        vec.loc[(fb, "test" if fa == fb else "train"), cols].to_numpy(),
                    )
                    for fb in fids
                ]
                for fa in fids
            ]
        )
        for m in MEASURES:
            ok = pairs[m].notna().to_numpy()
            null_r = rankdata(D[perms[:, ia[ok]], perms[:, ib[ok]]], axis=1)
            null_r = (null_r - null_r.mean(1, keepdims=True)) / null_r.std(
                1, keepdims=True
            )
            r = rankdata(pairs[m][ok])
            r = (r - r.mean()) / r.std()
            null = null_r @ r / len(r)
            rho, p = spearmanr(pairs[key][ok], pairs[m][ok])
            tests.append(
                {
                    "features": name,
                    "n_features": len(cols),
                    "measure": m,
                    "n_pairs": int(ok.sum()),
                    "rho": round(float(rho), 4),
                    "p_spearman": float(p),
                    "p_perm": float(np.mean(np.abs(null) >= abs(rho) - 1e-9)),
                }
            )
    tests = pd.DataFrame(tests)
    print(pairs.round(3).to_string(index=False))
    print(tests.round(4).to_string(index=False))

    dist_rows = []
    for fa in fids:
        for fb in fids:
            sb = "test" if fa == fb else "train"
            d = distance(
                vec.loc[(fa, "train"), keep].to_numpy(),
                vec.loc[(fb, sb), keep].to_numpy(),
            )
            dist_rows.append({"fa": f"f{fa}", "fb": f"f{fb}", "d": round(d, 4)})
    profile = [
        {
            "fid": f"f{fid}",
            "feature": c,
            "z": round(float(vec.loc[(fid, "train"), c]), 3),
        }
        for fid in fids
        for c in keep
    ]
    pair_rows = pairs.round(4).to_dict("records")
    for r in pair_rows:
        for k, v in r.items():
            if isinstance(v, float) and math.isnan(v):
                r[k] = None
        r["n_rs"] = int(r["n_rs"]) if r["n_rs"] is not None else None

    meta = [
        {
            "label": "ela_fronts.py",
            "value": Path(__file__).read_text(),
            "type": "code",
            "lang": "python",
        },
        {
            "label": "ela_features.py",
            "value": (Path(__file__).parent / "ela_features.py").read_text(),
            "type": "code",
            "lang": "python",
        },
        {
            "label": "Input",
            "value": "results/main/shard-*, results/baselines/{rs,so}, "
            "results/human_baselines/aocc.csv, results/ela/ela_features.csv",
        },
        {"label": "Features kept", "value": ", ".join(keep)},
    ]
    for name, rows in [
        ("ela_pairs", pair_rows),
        ("ela_tests", tests.round(5).to_dict("records")),
        ("ela_dist", dist_rows),
        ("ela_profile", profile),
    ]:
        with open(args.out / f"{name}.json", "w") as fh:
            json.dump({"rows": rows, "meta": meta}, fh, separators=(",", ":"))
    pairs.round(4).to_csv(args.out / "ela_fronts.csv", index=False)
    tests.to_csv(args.out / "ela_tests.csv", index=False)


if __name__ == "__main__":
    main()
