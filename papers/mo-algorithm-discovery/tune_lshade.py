"""Choose L-SHADE's initial population size for the MO study's budget.

The modde preset starts with 18·D = 180 individuals, which spends much of
the 2000·D budget before the population has converged; AOCC rewards early
progress. This script runs L-SHADE with several initial population sizes on
every function of the study (the first ``--instances`` training instances
of each, ``--reps`` repetitions) with seeds disjoint from the reported runs
(repetitions 100 and up), and ranks the sizes by mean AOCC normalised per
function (AOCC / best mean AOCC of any size on that function), so that no
function dominates the choice.

    uv run --with modde python papers/mo-algorithm-discovery/tune_lshade.py

Writes ``results/human_baselines/lshade_tuning.csv``. The choice was made in
two steps: a coarse grid (the default ``SIZES``, 2 repetitions), then::

    uv run --with modde python papers/mo-algorithm-discovery/tune_lshade.py \
        --sizes 30 40 50 60 75 --reps 4 --out lshade_tuning_fine.csv
"""

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse
from pathlib import Path

import pandas as pd
from joblib import Parallel, delayed
from run_human_baselines import HERE, run_one, tasks

SIZES = [5, 8, 10, 15, 20, 30, 50, 100, 180]
TUNING_REP0 = 100


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-jobs", type=int, default=32)
    parser.add_argument("--reps", type=int, default=2)
    parser.add_argument("--instances", type=int, default=3)
    parser.add_argument("--sizes", type=int, nargs="+", default=SIZES)
    parser.add_argument("--out", default="lshade_tuning.csv")
    args = parser.parse_args()
    out = HERE / "results" / "human_baselines"
    out.mkdir(parents=True, exist_ok=True)

    by_fid: dict[int, list[int]] = {}
    for fid, iid in tasks():
        by_fid.setdefault(fid, []).append(iid)
    cases = [(f, i) for f, iids in by_fid.items() for i in iids[: args.instances]]
    jobs = [
        (fid, iid, TUNING_REP0 + r, size)
        for size in args.sizes
        for fid, iid in cases
        for r in range(args.reps)
    ]
    print(f"{len(jobs)} runs")
    rows = Parallel(n_jobs=args.n_jobs, verbose=5)(
        delayed(run_one)("L-SHADE", f, i, r, lambda0=s) for f, i, r, s in jobs
    )
    df = pd.DataFrame(rows)
    df.to_csv(out / args.out, index=False)
    table = df.groupby(["lambda0", "fid"]).aocc.mean().unstack("fid")
    norm = table / table.max()
    table["mean_norm"] = norm.mean(axis=1)
    print(table.round(3).sort_values("mean_norm", ascending=False).to_string())


if __name__ == "__main__":
    main()
