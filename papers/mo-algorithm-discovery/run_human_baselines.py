"""Human-designed reference algorithms of the MO algorithm-discovery study.

BIPOP-CMA-ES (modcma) and L-SHADE (modde, initial population 50 = 5·D
instead of the preset 18·D, see tune_lshade.py), evaluated exactly as the
generated algorithms: ``BBOB_Pair``'s training instances, 10-D, budget
2000·D, AOCC from the same logger, seeded per run. Each algorithm gets 5
repetitions (base seeds 0-4) on every (function, instance set) that the 15
pairs of the main experiment use.

The packages are not dependencies of iohblade; run with::

    uv run --with modcma --with modde python \
        papers/mo-algorithm-discovery/run_human_baselines.py --n-jobs 32

Writes ``results/human_baselines/aocc.csv`` (one row per algorithm,
function, instance set, repetition and instance).
"""

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from iohblade.benchmarks.BBOB.bbob_pair import BBOB_Pair, run_seed

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from run_main import PAIRS  # noqa: E402

DIM = 10
REPS = 5
# Initial L-SHADE population, chosen with tune_lshade.py (preset: 18·D).
LSHADE_LAMBDA0 = 50  # 5·D; tune_lshade.py, lshade_tuning*.csv


class BIPOPCMAES:
    """BIPOP-CMA-ES with active covariance update (modcma)."""

    seed = None

    def __init__(self, budget, dim):
        self.budget, self.dim = budget, dim

    def __call__(self, func):
        from modcma import c_maes

        lb, ub = np.asarray(func.bounds.lb), np.asarray(func.bounds.ub)
        rng = np.random.default_rng(self.seed)
        x0 = rng.uniform(lb, ub)
        c_maes.fmin(
            lambda x: func(np.asarray(x)),
            x0,
            0.2 * float(np.max(ub - lb)),
            self.budget,
            preset="bipop",
            active=True,
            bound_correction="SATURATE",
            lb=lb,
            ub=ub,
            seed=self.seed,
        )


class LSHADE:
    """L-SHADE (modde preset, linear population reduction).

    ``lambda0`` is the initial population size; ``None`` keeps the preset's
    18·D. ``tune_lshade.py`` chooses it for this budget.
    """

    seed = None
    lambda0 = LSHADE_LAMBDA0

    def __init__(self, budget, dim):
        self.budget, self.dim = budget, dim

    def __call__(self, func):
        import modde

        modde.fmin(
            lambda x: func(np.asarray(x)),
            self.budget,
            dim=self.dim,
            lb=np.asarray(func.bounds.lb),
            ub=np.asarray(func.bounds.ub),
            preset="L-SHADE",
            seed=self.seed,
            **({"lambda0": self.lambda0} if self.lambda0 else {}),
        )


ALGORITHMS = {"BIPOP-CMA-ES": BIPOPCMAES, "L-SHADE": LSHADE}


def run_one(alg_name, fid, iid, rep, **attrs):
    """AOCC of one run; ``attrs`` override class attributes (``lambda0``)."""
    seed = run_seed(rep, fid, iid, DIM)
    np.random.seed(seed)
    alg = type(alg_name, (ALGORITHMS[alg_name],), {"seed": seed, **attrs})
    problem = BBOB_Pair(
        fid_a=fid, fid_b=fid, objective="a", dims=[DIM], budget_factor=2000
    )
    aocc = float(problem._run_once(alg, fid, iid, DIM, {}))
    return {
        "algorithm": alg_name,
        "fid": fid,
        "iid": iid,
        "rep": rep,
        "aocc": aocc,
        **attrs,
    }


def tasks():
    seen = set()
    for fid_a, fid_b in PAIRS:
        problem = BBOB_Pair(fid_a=fid_a, fid_b=fid_b, dims=[DIM])
        for _, fid, iids in problem._objective_instances(False):
            for iid in iids:
                seen.add((fid, iid))
    return sorted(seen)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-jobs", type=int, default=16)
    parser.add_argument("--reps", type=int, default=REPS)
    parser.add_argument("--out", default=str(HERE / "results" / "human_baselines"))
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    jobs = [
        (alg, fid, iid, rep)
        for alg in ALGORITHMS
        for fid, iid in tasks()
        for rep in range(args.reps)
    ]
    print(f"{len(jobs)} runs")
    rows = Parallel(n_jobs=args.n_jobs, verbose=5)(delayed(run_one)(*j) for j in jobs)
    df = pd.DataFrame(rows)
    df.to_csv(out / "aocc.csv", index=False)
    print(df.groupby(["algorithm", "fid"]).aocc.mean().unstack(0).round(3))


if __name__ == "__main__":
    main()
