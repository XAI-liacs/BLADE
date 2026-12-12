"""Cheap ELA features of the BBOB functions of the MO study (pflacco).

"Cheap" means the feature sets that need no evaluations beyond the initial
sample: ``ela_meta``, ``ela_distr``, ``ela_level``, ``disp``, ``ic``, ``nbc``
and ``pca``. For every function of the study and every instance in 1-10 (the
training instances of the pairs) and 21-30 (function B of the two
same-function pairs), ``--samples`` Latin-hypercube samples of 50·D points in
[-5, 5]^D are drawn; objective values are min-max normalised per sample so
that the features do not depend on the scale of the function.

pflacco pins old numpy/scipy versions and does not install next to
iohblade, so this script runs in its own environment and imports only ioh::

    uv run --python 3.11 --no-project --with pflacco --with ioh --with joblib \\
        python papers/mo-algorithm-discovery/analysis/ela_features.py \\
        papers/mo-algorithm-discovery/results/ela

Writes ``ela_features.csv`` (one row per function, instance and sample).
"""

from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

FIDS = [3, 8, 10, 12, 15, 17, 21, 22]
INSTANCES = list(range(1, 11)) + list(range(21, 31))
DIM = 10


def features(fid: int, iid: int, sample: int) -> dict:
    import ioh
    from pflacco import classical_ela_features as ela
    from pflacco.sampling import create_initial_sample

    warnings.filterwarnings("ignore")
    problem = ioh.get_problem(fid, iid, DIM)
    X = create_initial_sample(
        DIM,
        sample_coefficient=50,
        lower_bound=-5,
        upper_bound=5,
        sample_type="lhs",
        seed=1000 * fid + 10 * iid + sample,
    )
    y = pd.Series(np.array([problem(x) for x in X.values]))
    y = (y - y.min()) / (y.max() - y.min())
    row = {"fid": fid, "iid": iid, "sample": sample}
    for calc in (
        ela.calculate_ela_meta,
        ela.calculate_ela_distribution,
        ela.calculate_ela_level,
        ela.calculate_dispersion,
        ela.calculate_information_content,
        ela.calculate_nbc,
        ela.calculate_pca,
    ):
        kwargs = {"seed": sample} if calc is ela.calculate_information_content else {}
        for k, v in calc(X, y, **kwargs).items():
            if not k.endswith(("costs_runtime", "costs_fun_evals")):
                row[k] = v
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--samples", type=int, default=5)
    parser.add_argument("--n-jobs", type=int, default=32)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    jobs = [(f, i, s) for f in FIDS for i in INSTANCES for s in range(args.samples)]
    rows = Parallel(n_jobs=args.n_jobs, verbose=2)(delayed(features)(*j) for j in jobs)
    df = pd.DataFrame(rows)
    df.to_csv(args.out / "ela_features.csv", index=False)
    print(df.shape)


if __name__ == "__main__":
    main()
