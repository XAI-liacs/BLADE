"""Stage B of ``preregistration/PREREG_bragg2.md`` (``llamea-bragg2``).

* tests: best AOCC after 100 evaluations, each configuration (adaptive,
  explore, exploit, fixed025) against control, two-sided paired t-tests
  over the 12 seeds (410-421), Holm-corrected over the four, with mean
  differences, 95% bootstrap CIs (10,000 resamples over seeds) and seeds
  won;
* descriptive: failure rates of the initial population and later, the
  share of runs that reach the quarter-wave stack (final regret of the
  run's best algorithm below 0.01), families written (from step 6,
  ``results/llamea-bragg2/runs.csv``, if present) and the area under the
  best-so-far curve.

Reads the raw logs (``data/raw/llamea-bragg2/shard-*/run-*``). Writes
``results/llamea-bragg2/bragg2_per_run.csv``, ``bragg2_tests.csv``,
``bragg2_curves.csv`` and ``bragg2.md``.
"""

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
TAG = "llamea-bragg2"
SEEDS = list(range(410, 422))
ARMS = ["control", "adaptive", "explore", "exploit", "fixed025"]
RUN_RE = re.compile(r"run-LLaMEA-(.+?)-Qwen-.*-(\d+)$")
BUDGET = 100
STACK = 0.01  # final regret below this: the quarter-wave stack


def _mean(fr) -> float:
    """Mean final regret over the evaluation runs (None: a run without one)."""
    if fr is None:
        return np.nan
    v = np.array([np.nan if x is None else x for x in np.atleast_1d(fr)], float)
    return float(np.nanmean(v)) if np.isfinite(v).any() else np.nan


def load() -> pd.DataFrame:
    rows = []
    for d in sorted((ROOT / "data/raw" / TAG).glob("shard-*/run-*")):
        arm, seed = RUN_RE.match(d.name).groups()
        for i, line in enumerate((d / "log.jsonl").read_text().splitlines()):
            x = json.loads(line)
            m = x.get("metadata") or {}
            try:
                f = float(x["fitness"])
            except (TypeError, ValueError):
                f = float("-inf")
            ok = np.isfinite(f) and not x.get("error")
            fr = m.get("final_regret")
            rows.append(
                {
                    "arm": arm,
                    "seed": int(seed),
                    "idx": i,
                    "init": m.get("operator") == "init",
                    "aocc": f if ok else np.nan,
                    "failed": not ok,
                    "final_regret": (_mean(fr) if ok else np.nan),
                }
            )
    return pd.DataFrame(rows)


def per_run(s: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (arm, seed), g in s.groupby(["arm", "seed"]):
        g = g.sort_values("idx")
        g = g[g.idx < BUDGET]
        a = g.aocc.fillna(g.aocc.min() if g.aocc.notna().any() else 0.0)
        best = g.loc[g.aocc.idxmax()] if g.aocc.notna().any() else None
        rows.append(
            {
                "arm": arm,
                "seed": seed,
                "n": len(g),
                "best": a.max(),
                "auc": a.cummax().mean(),
                "fail_init": g[g.init].failed.mean(),
                "fail_later": g[~g.init].failed.mean(),
                "n_init": int(g.init.sum()),
                "best_regret": best.final_regret if best is not None else np.nan,
                "min_regret": g.final_regret.min(),
            }
        )
    r = pd.DataFrame(rows)
    r["stack"] = r.min_regret < STACK
    return r


def compare(w, a, b, metric, rng, n_boot=10_000):
    d = (w[metric][a] - w[metric][b]).dropna()
    t, p = stats.ttest_1samp(d, 0.0)
    boot = rng.choice(d.values, (n_boot, len(d))).mean(1)
    return {
        "a": a,
        "b": b,
        "metric": metric,
        "n": len(d),
        "diff": d.mean(),
        "lo95": np.quantile(boot, 0.025),
        "hi95": np.quantile(boot, 0.975),
        "wins": int((d > 0).sum()),
        "t": t,
        "p": p,
    }


def holm(p):
    p = np.asarray(p, float)
    adj = np.empty_like(p)
    run = 0.0
    for k, i in enumerate(np.argsort(p)):
        run = max(run, (len(p) - k) * p[i])
        adj[i] = min(run, 1.0)
    return adj


def main():
    rng = np.random.default_rng(0)
    s = load()
    r = per_run(s)
    assert (r.n == BUDGET).all(), r[r.n != BUDGET]
    assert sorted(r.seed.unique()) == SEEDS and sorted(r.arm.unique()) == sorted(ARMS)
    fam = ROOT / "results" / TAG / "runs.csv"
    if fam.exists():
        f6 = pd.read_csv(fam)[["arm", "seed", "n_families"]]
        r = r.merge(f6, on=["arm", "seed"], how="left")
    dest = ROOT / "results" / TAG
    dest.mkdir(parents=True, exist_ok=True)
    r.to_csv(dest / "bragg2_per_run.csv", index=False)
    w = r.pivot_table(index="seed", columns="arm", values=["best", "auc"])
    tests = [compare(w, a, "control", "best", rng) | {"role": "test"} for a in ARMS[1:]]
    tests += [
        compare(w, a, "control", "auc", rng) | {"role": "descriptive"} for a in ARMS[1:]
    ]
    t = pd.DataFrame(tests)
    t["p_holm"] = np.nan
    t.loc[t.role == "test", "p_holm"] = holm(t[t.role == "test"].p)
    t.to_csv(dest / "bragg2_tests.csv", index=False)
    # best-so-far curves (failed = run's worst so far, as in the paper)
    cur = []
    for (arm, seed), g in s[s.idx < BUDGET].groupby(["arm", "seed"]):
        g = g.sort_values("idx")
        a = g.aocc.fillna(g.aocc.min() if g.aocc.notna().any() else 0.0)
        cur.append(
            pd.DataFrame(
                {
                    "arm": arm,
                    "seed": seed,
                    "evaluation": np.arange(1, len(g) + 1),
                    "best": a.cummax().values,
                }
            )
        )
    cur = pd.concat(cur).groupby(["arm", "evaluation"]).best.mean().reset_index()
    cur.to_csv(dest / "bragg2_curves.csv", index=False)
    cols = ["best", "auc", "fail_init", "fail_later", "stack"]
    if "n_families" in r:
        cols.append("n_families")
    means = r.groupby("arm")[cols].mean().loc[ARMS]
    lines = [
        "# Bragg (problem bragg2), stage B",
        "",
        "60 runs (5 configurations x seeds 410-421) x 100 algorithms.",
        "",
        "## Tests: best AOCC @100 vs control (two-sided paired t, Holm over four)",
        "",
        "```",
        t[t.role == "test"].round(4).to_string(index=False),
        "```",
        "",
        "## Arm means",
        "",
        "```",
        means.round(3).to_string(),
        "```",
        "",
        "## Descriptive: area under the best-so-far curve vs control",
        "",
        "```",
        t[t.role == "descriptive"].round(4).to_string(index=False),
        "```",
        "",
        f"Initial population size per run: {sorted(r.n_init.unique())}.",
        "",
    ]
    (dest / "bragg2.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    sys.exit(main())
