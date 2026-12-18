"""Amendment 3 of ``preregistration/PREREG_bragg2.md``: Bragg with 50 seeds.

Pools ``llamea-bragg2`` (seeds 410-421) and ``llamea-bragg2-ext`` (seeds
422-459) for control, adaptive, explore and exploit (fixed025 has only the
12 seeds of stage B and is not tested here).

* tests: best AOCC after 100 evaluations, adaptive, explore and exploit
  each against control, two-sided paired t-tests over the 50 seeds,
  Holm-corrected over the three, with mean differences, 95% bootstrap CIs
  (10,000 resamples over seeds) and seeds won;
* equivalence: TOST against control with a margin of +-0.05 AOCC (two
  one-sided paired t-tests at 0.05; equivalent if both reject, i.e. the 90%
  t interval lies inside the margin);
* descriptive: the same per-arm means as stage B (failure rates, quarter-wave
  stack, area under the best-so-far curve), the area-under-curve
  comparisons, and the differences on the 12 stage-B seeds and the 38 new
  seeds separately.

Writes ``results/llamea-bragg2-pooled/pooled_per_run.csv``,
``pooled_tests.csv``, ``pooled_curves.csv`` and ``pooled.md``. Only run
it when all 152 runs of ``llamea-bragg2-ext`` have finished.
"""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
_spec = importlib.util.spec_from_file_location(
    "bragg2_analyze", HERE / "21_bragg2_analyze.py"
)
b2 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(b2)

TAGS = {
    "llamea-bragg2": list(range(410, 422)),
    "llamea-bragg2-ext": list(range(422, 460)),
}
ARMS = ["control", "adaptive", "explore", "exploit"]
MARGIN = 0.05
OUT = "llamea-bragg2-pooled"


def load() -> pd.DataFrame:
    parts = []
    for tag, seeds in TAGS.items():
        b2.TAG = tag
        s = b2.load()
        s = s[s.arm.isin(ARMS)]
        assert sorted(s.seed.unique()) == seeds, (tag, sorted(s.seed.unique()))
        parts.append(s.assign(campaign=tag))
    return pd.concat(parts, ignore_index=True)


def tost(w, a, b, metric, margin=MARGIN):
    d = (w[metric][a] - w[metric][b]).dropna()
    n, m, se = len(d), d.mean(), d.std(ddof=1) / np.sqrt(len(d))
    p_lo = stats.t.sf((m + margin) / se, n - 1)  # H0: diff <= -margin
    p_hi = stats.t.cdf((m - margin) / se, n - 1)  # H0: diff >= +margin
    q = stats.t.ppf(0.95, n - 1)
    return {
        "a": a,
        "b": b,
        "metric": metric,
        "n": n,
        "diff": m,
        "lo90": m - q * se,
        "hi90": m + q * se,
        "margin": margin,
        "p_tost": max(p_lo, p_hi),
        "equivalent": bool(max(p_lo, p_hi) < 0.05),
    }


def main():
    rng = np.random.default_rng(0)
    s = load()
    r = b2.per_run(s)
    assert (r.n == b2.BUDGET).all(), r[r.n != b2.BUDGET]
    assert len(r) == 50 * len(ARMS), len(r)
    r["campaign"] = np.where(r.seed < 422, "llamea-bragg2", "llamea-bragg2-ext")
    dest = ROOT / "results" / OUT
    dest.mkdir(parents=True, exist_ok=True)
    r.to_csv(dest / "pooled_per_run.csv", index=False)

    w = r.pivot_table(index="seed", columns="arm", values=["best", "auc"])
    tests = [
        b2.compare(w, a, "control", "best", rng) | {"role": "test"} for a in ARMS[1:]
    ]
    tests += [
        b2.compare(w, a, "control", "auc", rng) | {"role": "descriptive"}
        for a in ARMS[1:]
    ]
    for name, sub in (
        ("seeds 410-421", r.seed < 422),
        ("seeds 422-459", r.seed >= 422),
    ):
        ws = r[sub].pivot_table(index="seed", columns="arm", values=["best"])
        tests += [
            b2.compare(ws, a, "control", "best", rng) | {"role": f"split {name}"}
            for a in ARMS[1:]
        ]
    t = pd.DataFrame(tests)
    t["p_holm"] = np.nan
    t.loc[t.role == "test", "p_holm"] = b2.holm(t[t.role == "test"].p)
    t.to_csv(dest / "pooled_tests.csv", index=False)
    e = pd.DataFrame([tost(w, a, "control", "best") for a in ARMS[1:]])
    e.to_csv(dest / "pooled_tost.csv", index=False)

    cur = []
    for (arm, seed), g in s[s.idx < b2.BUDGET].groupby(["arm", "seed"]):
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
    cur.to_csv(dest / "pooled_curves.csv", index=False)

    cols = ["best", "auc", "fail_init", "fail_later", "stack"]
    means = r.groupby("arm")[cols].mean().loc[ARMS]
    split = lambda role: t[t.role == role].round(4).to_string(index=False)
    lines = [
        "# Bragg (problem bragg2), 50 seeds (amendment 3)",
        "",
        "200 runs (control, adaptive, explore, exploit x seeds 410-459) x 100"
        " algorithms; seeds 410-421 from llamea-bragg2, 422-459 from"
        " llamea-bragg2-ext.",
        "",
        "## Tests: best AOCC @100 vs control (two-sided paired t, Holm over three)",
        "",
        "```",
        split("test"),
        "```",
        "",
        f"## Equivalence: TOST vs control, margin +-{MARGIN} AOCC",
        "",
        "```",
        e.round(4).to_string(index=False),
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
        split("descriptive"),
        "```",
        "",
        "## Descriptive: best AOCC vs control, stage-B seeds and new seeds apart",
        "",
        "```",
        split("split seeds 410-421"),
        "",
        split("split seeds 422-459"),
        "```",
        "",
    ]
    (dest / "pooled.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    sys.exit(main())
