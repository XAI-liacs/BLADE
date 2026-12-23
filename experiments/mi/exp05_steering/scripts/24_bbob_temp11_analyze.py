"""Tests of ``preregistration/PREREG_bbob_temp11.md``: temperature 1.1 on BBOB.

For f20, f2 and f9, ``temp11`` (``llamea-bbob-f*-temp11``, seeds 500-509) is
paired by seed with the six configurations of ``llamea-bbob-f*``.

* primary: best AOCC after 100 evaluations, ``temp11`` vs control, mean
  difference with a 95% bootstrap CI (10,000 resamples over seeds), seeds
  won, exact two-sided sign-flip test, Holm-corrected over the three
  functions; equivalence bound (largest |difference| inside the 90% CI);
* descriptive: the same statistics against the explore and adaptive dials
  and prompt explore (no correction), and per-configuration means of the
  failure rate, number of families, concept diversity and share of DE among
  the working algorithms.

Needs ``results/llamea-bbob-f*{,-temp11}/{runs,solutions}.csv`` from
``06_llamea_analyze.py``. Writes ``results/llamea-bbob-temp11/tests.csv``,
``arms.csv`` and ``summary.md``.
"""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RES = HERE.parent / "results"
_spec = importlib.util.spec_from_file_location(
    "review_stats", HERE / "16_review_stats.py"
)
rs = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rs)

FUNCS = ["f20", "f2", "f9"]
SEEDS = list(range(500, 510))
OTHERS = ["explore", "adaptive", "prompt_explore"]
ORDER = [
    "control",
    "explore",
    "exploit",
    "adaptive",
    "prompt_explore",
    "prompt_exploit",
    "temp11",
]


def load(f):
    tags = [f"llamea-bbob-{f}", f"llamea-bbob-{f}-temp11"]
    runs = pd.concat([pd.read_csv(RES / t / "runs.csv") for t in tags])
    sol = pd.concat([pd.read_csv(RES / t / "solutions.csv") for t in tags])
    t = runs[runs.arm == "temp11"]
    assert sorted(t.seed) == SEEDS and (t.n == 100).all(), t[["seed", "n"]]
    return runs, sol


def compare(w, a, b, f, rng):
    d = (w[a] - w[b]).dropna().to_numpy()
    lo95, hi95 = rs.boot_ci(d, 0.95, rng)
    lo90, hi90 = rs.boot_ci(d, 0.90, rng)
    return {
        "function": f,
        "a": a,
        "b": b,
        "n": len(d),
        "diff": d.mean(),
        "lo95": lo95,
        "hi95": hi95,
        "equiv_bound": max(abs(lo90), abs(hi90)),
        "wins": int((d > 0).sum()),
        "p": rs.sign_flip_p(d),
    }


def de_share(sol):
    w = sol[~sol.failed.astype(bool)].copy()
    w["concepts"] = w.concepts.fillna("")
    return w.groupby("arm").concepts.apply(
        lambda v: v.str.split("|").apply(lambda l: "differential_evolution" in l).mean()
    )


def main():
    # Same generator and order as the temp11 rows of 16_review_stats.py, so
    # the primary CIs match the multiple-comparisons table.
    rng = np.random.default_rng(1100)
    rng_d = np.random.default_rng(1101)
    tests, arms = [], []
    for f in FUNCS:
        runs, sol = load(f)
        w = runs.pivot_table(index="seed", columns="arm", values="best_aocc")
        tests.append(compare(w, "temp11", "control", f, rng) | {"role": "primary"})
        tests += [
            compare(w, "temp11", o, f, rng_d) | {"role": "descriptive"} for o in OTHERS
        ]
        m = runs.groupby("arm")[
            ["best_aocc", "failed", "n_families", "div_concepts", "exploration_pct"]
        ].mean()
        m["de_share"] = de_share(sol)
        arms.append(m.loc[[a for a in ORDER if a in m.index]].assign(function=f))
    t = pd.DataFrame(tests)
    t["p_holm"] = np.nan
    t.loc[t.role == "primary", "p_holm"] = rs.holm(t[t.role == "primary"].p.to_numpy())
    a = pd.concat(arms).reset_index()
    dest = RES / "llamea-bbob-temp11"
    dest.mkdir(exist_ok=True)
    t.to_csv(dest / "tests.csv", index=False)
    a.to_csv(dest / "arms.csv", index=False)
    lines = [
        "# Temperature 1.1 on BBOB (PREREG_bbob_temp11.md)",
        "",
        "Best AOCC @100, paired by seed (500-509); exact sign-flip test;"
        " 95% bootstrap CI; equiv_bound = largest |diff| inside the 90% CI.",
        "",
        "## Primary: temp11 vs control (Holm over the three functions)",
        "",
        "```",
        t[t.role == "primary"].drop(columns="role").round(4).to_string(index=False),
        "```",
        "",
        "## Descriptive: temp11 vs explore, adaptive, prompt explore",
        "",
        "```",
        t[t.role == "descriptive"]
        .drop(columns=["role", "p_holm"])
        .round(4)
        .to_string(index=False),
        "```",
        "",
        "## Per-configuration means (de_share: share of working algorithms" " with DE)",
        "",
        "```",
        a.round(3).to_string(index=False),
        "```",
        "",
    ]
    (dest / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    sys.exit(main())
