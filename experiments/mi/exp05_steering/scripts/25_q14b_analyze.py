"""Tests of ``preregistration/PREREG_q14b_loop.md``: the closed loop on Qwen3-14B.

Campaign ``llamea-q14b-mabbob200`` (seeds 600-623, budget 200, arms
control, exploit, fixed025).

* primary: best AOCC after 200 evaluations, paired by seed (n = 24),
  ``exploit`` vs control and ``fixed025`` vs control, two-sided paired
  t-tests, Holm-corrected over the two, with mean differences, 95%
  bootstrap CIs (10,000 resamples over seeds) and seeds won;
* descriptive: the same at 100 evaluations and on the area under the
  best-so-far curve; per-arm failure rate, number of families, concept
  diversity, exploration and DE share (from ``06_llamea_analyze.py``);
  the difference between the 14B and 8B paired differences (unpaired,
  bootstrap CI). 8B references: exploit vs control at 200 from
  ``results/budget200/per_run.csv`` (seeds 300-315) and fixed025 vs control
  from ``llamea-fixed`` with the control of ``llamea-confirm`` (seeds
  316-339).

Writes ``results/llamea-q14b-mabbob200/q14b_per_run.csv``,
``q14b_tests.csv`` and ``q14b.md``.
"""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RES = ROOT / "results"
spec = importlib.util.spec_from_file_location("confirm", HERE / "18_confirm_analyze.py")
C = importlib.util.module_from_spec(spec)
spec.loader.exec_module(C)

TAG = "llamea-q14b-mabbob200"
SEEDS = list(range(600, 624))
ARMS = ["control", "exploit", "fixed025"]
PRIMARY = [("exploit", "control"), ("fixed025", "control")]
DIVERSITY = ["failed", "n_families", "div_concepts", "exploration_pct"]


def load(tag: str) -> pd.DataFrame:
    C.TAG = tag
    return C.load()


def de_share(sol: pd.DataFrame) -> pd.Series:
    w = sol[~sol.failed.astype(bool)].copy()
    w["concepts"] = w.concepts.fillna("")
    w["de"] = w.concepts.str.split("|").apply(lambda l: "differential_evolution" in l)
    return w.groupby(["arm", "seed"]).de.mean().rename("de_share")


def diff_8b() -> dict[tuple[str, str], np.ndarray]:
    b = pd.read_csv(RES / "budget200/per_run.csv")
    b = b.pivot_table(index="seed", columns="arm", values="best200")
    f = pd.concat(
        [
            C.per_run(load("llamea-confirm")).query("arm == 'control'"),
            C.per_run(load("llamea-fixed")),
        ]
    ).pivot_table(index="seed", columns="arm", values="best200")
    return {
        ("exploit", "control"): (b.exploit - b.control).dropna().to_numpy(),
        ("fixed025", "control"): (f.fixed025 - f.control).dropna().to_numpy(),
    }


def main():
    rng = np.random.default_rng(1400)
    r = C.per_run(load(TAG))
    assert (r.n == 200).all() and len(r) == 72, r[r.n != 200]
    assert sorted(r.seed.unique()) == SEEDS and sorted(r.arm.unique()) == ARMS
    s6 = pd.read_csv(RES / TAG / "runs.csv")[["arm", "seed"] + DIVERSITY]
    sol = pd.read_csv(RES / TAG / "solutions.csv")
    r = r.merge(s6, on=["arm", "seed"]).merge(
        de_share(sol).reset_index(), on=["arm", "seed"]
    )
    dest = RES / TAG
    r.to_csv(dest / "q14b_per_run.csv", index=False)
    w = r.pivot_table(index="seed", columns="arm")

    prim = [
        C.compare(w, a, b, "best200", rng, "two-sided") | {"role": "primary"}
        for a, b in PRIMARY
    ]
    for x, ph in zip(prim, C.holm([x["p"] for x in prim])):
        x["p_holm"] = ph
    tests = list(prim)
    metrics = ["best100", "auc200", "auc100", "de_share"] + DIVERSITY
    for m in metrics:
        for a, b in PRIMARY + [("fixed025", "exploit")]:
            tests.append(
                C.compare(w, a, b, m, rng, "two-sided") | {"role": "descriptive"}
            )
    # 14B minus 8B effect (unpaired bootstrap)
    d8 = diff_8b()
    for a, b in PRIMARY:
        d14 = (w[("best200", a)] - w[("best200", b)]).to_numpy()
        x8 = d8[(a, b)]
        boots = [
            rng.choice(d14, len(d14)).mean() - rng.choice(x8, len(x8)).mean()
            for _ in range(10000)
        ]
        tw = stats.ttest_ind(d14, x8, equal_var=False)
        tests.append(
            {
                "a": a,
                "b": b,
                "metric": f"best200 14B-8B (8B: {x8.mean():+.3f}, n={len(x8)})",
                "n": len(d14),
                "diff": d14.mean() - x8.mean(),
                "lo95": np.quantile(boots, 0.025),
                "hi95": np.quantile(boots, 0.975),
                "t": tw.statistic,
                "p": tw.pvalue,
                "alternative": "two-sided",
                "role": "descriptive (14B vs 8B)",
            }
        )
    t = pd.DataFrame(tests)
    t.to_csv(dest / "q14b_tests.csv", index=False)

    cols = ["best100", "best200", "auc200", "de_share"] + DIVERSITY
    means = r.groupby("arm")[cols].mean().loc[ARMS]
    lines = []
    for x in prim:
        lines.append(
            f"* {x['a']} vs control: diff {x['diff']:+.3f}"
            f" [95% CI {x['lo95']:+.3f}, {x['hi95']:+.3f}], t = {x['t']:.2f},"
            f" p = {x['p']:.4f}, Holm p = {x['p_holm']:.4f},"
            f" wins {x['wins']}/{x['n']}."
        )
    md = [
        "# Closed loop on Qwen3-14B (PREREG_q14b_loop.md)",
        "",
        "72 runs (seeds 600-623 x control, exploit, fixed025) x 200 algorithms,"
        " MA-BBOB 5-D.",
        "",
        "## Primary: best AOCC @200, two-sided paired t, Holm over two",
        "",
        *lines,
        "",
        "## Arm means",
        "",
        "```",
        means.round(3).to_string(),
        "```",
        "",
        "## Descriptive comparisons",
        "",
        "```",
        t[t.role != "primary"].drop(columns=["p_holm"]).round(4).to_string(index=False),
        "```",
        "",
    ]
    (dest / "q14b.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    sys.exit(main())
