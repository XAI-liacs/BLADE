"""Pre-registered analysis of the fixed-strength control (``llamea-fixed``).

Implements ``preregistration/PREREG_fixed.md``:

* primary: ``adaptive`` vs ``fixed025`` on the best AOCC after 200
  evaluated algorithms, two-sided paired t-test over seeds 316-339,
  alpha 0.05, with the mean difference, the 95% bootstrap CI (10,000
  resamples over seeds) and the number of seeds won;
* secondary: ``fixed025`` > ``control``, one-sided paired t-test;
* descriptive: the same at 100 evaluations and on the area under the
  best-so-far curve, ``fixed025`` vs ``temp11`` and ``adaptive_prompt``,
  failure and timeout rates.

The other arms come from ``llamea-confirm`` (same seeds). Writes
``results/llamea-fixed/fixed_per_run.csv``, ``fixed_tests.csv`` and
``fixed.md``.
"""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
spec = importlib.util.spec_from_file_location("confirm", HERE / "18_confirm_analyze.py")
C = importlib.util.module_from_spec(spec)
spec.loader.exec_module(C)

TAG = "llamea-fixed"
FIXED = "fixed025"
DESCRIPTIVE = [
    ("adaptive", FIXED),
    (FIXED, "control"),
    (FIXED, "temp11"),
    (FIXED, "adaptive_prompt"),
]


def load(tag: str) -> pd.DataFrame:
    C.TAG = tag
    return C.load()


def timeouts(tag: str) -> pd.DataFrame:
    rows = []
    for d in sorted((ROOT / "data/raw" / tag).glob("shard-*/run-*")):
        arm, seed = C.RUN_RE.match(d.name).groups()
        n = t = 0
        for line in (d / "log.jsonl").read_text().splitlines():
            n += 1
            t += "timed out" in (json.loads(line).get("error") or "")
        rows.append({"arm": arm, "seed": int(seed), "timeout_rate": t / n})
    return pd.DataFrame(rows)


def main():
    rng = np.random.default_rng(0)
    r = pd.concat([C.per_run(load("llamea-confirm")), C.per_run(load(TAG))])
    to = pd.concat([timeouts("llamea-confirm"), timeouts(TAG)])
    r = r.merge(to, on=["arm", "seed"])
    arms = C.ARMS + [FIXED]
    assert (r.n == 200).all() and len(r) == 120, r[r.n != 200]
    assert sorted(r.seed.unique()) == C.SEEDS
    assert sorted(r.arm.unique()) == sorted(arms)
    dest = ROOT / "results" / TAG
    dest.mkdir(parents=True, exist_ok=True)
    r[r.arm == FIXED].to_csv(dest / "fixed_per_run.csv", index=False)
    w = r.pivot_table(index="seed", columns="arm")
    tests = [
        C.compare(w, "adaptive", FIXED, "best200", rng, "two-sided")
        | {"role": "primary"},
        C.compare(w, FIXED, "control", "best200", rng, "greater")
        | {"role": "secondary"},
    ]
    for metric in ("best200", "best100", "auc200", "auc100"):
        for a, b in DESCRIPTIVE:
            if metric == "best200" and (a, b) in [
                ("adaptive", FIXED),
                (FIXED, "control"),
            ]:
                continue
            tests.append(
                C.compare(w, a, b, metric, rng, "two-sided") | {"role": "descriptive"}
            )
    t = pd.DataFrame(tests)
    t.to_csv(dest / "fixed_tests.csv", index=False)
    cols = ["best100", "best200", "auc200", "failure_rate", "timeout_rate"]
    means = r.groupby("arm")[cols + ["mean_dose"]].mean().loc[arms]
    p, s = t.iloc[0], t.iloc[1]
    md = [
        "# Fixed +0.25 after an unsteered start (pre-registered)",
        "",
        "24 runs (seeds 316-339) x 200 algorithms, paired with the four arms"
        " of `llamea-confirm`.",
        "",
        f"**Primary (H3, adaptive vs {FIXED}, best AOCC @200, two-sided paired t):"
        f" {'REJECTED' if p.p < 0.05 else 'NOT REJECTED'}.** diff {p['diff']:+.3f}"
        f" [95% CI {p.lo95:+.3f}, {p.hi95:+.3f}], t = {p.t:.2f}, p = {p.p:.4f},"
        f" adaptive wins {p.wins}/{p.n} seeds.",
        "",
        f"**Secondary ({FIXED} > control, one-sided):"
        f" {'SUPPORTED' if s.p < 0.05 else 'NOT SUPPORTED'}.** diff {s['diff']:+.3f}"
        f" [{s.lo95:+.3f}, {s.hi95:+.3f}], t = {s.t:.2f}, p = {s.p:.4f},"
        f" wins {s.wins}/{s.n}.",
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
        t[t.role == "descriptive"].round(4).to_string(index=False),
        "```",
        "",
    ]
    (dest / "fixed.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    sys.exit(main())
