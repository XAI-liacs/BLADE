"""Step 8: do scores matter when they rank several parents?

Reads the children of ``07_prepare_multiparent.py`` (sampled and evaluated
by ``04_generate_counterfactuals.py --tag cf-multi``). Per child:

* ``sim_1`` ... ``sim_4``: ``difflib`` ratio to each parent, numbered by true
  rank (1 = truly best), as in Sec. 5;
* ``tilt`` = ``sim_1 - sim_4``: how much more the child follows the truly
  best parent than the truly worst. If the model follows the scores, the
  tilt falls when the labels are reversed (the truly worst then shows the
  best score);
* ``follows``: the rank of the most similar parent;
* ``failed``, ``score`` (AOCC of working children), ``beats_best`` (the child
  beats the best parent), ``identical`` (same response as ``true_ranked``
  under the same random numbers).

Effects of each variant against ``true_ranked``, paired by parent set and
replicate, with 95% bootstrap CIs over parent sets. Writes
``results/<tag>/multiparent_samples.csv``, ``multiparent_effects.csv`` and
``multiparent.md``.
"""

import argparse
import difflib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE.parent))

from common.paths import data_dir, results_dir
from exp_config import EXPERIMENT

REF = "true_ranked"
METRICS = [
    "tilt",
    "sim_1",
    "sim_4",
    "follows_best",
    "follows_worst",
    "failed",
    "score",
    "beats_best",
]


def ratio(a: str, b: str) -> float:
    return difflib.SequenceMatcher(None, a, b, autojunk=False).ratio()


def load(tag: str) -> pd.DataFrame:
    proc = data_dir(EXPERIMENT, "processed", tag)
    qs = {q["record_id"]: q for q in map(json.loads, open(proc / "cf_queries.jsonl"))}
    rows = []
    for path in sorted(data_dir(EXPERIMENT, "raw", tag).glob("shard-*.jsonl")):
        for line in open(path):
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r.get("infra"):
                continue
            q = qs[r["record_id"]]
            code = r.get("code") or ""
            sims = [ratio(p["code"], code) if code else np.nan for p in q["parents"]]
            fit = r.get("fitness")
            failed = bool(r.get("failed", True))
            row = {
                "set": r["record_id"],
                "variant": r["variant"],
                "k": r["k"],
                "response": r.get("response") or "",
                "failed": float(failed),
                "score": fit if (fit is not None and not failed) else np.nan,
                "beats_best": float(
                    fit is not None and not failed and fit > q["parents"][0]["fitness"]
                ),
            }
            for i, s in enumerate(sims):
                row[f"sim_{i + 1}"] = s
            if code:
                row["tilt"] = sims[0] - sims[3]
                f = int(np.argmax(sims)) + 1
                row["follows_best"], row["follows_worst"] = float(f == 1), float(f == 4)
            rows.append(row)
    df = pd.DataFrame(rows).drop_duplicates(["set", "variant", "k"], keep="last")
    ref = df[df.variant == REF].set_index(["set", "k"]).response
    df["identical"] = [
        float(r.response == ref.get((r.set, r.k), None)) for r in df.itertuples()
    ]
    return df.drop(columns="response")


def effects(df: pd.DataFrame, n_boot=4000, seed=0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for v in sorted(set(df.variant) - {REF}):
        for m in METRICS:
            w = df[df.variant.isin([v, REF])].pivot_table(
                index=["set", "k"], columns="variant", values=m
            )
            if v not in w or REF not in w:
                continue
            d = (w[v] - w[REF]).dropna()
            per_set = d.groupby(level="set").mean()
            if len(per_set) < 3:
                continue
            boot = rng.choice(per_set.values, (n_boot, len(per_set))).mean(1)
            rows.append(
                {
                    "variant": v,
                    "metric": m,
                    "n_pairs": len(d),
                    "n_sets": len(per_set),
                    "ref": w[REF].mean(),
                    "diff": per_set.mean(),
                    "lo95": np.quantile(boot, 0.025),
                    "hi95": np.quantile(boot, 0.975),
                }
            )
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tag", default="cf-multi")
    args = ap.parse_args()
    df = load(args.tag)
    out = results_dir(EXPERIMENT, args.tag)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "multiparent_samples.csv", index=False)
    e = effects(df)
    e.to_csv(out / "multiparent_effects.csv", index=False)
    means = df.groupby("variant")[METRICS + ["identical"]].mean()
    md = [
        "# Ranked multi-parent counterfactuals (review follow-up)",
        "",
        f"{df.set.nunique()} parent sets x {df.k.nunique()} replicates;"
        f" {len(df)} children. Variant means:",
        "",
        "```",
        means.round(3).to_string(),
        "```",
        "",
        f"Effects against `{REF}` (paired by set and replicate; CI over sets):",
        "",
        "```",
        e.round(4).to_string(index=False),
        "```",
    ]
    (out / "multiparent.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
