"""Step 7: ranked multi-parent counterfactuals (review follow-up).

Sec. 5 tests single-parent prompts: the reported score of the one parent
does not change the child. Scores could still matter when they rank
several parents, as in EoH, FunSearch or ReEvo. This step builds prompts in
LLaMEA's own format with four parents ("The selected solutions to update
are: # 1 ... # 4", each with description, code and feedback; the population
list holds the same four) and the instruction "Combine the strengths of the
selected solutions into a new algorithm that improves on them."

Parent sets: per run of the experiment 1 campaign ``--source-tag``, sets of
four working algorithms with distinct scores (range at least ``--min-range``,
neighbouring scores at least ``--min-gap`` apart). Variants:

* ``true_ranked``: listed by true score, best first, true scores;
* ``reversed_ranked``: scores reversed (the truly worst parent shows the
  best score) and listed by the shown score, as a ranked prompt would;
* ``reversed_labels``: listed by true score, best first, scores reversed
  (labels change, order does not);
* ``no_scores``: listed by true score, best first, no scores anywhere.

Writes ``data/processed/<tag>/cf_queries.jsonl`` in the format of step 3, so
``04_generate_counterfactuals.py --tag <tag>`` samples and evaluates the
children (common random numbers over variants), plus ``cf_meta.json`` and a
copy of the (unused) ``cf_steering.npz`` that step 4 expects.
"""

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE.parent))

from common.paths import data_dir
from common.runs import iter_run_dirs, load_run
from exp_config import EXPERIMENT, SOURCE_EXPERIMENT

INSTRUCTION = (
    "Combine the strengths of the selected solutions into a new algorithm "
    "that improves on them."
)
VARIANTS = ("true_ranked", "reversed_ranked", "reversed_labels", "no_scores")


def prompt_parts(record_prompt: str) -> tuple[str, str]:
    """Task header (before the population list) and output-format tail."""
    head = record_prompt.split("The current population of algorithms")[0]
    tail = record_prompt[record_prompt.index("Give an excellent and novel heuristic") :]
    return head, tail


def build(head, tail, parents, shown, order, scores=True) -> str:
    """Prompt with ``parents`` listed in ``order``, showing ``shown`` scores."""
    hdr = "(name, description, score)" if scores else "(name, description)"
    pop = "\n".join(
        f"{parents[i]['name']}: {parents[i]['description']}"
        + (f" (Score: {shown[i]})" if scores else "")
        for i in order
    )
    text = (
        f"{head}The current population of algorithms already evaluated {hdr} is:\n"
        f"{pop}\n\nThe selected solutions to update are:\n\n"
    )
    for k, i in enumerate(order):
        p = parents[i]
        text += f"# {k + 1}\n## Description:\n\t {p['description']}\n"
        text += f"## With Code\n```python\n{p['code']}\n```\n"
        if scores:
            text += (
                f"## Feedback:\n\t The algorithm {p['name']} scored "
                f"{shown[i]:.3f} on AOCC (higher is better, 1.0 is the best).\n"
            )
        text += "\n"
    return text + INSTRUCTION + "\n" + tail


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tag", default="cf-multi")
    ap.add_argument("--source-tag", default="main")
    ap.add_argument("--sets-per-run", type=int, default=3)
    ap.add_argument("--min-range", type=float, default=0.15)
    ap.add_argument("--min-gap", type=float, default=0.02)
    args = ap.parse_args()
    rng = np.random.default_rng(0)
    queries = []
    for run_dir in iter_run_dirs(data_dir(SOURCE_EXPERIMENT, "raw", args.source_tag)):
        solutions, records = load_run(run_dir)
        head, tail = prompt_parts(records[-1]["prompt"][-1]["content"])
        ok, names = [], set()
        for s in solutions.values():
            f = s.get("fitness")
            if (
                isinstance(f, (int, float))
                and np.isfinite(f)
                and not s.get("error")
                and s.get("code")
                and s["name"] not in names
            ):
                ok.append(s)
                names.add(s["name"])
        made, tries = 0, 0
        while made < args.sets_per_run and tries < 5000:
            tries += 1
            pick = [ok[i] for i in rng.choice(len(ok), 4, replace=False)]
            pick.sort(key=lambda s: -s["fitness"])  # true rank: best first
            f = np.array([s["fitness"] for s in pick])
            if f[0] - f[-1] < args.min_range or np.min(-np.diff(f)) < args.min_gap:
                continue
            if any(q["parent_names"] == [s["name"] for s in pick] for q in queries):
                continue
            parents = [
                {k: s[k] for k in ("name", "description", "code", "fitness")}
                for s in pick
            ]
            true = list(f)
            rev = true[::-1]  # parent i shows the score of parent 3 - i
            order_true = [0, 1, 2, 3]
            order_shown = [3, 2, 1, 0]  # by the reversed (shown) score
            variants = {
                "true_ranked": build(head, tail, parents, true, order_true),
                "reversed_ranked": build(head, tail, parents, rev, order_shown),
                "reversed_labels": build(head, tail, parents, rev, order_true),
                "no_scores": build(head, tail, parents, true, order_true, False),
            }
            queries.append(
                {
                    "record_id": f"multi-{run_dir.name[-24:]}-{made}",
                    "source_tag": args.source_tag,
                    "run": run_dir.name,
                    "stratum": "multi",
                    "operator": "combine",
                    "parents": parents,
                    "parent_names": [p["name"] for p in parents],
                    "variants": {k: {"text": v} for k, v in variants.items()},
                }
            )
            made += 1
    out = data_dir(EXPERIMENT, "processed", args.tag)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "cf_queries.jsonl", "w") as f:
        for q in queries:
            f.write(json.dumps(q) + "\n")
    (out / "cf_meta.json").write_text(
        json.dumps({"source_tag": args.source_tag, "model": "qwen3-8b"})
    )
    shutil.copy(data_dir(EXPERIMENT, "processed", "cf") / "cf_steering.npz", out)
    fit = np.array([[p["fitness"] for p in q["parents"]] for q in queries])
    print(
        f"{len(queries)} parent sets; true scores best {fit[:, 0].mean():.3f}, "
        f"worst {fit[:, 3].mean():.3f}; wrote {out}"
    )


if __name__ == "__main__":
    main()
