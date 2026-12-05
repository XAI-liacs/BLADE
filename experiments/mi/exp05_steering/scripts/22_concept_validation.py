"""Review follow-up: how well do the regex concept labels match a reader?

The algorithm families of Sec. 6 are sets of regex concept labels
(``exp03_concept_features/scripts/03_concept_labels.py``). This script
draws a sample of algorithms from the confirmation campaign
(``llamea-confirm``, balanced over its four configurations), asks an LLM
judge (Qwen3-14B, greedy, a different model from the generator) which of
the concepts each algorithm implements, and compares per concept: the
prevalence under both, Cohen's kappa, and the precision and recall of the
regex against the judge. It also counts, over all algorithms of the
campaign, how often simulated annealing is detected only through the
pattern ``\\btemp\\b`` (a common name for temporary variables).

``--stage judge`` (GPU) writes ``results/concept-validation/judge.csv``;
``--stage report`` writes ``agreement.csv`` and ``summary.md`` there.
"""

import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT.parent))  # experiments/mi
import importlib.util

spec = importlib.util.spec_from_file_location(
    "labels", ROOT.parent / "exp03_concept_features/scripts/03_concept_labels.py"
)
sys.path.insert(0, str(ROOT.parent / "exp03_concept_features"))
L = importlib.util.module_from_spec(spec)
spec.loader.exec_module(L)

TAG = "llamea-confirm"
OUT = ROOT / "results" / "concept-validation"
RUN_RE = re.compile(r"run-LLaMEA-(.+?)-Qwen-.*-(\d+)$")
DEFS = {
    "population": "keeps a population (or swarm) of several candidate solutions",
    "differential_evolution": "differential-evolution mutation (difference vectors, e.g. a + F*(b - c))",
    "crossover": "recombines two or more solutions (crossover / recombination)",
    "particle_swarm": "particle swarm optimisation (velocities, personal/global best)",
    "covariance": "adapts or uses a covariance matrix of the search distribution (e.g. CMA-ES)",
    "step_size_adaptation": "adapts a mutation step size from success (e.g. 1/5th rule, sigma updates)",
    "restart": "restarts the search (or part of it) when it stagnates",
    "simulated_annealing": "simulated annealing: a temperature that controls acceptance of worse solutions",
    "local_search": "a local search / local refinement step (hill climbing, Nelder-Mead, scipy minimize, ...)",
    "gradient": "uses (estimated) gradients",
    "levy_flight": "Levy-flight steps",
    "elitism": "elitism: explicitly keeps the best solution(s) across iterations",
    "archive": "an archive of past solutions",
    "opposition": "opposition-based learning (opposite points)",
    "surrogate": "a surrogate model (Gaussian process, RBF, ...)",
    "quasi_random_init": "quasi-random initialisation (Latin hypercube, Sobol, Halton)",
    "tournament_selection": "tournament selection",
    "adaptive_parameters": "self-adaptive control parameters (e.g. adaptive F/CR as in JADE/SHADE)",
}
assert set(DEFS) == set(L.CONCEPTS)
PROMPT = (
    "Read the following optimisation algorithm and decide, for each concept "
    "below, whether the code actually implements it (not merely mentions it "
    "in a name or comment). Answer with a JSON object mapping every concept "
    "name to 0 or 1, and nothing else.\n\nConcepts:\n{defs}\n\n"
    "```python\n{code}\n```"
)


def load_code() -> pd.DataFrame:
    rows = []
    for d in sorted((ROOT / "data/raw" / TAG).glob("shard-*/run-*")):
        arm, seed = RUN_RE.match(d.name).groups()
        for i, line in enumerate((d / "log.jsonl").read_text().splitlines()):
            x = json.loads(line)
            if x.get("code"):
                rows.append(
                    {"arm": arm, "seed": int(seed), "idx": i, "code": x["code"]}
                )
    return pd.DataFrame(rows)


def stage_judge(args):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    df = load_code()
    sample = df.groupby("arm", group_keys=False).sample(
        args.n // df.arm.nunique(), random_state=0
    )
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map=args.device
    )
    defs = "\n".join(f"- {k}: {v}" for k, v in DEFS.items())
    rows = []
    t0 = time.time()
    for k, (_, r) in enumerate(sample.iterrows()):
        msgs = [{"role": "user", "content": PROMPT.format(defs=defs, code=r.code)}]
        ids = tok.apply_chat_template(
            msgs,
            add_generation_prompt=True,
            return_tensors="pt",
            return_dict=True,
            enable_thinking=False,
        ).to(model.device)
        with torch.no_grad():
            out = model.generate(**ids, max_new_tokens=500, do_sample=False)
        text = tok.decode(out[0, ids["input_ids"].shape[1] :], skip_special_tokens=True)
        m = re.search(r"\{.*\}", text, re.S)
        try:
            j = json.loads(m.group(0)) if m else {}
        except json.JSONDecodeError:
            j = {}
        row = {"arm": r.arm, "seed": r.seed, "idx": r.idx, "parsed": bool(j)}
        row |= {f"judge_{c}": int(j[c]) if c in j else np.nan for c in DEFS}
        row |= {f"regex_{c}": v for c, v in L.labels(r.code).items()}
        rows.append(row)
        if (k + 1) % 20 == 0:
            print(f"{k + 1}/{len(sample)} ({time.time() - t0:.0f} s)", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT / "judge.csv", index=False)


def kappa(a, b):
    a, b = np.asarray(a, int), np.asarray(b, int)
    po = (a == b).mean()
    pe = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
    return (po - pe) / (1 - pe) if pe < 1 else np.nan


def stage_report(args):
    j = pd.read_csv(OUT / "judge.csv")
    j = j[j.parsed]
    rows = []
    for c in DEFS:
        s = j[[f"judge_{c}", f"regex_{c}"]].dropna()
        jj, rr = s.iloc[:, 0].astype(int), s.iloc[:, 1].astype(int)
        tp = int(((jj == 1) & (rr == 1)).sum())
        rows.append(
            {
                "concept": c,
                "n": len(s),
                "judge": jj.mean(),
                "regex": rr.mean(),
                "agreement": (jj == rr).mean(),
                "kappa": kappa(jj, rr),
                "precision": tp / rr.sum() if rr.sum() else np.nan,
                "recall": tp / jj.sum() if jj.sum() else np.nan,
            }
        )
    a = pd.DataFrame(rows)
    a.to_csv(OUT / "agreement.csv", index=False)
    # the `temp` pattern over the whole campaign
    df = load_code()
    text = df.code.map(L.strip_comments_and_strings)
    sa = text.str.contains(L.CONCEPTS["simulated_annealing"], regex=True)
    strong = text.str.contains(r"temperature|anneal|cooling", regex=True)
    only_temp = sa & ~strong
    # families with the judge's labels vs the regex labels, on the sample
    fam = {}
    for src in ("judge", "regex"):
        cols = [f"{src}_{c}" for c in DEFS]
        sets = j[cols].fillna(0).astype(int).astype(str).agg("".join, axis=1)
        fam[src] = j.assign(s=sets).groupby("arm").s.nunique()
    md = [
        "# Regex concept labels vs an LLM judge (review follow-up)",
        "",
        f"{len(j)} algorithms of `{TAG}` (balanced over configurations), judge"
        f" `{args.model}` (greedy).",
        "",
        "```",
        a.round(3).to_string(index=False),
        "```",
        "",
        f"Mean kappa {a.kappa.mean():.2f} (median {a.kappa.median():.2f});"
        f" overall label agreement {a.agreement.mean():.3f}.",
        "",
        f"Simulated annealing over all {len(df)} algorithms of the campaign:"
        f" regex {sa.mean():.3f}, of which only through `\\btemp\\b`"
        f" {only_temp.mean():.3f} ({only_temp.sum()} algorithms).",
        "",
        "Distinct concept sets per configuration in the sample (judge vs regex):",
        "",
        "```",
        pd.DataFrame(fam).to_string(),
        "```",
    ]
    (OUT / "summary.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--stage", choices=["judge", "report"], required=True)
    ap.add_argument("--model", default="Qwen/Qwen3-14B")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--n", type=int, default=240)
    args = ap.parse_args()
    stage_judge(args) if args.stage == "judge" else stage_report(args)


if __name__ == "__main__":
    main()
