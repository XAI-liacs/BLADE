"""Re-evaluate each run's final best algorithm on held-out MA-BBOB instances
(20-119, 5-D) -- the winner's-curse check. Usage: heldout.py <out.csv> <tag>..."""
import json, os, sys, tempfile, multiprocessing as mp
from pathlib import Path
import numpy as np, pandas as pd

EXP = Path(os.environ["EXP5"])
sys.path.insert(0, str(EXP.parent)); sys.path.insert(0, str(EXP))
from common.problems import BudgetEnforcedMABBOB
from exp_config import LLAMEA_CAMPAIGNS
from iohblade.solution import Solution

def job(args):
    code, name, shared, key = args
    import signal
    signal.alarm(3600)
    p = BudgetEnforcedMABBOB(dims=[5], budget_factor=2000, training_instances=list(range(20, 120)),
                             test_instances=list(range(20, 120)), eval_timeout=3600, name="MA_BBOB_enforced")
    p.shared_namespace = shared
    s = Solution(code=code, name=name)
    try:
        # test=True crashes (temporary ioh Combine logger); the held-out
        # instances are passed as training instances instead (same score).
        p.evaluate(s, test=False)
        return key, float(s.fitness), ""
    except BaseException as e:
        return key, float("nan"), repr(e)[:200]

def tasks(tag):
    s = pd.read_csv(EXP / "results" / tag / "solutions.csv")
    s = s[s.idx < 200]
    shared = getattr(LLAMEA_CAMPAIGNS.get(tag), "extra_deps", False)
    out = []
    for (arm, seed), g in s.groupby(["arm", "seed"]):
        g = g[np.isfinite(g.aocc.astype(float))]
        if g.empty: continue
        b = g.loc[g.aocc.astype(float).idxmax()]
        logs = list((EXP / "data/raw" / tag).glob(f"shard-*/run-LLaMEA-{arm}-*-{seed}/log.jsonl"))
        assert len(logs) == 1, (tag, arm, seed, logs)
        rec = next(json.loads(l) for l in open(logs[0]) if json.loads(l)["id"] == b["id"])
        out.append((rec["code"], rec["name"], shared, (tag, arm, int(seed), float(b.aocc), int(b.idx))))
    return out

if __name__ == "__main__":
    out = Path(sys.argv[1])
    done = set()
    if out.exists():
        d = pd.read_csv(out); done = set(zip(d.tag, d.arm, d.seed))
    T = [t for tag in sys.argv[2:] for t in tasks(tag) if t[3][:3] not in done]
    print(len(T), "to evaluate", flush=True)
    with mp.get_context("spawn").Pool(int(os.environ.get("WORKERS", 48)), maxtasksperchild=1) as pool:
        for key, fit, err in pool.imap_unordered(job, T):
            tag, arm, seed, train, idx = key
            row = pd.DataFrame([dict(tag=tag, arm=arm, seed=seed, idx=idx, train=train, test=fit, err=err)])
            row.to_csv(out, mode="a", header=not out.exists(), index=False)
            print(tag, arm, seed, round(train, 3), round(fit, 3), err, flush=True)
