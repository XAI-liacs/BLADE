"""Static-analysis baseline for crash prediction (review point 5)."""
import json, sys, ast, re
from collections import Counter
from pathlib import Path
import numpy as np, pandas as pd
from pyflakes.api import check
from pyflakes.reporter import Reporter
import pyflakes.messages as M
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import LeaveOneGroupOut

E = Path(sys.argv[1])  # exp01_probing
tag = sys.argv[2] if len(sys.argv) > 2 else "main"
proc = E / "data/processed" / tag
meta = pd.read_csv(proc / "meta.csv")
code = {json.loads(l)["record_id"]: json.loads(l)["code"] for l in open(proc / "code.jsonl")}
# errors per solution id
err = {}
for f in (E / "data/raw" / tag).glob("shard-*/run-*/log.jsonl"):
    for l in open(f):
        r = json.loads(l); err[r["id"]] = r.get("error") or ""
meta["error"] = meta.solution_id.map(err).fillna("")
meta["etype"] = meta.error.str.extract(r"(\w+Error|\w+Exception|timed out)")[0].fillna("")

class Collect:
    def __init__(s): s.msgs = []
    def flake(s, m): s.msgs.append(type(m).__name__)
    def unexpectedError(s, *a): s.msgs.append("Unexpected")
    def syntaxError(s, *a): s.msgs.append("SyntaxError")

KINDS = ["UndefinedName", "UndefinedLocal", "SyntaxError", "UnusedImport",
         "UnusedVariable", "ImportStarUsed", "RedefinedWhileUnused", "Other"]
def lint(src):
    rep = Collect()
    check(src or "", "x.py", reporter=rep) if src else rep.msgs.append("SyntaxError")
    c = Counter(m if m in KINDS else "Other" for m in rep.msgs)
    return [c[k] for k in KINDS]

X = np.array([lint(code.get(r, "")) for r in meta.record_id], float)
L = pd.DataFrame(X, columns=KINDS)
y = meta.child_failed.values.astype(int)
groups = meta.run.values
fatal = ((L.UndefinedName + L.UndefinedLocal + L.SyntaxError) > 0).astype(int)

oof = pd.read_csv(E / "results" / tag / "followup/oof_child_failed_gen_mean.csv").set_index("record_id").loc[meta.record_id]
assert (oof.child_failed.values == y).all()

def loro(F):
    p = np.zeros(len(y))
    for tr, te in LeaveOneGroupOut().split(F, y, groups):
        m = LogisticRegression(max_iter=2000, C=1.0).fit(F[tr], y[tr]); p[te] = m.decision_function(F[te])
    return p

Ll = np.log1p(X)
feats = {
  "lint (fatal flag)": fatal.values.astype(float),
  "lint (all counts)": loro(Ll),
  "M+T": oof["pred_M+T"].values,
  "M+T+lint": loro(np.c_[oof["pred_M+T"].values, Ll]),
  "P (probe)": oof["pred_P"].values,
  "M+T+P": oof["pred_M+T+P"].values,
  "M+T+lint+P": loro(np.c_[oof["pred_M+T"].values, Ll, oof["pred_P"].values]),
}
rng = np.random.default_rng(0)
runs = np.unique(groups); idx = {r: np.where(groups == r)[0] for r in runs}
def boot(a, b, n=2000):
    d = []
    for _ in range(n):
        ii = np.concatenate([idx[r] for r in rng.choice(runs, len(runs))])
        if y[ii].min() == y[ii].max(): continue
        d.append(roc_auc_score(y[ii], a[ii]) - roc_auc_score(y[ii], b[ii]))
    return np.percentile(d, [2.5, 97.5])
rows = [{"model": k, "auroc": roc_auc_score(y, v)} for k, v in feats.items()]
for a, b in [("M+T+lint+P", "M+T+lint"), ("P (probe)", "lint (all counts)"), ("M+T+lint", "M+T")]:
    lo, hi = boot(feats[a], feats[b])
    rows.append({"model": f"{a} - {b}", "auroc": roc_auc_score(y, feats[a]) - roc_auc_score(y, feats[b]), "lo": lo, "hi": hi})
res = pd.DataFrame(rows); print(res.round(3).to_string(index=False))
print("base rate", y.mean().round(3), "n", len(y))
print("\nfatal lint flag: precision", y[fatal == 1].mean().round(3), "recall", fatal[y == 1].mean().round(3), "flagged", fatal.mean().round(3))
nm = meta.etype == "NameError"
print("NameError crashes:", nm.sum(), "caught by UndefinedName:", (L.UndefinedName[nm] > 0).mean().round(3))
print("crash types:", Counter(meta.etype[y == 1]).most_common(8))
# Probe on NameError crashes vs lint-caught or not
p = oof["pred_P"].values
for lab, msk in [("NameError & lint-caught", nm & (L.UndefinedName > 0)), ("NameError & lint-missed", nm & (L.UndefinedName == 0))]:
    if msk.sum(): print(lab, msk.sum(), "probe AUROC vs working:", round(roc_auc_score(np.r_[np.ones(msk.sum()), np.zeros((y == 0).sum())], np.r_[p[msk], p[y == 0]]), 3))
# crashes not caught by lint
miss = (y == 1) & (fatal == 0)
print("crashes missed by lint", miss.sum(), "probe AUROC (missed crashes vs working):", round(roc_auc_score(np.r_[np.ones(miss.sum()), np.zeros((y == 0).sum())], np.r_[p[miss], p[y == 0]]), 3))
res.to_csv(Path(sys.argv[3]) / f"lint_{tag}.csv", index=False)
