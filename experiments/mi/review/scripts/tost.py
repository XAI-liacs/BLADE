"""TOST equivalence bounds (90% bootstrap CI over runs) for the counterfactual effects."""
import sys, numpy as np, pandas as pd
from pathlib import Path
df = pd.read_csv(sys.argv[1]); out = Path(sys.argv[2])
M = ["failed", "score", "similarity"]
q = df.groupby(["stratum", "record_id", "run", "variant"])[M].mean().reset_index()
rows = []
for st, g in q.groupby("stratum"):
    full = g[g.variant == "full"].set_index("record_id")
    for v, gv in g.groupby("variant"):
        if v == "full": continue
        gv = gv.set_index("record_id")
        for m in M:
            d = (gv[m] - full[m].reindex(gv.index)).to_frame("diff"); d["run"] = gv["run"]; d = d.dropna()
            rng = np.random.default_rng(0); runs = d.run.unique()
            grp = {r: d.loc[d.run == r, "diff"].to_numpy() for r in runs}
            bs = [np.concatenate([grp[r] for r in rng.choice(runs, len(runs))]).mean() for _ in range(5000)]
            lo, hi = np.percentile(bs, [5, 95])
            rows.append(dict(stratum=st, variant=v, metric=m, n=len(d), effect=d["diff"].mean(), lo90=lo, hi90=hi, bound=max(abs(lo), abs(hi))))
r = pd.DataFrame(rows); r.to_csv(out, index=False)
print(r[r.stratum == "scored"].round(3).to_string(index=False))
