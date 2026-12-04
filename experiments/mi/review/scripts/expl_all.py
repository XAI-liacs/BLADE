"""Measured exploration over all offspring (failures included), stage-1 pooled."""
import sys, numpy as np, pandas as pd
R = sys.argv[1]
s = pd.concat([pd.read_csv(f"{R}/{t}/solutions.csv") for t in ["llamea-stage1-seeds", "llamea-dial", "llamea-stage1"]])
s = s.drop_duplicates(["arm", "seed", "idx"])
s = s[s.idx < 100]
s["failed"] = s.failed.astype(bool)
w = s[~s.failed]
T = w[w.arm == "control"].b_exploration_pct.median()
s["hi"] = (~s.failed) & (s.b_exploration_pct > T)
s["e0"] = np.where(s.failed, 0.0, s.b_exploration_pct)
per = s.groupby(["arm", "seed"]).agg(expl_working=("b_exploration_pct", "mean"), expl_fail0=("e0", "mean"), share_hi=("hi", "mean"), fail=("failed", "mean")).reset_index()
rng = np.random.default_rng(0)
c = per[per.arm == "control"].set_index("seed")
rows = []
for a, g in per.groupby("arm"):
    g = g.set_index("seed")
    r = {"arm": a, "n": len(g)}
    for m in ["expl_working", "expl_fail0", "share_hi"]:
        r[m] = g[m].mean()
        if a != "control":
            d = (g[m] - c[m].reindex(g.index)).dropna().values
            bs = [rng.choice(d, len(d)).mean() for _ in range(10000)]
            r[m + "_d"] = d.mean(); r[m + "_lo"], r[m + "_hi"] = np.percentile(bs, [2.5, 97.5])
    rows.append(r)
out = pd.DataFrame(rows); print("threshold (control median, working):", round(T, 1))
pd.set_option("display.width", 250); print(out.round(3).to_string(index=False))
out.to_csv(sys.argv[2], index=False)
