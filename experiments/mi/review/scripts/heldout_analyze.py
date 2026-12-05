import sys, numpy as np, pandas as pd
d = pd.read_csv(sys.argv[1]); d["test"] = d.test.fillna(0.0)  # crash on held-out instances = 0
order = ["llamea-ext200", "llamea-ext200-adaptive", "llamea-ext200-rest", "llamea-ext200-seeds", "llamea-anneal200", "llamea-randomdir200"]
rng = np.random.default_rng(0)
def paired(g, a, b="control"):
    x = g[g.arm == a].set_index("seed"); y = g[g.arm == b].set_index("seed")
    s = x.index.intersection(y.index)
    out = {}
    for m in ["train", "test"]:
        dd = (x.loc[s, m] - y.loc[s, m]).values
        bs = [rng.choice(dd, len(dd)).mean() for _ in range(10000)]
        out[m] = (dd.mean(), *np.percentile(bs, [2.5, 97.5]), int((dd > 0).sum()))
    return len(s), out
for name, g in [("confirm", d[d.tag.isin(["llamea-confirm", "llamea-combo", "llamea-fixed"])]),
                ("budget200", d[d.tag.isin(order)].assign(o=lambda x: x.tag.map(order.index)).sort_values("o").drop_duplicates(["arm", "seed"]))]:
    print(f"== {name}  (errors: {g.err.notna().sum() - (g.err.fillna('') == '').sum()})")
    print(g.groupby("arm")[["train", "test"]].mean().round(3).assign(gap=lambda x: (x.train - x.test).round(3), n=g.groupby("arm").size()).to_string())
    for a in sorted(g.arm.unique()):
        if a == "control": continue
        n, o = paired(g, a)
        print(f"{a:16s} n={n} train {o['train'][0]:+.3f} [{o['train'][1]:+.3f},{o['train'][2]:+.3f}]  test {o['test'][0]:+.3f} [{o['test'][1]:+.3f},{o['test'][2]:+.3f}] wins {o['test'][3]}")
    if name == "budget200":
        n, o = paired(g, "explore", "exploit"); print("explore-exploit test", [round(v, 3) for v in o["test"]])
    print("corr train/test", round(g[["train", "test"]].corr().iloc[0, 1], 3))
