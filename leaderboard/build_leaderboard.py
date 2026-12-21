"""Compute the BLADE leaderboard metrics and render the leaderboard page.

Reads one or more BLADE experiment folders (``progress.json`` plus the
per-run ``log.jsonl`` and ``conversationlog.jsonl``) and the fixed anchors in
``anchors.yml``, and writes:

* ``leaderboard_data.json``: everything the page shows,
* ``metrics.csv``: one row per (LLM, method, problem) with all metrics,
* ``leaderboard.html``: the page (``template.html`` with the data inlined).

Usage::

    python build_leaderboard.py RESULTS_DIR [RESULTS_DIR ...] [-o OUT_DIR]
        [--exclude-method NAME ...] [--rename OLD=NEW ...]

A later RESULTS_DIR replaces the runs of an earlier one for the same method
and problem (e.g. a rerun after a fix). ``--exclude-method`` leaves a
method out of the page (its runs stay in the results): ``NAME`` is a method
name (all LLMs) or ``"LLM | method"`` (that LLM only). ``--rename`` shows
a method under another name (applied after the exclusions).

Every view is computed per LLM (methods ranked against the other methods
with the same LLM) and for all LLMs together (every LLM-method pair ranked
against all others). LLM descriptions come from ``llms.json``.

Definitions (also stated on the page):

* Normalized score: ``s = (f - lower) / (upper - lower)`` with the anchors
  of ``anchors.yml``, clipped below at 0; 0 = the prompt's example, 1 = the
  best known value.
* Best-so-far curve: per run, the best normalized score after each
  evaluation; failed evaluations never improve it, it is 0 before the first
  valid one, and a run that stopped early keeps its last value up to the
  budget.
* AUC@B: the mean of the best-so-far curve over evaluations 1..B (the area
  under the curve divided by B), so it lies in [0, 1] (above 1 only past
  the best known value).
* Best score@B: the best raw score within the first B evaluations.
* 95% CI per problem: Student t over the seeds. Aggregated views: a
  stratified bootstrap (seeds resampled within each problem).
* Rank: per problem, methods ranked by mean AUC@200 (1 = best, ties
  averaged), within one LLM or over all LLMs; Friedman test and Nemenyi
  critical difference over problems.
"""

import argparse
import ast
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import yaml
from scipy import stats

HERE = Path(__file__).resolve().parent
BUDGETS = (100, 200)
MAX_BUDGET = 200
N_BOOT = 2000


def nemenyi_q05(k: int) -> float:
    """Studentized range q_{0.05, k} / sqrt(2) for the Nemenyi test (Demsar
    2006): 2.343 for k = 3, 3.031 for k = 8."""
    return float(stats.studentized_range.ppf(0.95, k, 1e9) / math.sqrt(2))


def _float(value) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def _parents(value) -> list[str]:
    if isinstance(value, list):
        return [str(v) for v in value]
    if not value:
        return []
    try:
        parsed = ast.literal_eval(str(value))
    except (ValueError, SyntaxError):
        return []
    return [str(v) for v in parsed] if isinstance(parsed, (list, tuple)) else []


def normalize(f: float, anchor: dict) -> float:
    """Normalized score of raw score ``f`` (nan if ``f`` is not valid)."""
    if not math.isfinite(f):
        return float("nan")
    s = (f - anchor["lower"]) / (anchor["upper"] - anchor["lower"])
    return max(s, 0.0)


def better(a: float, b: float, minimise: bool) -> bool:
    return a < b if minimise else a > b


def t_ci(values) -> tuple[float, float, int]:
    """Mean and 95% t half-width of the finite values."""
    v = np.asarray([x for x in values if x is not None and math.isfinite(x)])
    if len(v) == 0:
        return float("nan"), float("nan"), 0
    if len(v) == 1:
        return float(v[0]), float("nan"), 1
    half = stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / math.sqrt(len(v))
    return float(v.mean()), float(half), len(v)


def load_run(folder: Path, anchor: dict) -> dict:
    """Per-run curve, scores, tokens, validity and best solution."""
    minimise = anchor["minimise"]
    records = [json.loads(l) for l in open(folder / "log.jsonl") if l.strip()]
    curve = np.zeros(MAX_BUDGET)
    best_raw = [float("nan")] * (MAX_BUDGET + 1)  # best_raw[k]: first k evals
    best_norm = 0.0
    raw_best = float("nan")
    best_idx = None
    valid = 0
    for k, rec in enumerate(records[:MAX_BUDGET]):
        f = _float(rec.get("fitness"))
        if math.isfinite(f):
            valid += 1
            best_norm = max(best_norm, normalize(f, anchor))
            if not math.isfinite(raw_best) or better(f, raw_best, minimise):
                raw_best, best_idx = f, k
        curve[k] = best_norm
        best_raw[k + 1] = raw_best
    n = min(len(records), MAX_BUDGET)
    if n < MAX_BUDGET:  # stopped early: carry the last value forward
        curve[n:] = best_norm
        for k in range(n + 1, MAX_BUDGET + 1):
            best_raw[k] = raw_best

    tokens_in = tokens_out = calls = 0
    conv = folder / "conversationlog.jsonl"
    if conv.exists():
        for line in open(conv):
            if not line.strip():
                continue
            msg = json.loads(line)
            if msg.get("role") == "client":
                tokens_in += int(msg.get("tokens") or 0)
                calls += 1
            else:
                tokens_out += int(msg.get("tokens") or 0)

    chain = []
    best = None
    if best_idx is not None:
        by_id = {rec.get("id"): (i, rec) for i, rec in enumerate(records)}
        i, rec = best_idx, records[best_idx]
        seen = set()
        while rec is not None and rec.get("id") not in seen:
            seen.add(rec.get("id"))
            chain.append(
                {
                    "eval": i + 1,
                    "fitness": _float(rec.get("fitness")),
                    "operator": str(rec.get("operator") or ""),
                    "name": str(rec.get("name") or ""),
                }
            )
            parents = [p for p in _parents(rec.get("parent_ids")) if p in by_id]
            i, rec = by_id[parents[0]] if parents else (None, None)
        best = records[best_idx]

    return {
        "curve": curve,
        "best_raw": {b: best_raw[b] for b in BUDGETS},
        "norm_final": {b: float(curve[b - 1]) for b in BUDGETS},
        "auc": {b: float(curve[:b].mean()) for b in BUDGETS},
        "evaluations": len(records),
        "valid_rate": valid / max(1, min(len(records), MAX_BUDGET)),
        "tokens_in": tokens_in,
        "tokens_out": tokens_out,
        "llm_calls": calls,
        "raw_best": raw_best,
        "best": best,
        "best_eval": None if best_idx is None else best_idx + 1,
        "chain": chain,
    }


def rank_rows(means: dict[str, float]) -> dict[str, float]:
    """Ranks (1 = highest mean), ties averaged."""
    names = list(means)
    vals = np.array([means[n] for n in names])
    ranks = stats.rankdata(-vals, method="average")
    return dict(zip(names, map(float, ranks)))


def aggregate(scope_problems, per_cell, runs_by_cell, methods):
    """Aggregated metrics of each method over ``scope_problems``."""
    # A fresh generator per view and scope: adding an LLM or a method never
    # changes the confidence intervals of the others.
    rng = np.random.default_rng(0)
    out = {}
    if not scope_problems:
        return out
    for m in methods:
        cells = [(m, p) for p in scope_problems if (m, p) in runs_by_cell]
        if len(cells) < len(scope_problems):
            continue
        res = {}
        for key in ("auc", "norm_final"):
            for b in BUDGETS:
                per_problem = [
                    np.array([r[key][b] for r in runs_by_cell[c]]) for c in cells
                ]
                point = float(np.mean([v.mean() for v in per_problem]))
                boot = np.empty(N_BOOT)
                for i in range(N_BOOT):
                    boot[i] = np.mean(
                        [v[rng.integers(0, len(v), len(v))].mean() for v in per_problem]
                    )
                lo, hi = np.percentile(boot, [2.5, 97.5])
                res[f"{key}{b}"] = {"mean": point, "lo": float(lo), "hi": float(hi)}
        runs = [r for c in cells for r in runs_by_cell[c]]
        res["valid_rate"] = float(np.mean([r["valid_rate"] for r in runs]))
        res["tokens_in"] = float(np.mean([r["tokens_in"] for r in runs]))
        res["tokens_out"] = float(np.mean([r["tokens_out"] for r in runs]))
        mtok = (res["tokens_in"] + res["tokens_out"]) / 1e6
        res["auc200_per_mtok"] = res["auc200"]["mean"] / mtok if mtok else None
        res["failed_runs"] = int(sum(r["failed"] for r in runs))
        res["runs"] = len(runs)
        out[m] = res

    # Ranks per problem on mean AUC@200, then averaged.
    ranks = defaultdict(list)
    matrix = []
    for p in scope_problems:
        means = {m: per_cell[(m, p)]["auc200"]["mean"] for m in out}
        r = rank_rows(means)
        for m in out:
            ranks[m].append(r[m])
        matrix.append([means[m] for m in out])
    for m in out:
        out[m]["avg_rank"] = float(np.mean(ranks[m]))
    k, n = len(out), len(scope_problems)
    friedman = None
    if k >= 3 and n >= 2:
        stat, pval = stats.friedmanchisquare(*np.array(matrix).T)
        cd = nemenyi_q05(k) * math.sqrt(k * (k + 1) / (6 * n))
        friedman = {"chi2": float(stat), "p": float(pval), "cd": cd, "k": k, "n": n}
    return {"methods": out, "friedman": friedman}


def compare_llms(llms, scopes, per_cell, methods, llm_of) -> list[dict]:
    """Each LLM after the first against the first, per method and scope.

    Paired over the problems of the scope: mean AUC@200 of each LLM, the
    mean difference (other - first), on how many problems the other LLM is
    better, and the Wilcoxon signed-rank p-value of the differences.
    """
    out = []
    ref = llms[0] if llms else None
    for other in llms[1:]:
        names = {m.split(" | ", 1)[1] for m in methods if llm_of[m] == ref}
        names &= {m.split(" | ", 1)[1] for m in methods if llm_of[m] == other}
        for scope, ps in scopes.items():
            for name in sorted(names):
                a_key, b_key = f"{ref} | {name}", f"{other} | {name}"
                pairs = [
                    (
                        per_cell[(a_key, p)]["auc200"]["mean"],
                        per_cell[(b_key, p)]["auc200"]["mean"],
                    )
                    for p in ps
                    if (a_key, p) in per_cell and (b_key, p) in per_cell
                ]
                if not pairs or len(pairs) < len(ps):
                    continue
                a, b = np.array(pairs).T
                d = b - a
                pval = (
                    float(stats.wilcoxon(b, a).pvalue)
                    if len(d) >= 5 and np.any(d != 0)
                    else None
                )
                out.append(
                    {
                        "ref": ref,
                        "other": other,
                        "method": name,
                        "scope": scope,
                        "ref_auc200": float(a.mean()),
                        "other_auc200": float(b.mean()),
                        "delta": float(d.mean()),
                        "other_better": int((d > 0).sum()),
                        "problems": len(d),
                        "wilcoxon_p": pval,
                    }
                )
    return out


def clean(obj):
    """Round floats and turn non-finite values into None for JSON."""
    if isinstance(obj, float):
        return round(obj, 6) if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {str(k): clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean(v) for v in obj]
    if isinstance(obj, np.generic):
        return clean(obj.item())
    return obj


def build(
    results_dirs: list[Path],
    out_dir: Path,
    exclude: tuple[str, ...] = (),
    rename: dict[str, str] | None = None,
) -> dict:
    rename = rename or {}
    anchors = yaml.safe_load(open(HERE / "anchors.yml"))
    problems_cfg = anchors["problems"]

    def excluded(meta) -> bool:
        key = f'{meta["llm_name"]} | {meta["method_name"]}'
        return meta["method_name"] in exclude or key in exclude

    runs_by_cell = defaultdict(list)  # (llm|method, problem) -> runs
    llm_of = {}
    experiments = []
    replaced = {}  # cell -> folder whose runs replaced an earlier folder's
    for rdir in results_dirs:
        progress = json.load(open(rdir / "progress.json"))
        experiments.append(
            {
                "folder": rdir.name,
                "start": progress.get("start_time"),
                "runs": sum(not excluded(r) for r in progress["runs"]),
                "problems": sorted({r["problem_name"] for r in progress["runs"]}),
            }
        )
        seen_here = set()
        for meta in progress["runs"]:
            if excluded(meta):
                continue
            pname = meta["problem_name"]
            if pname not in problems_cfg:
                raise KeyError(f"No anchors for problem {pname!r}")
            anchor = problems_cfg[pname]
            run = load_run(rdir / meta["log_dir"], anchor)
            run.update(
                seed=meta["seed"],
                failed=bool(meta.get("error")),
                error=meta.get("error"),
                log_dir=meta["log_dir"],
            )
            method = rename.get(meta["method_name"], meta["method_name"])
            key = f'{meta["llm_name"]} | {method}'
            llm_of[key] = meta["llm_name"]
            cell_key = (key, pname)
            if cell_key not in seen_here:
                # A later results folder replaces the runs of an earlier one
                # for the same method and problem (e.g. a rerun after an
                # evaluator fix).
                seen_here.add(cell_key)
                if runs_by_cell.get(cell_key):
                    replaced[cell_key] = rdir.name
                runs_by_cell[cell_key] = []
            runs_by_cell[cell_key].append(run)

    methods = sorted(
        {m for m, _ in runs_by_cell},
        key=lambda m: list(runs_by_cell).index(
            next(c for c in runs_by_cell if c[0] == m)
        ),
    )
    problems = [p for p in problems_cfg if any((m, p) in runs_by_cell for m in methods)]

    per_cell = {}
    for (m, p), runs in runs_by_cell.items():
        cell = {}
        for b in BUDGETS:
            for key, src in (("auc", "auc"), ("norm_final", "norm_final")):
                mean, half, n = t_ci([r[src][b] for r in runs])
                cell[f"{key}{b}"] = {"mean": mean, "ci": half, "n": n}
            mean, half, n = t_ci([r["best_raw"][b] for r in runs])
            cell[f"best{b}"] = {"mean": mean, "ci": half, "n": n}
        cell["tokens_in"] = float(np.mean([r["tokens_in"] for r in runs]))
        cell["tokens_out"] = float(np.mean([r["tokens_out"] for r in runs]))
        cell["llm_calls"] = float(np.mean([r["llm_calls"] for r in runs]))
        cell["valid_rate"] = float(np.mean([r["valid_rate"] for r in runs]))
        mtok = (cell["tokens_in"] + cell["tokens_out"]) / 1e6
        cell["auc200_per_mtok"] = cell["auc200"]["mean"] / mtok if mtok else None
        cell["runs"] = len(runs)
        cell["source"] = replaced.get((m, p))
        cell["failed"] = [
            {"seed": r["seed"], "evaluations": r["evaluations"], "error": r["error"]}
            for r in runs
            if r["failed"]
        ]
        curves = np.array([r["curve"] for r in runs])
        cell["curve"] = {
            "median": np.median(curves, axis=0).tolist(),
            "q25": np.percentile(curves, 25, axis=0).tolist(),
            "q75": np.percentile(curves, 75, axis=0).tolist(),
        }
        minimise = problems_cfg[p]["minimise"]
        bests = [r for r in runs if r["best"] is not None]
        if bests:
            top = bests[0]
            for r in bests[1:]:
                if better(r["raw_best"], top["raw_best"], minimise):
                    top = r
            cell["best_solution"] = {
                "seed": top["seed"],
                "eval": top["best_eval"],
                "fitness": top["raw_best"],
                "name": top["best"].get("name"),
                "description": top["best"].get("description"),
                "code": top["best"].get("code"),
                "chain": top["chain"],
            }
        per_cell[(m, p)] = cell

    # Views: all LLMs together, then each LLM on its own.
    llms = list(dict.fromkeys(llm_of[m] for m in methods))
    views = {"all": methods}
    for llm in llms:
        views[llm] = [m for m in methods if llm_of[m] == llm]
    for p in problems:
        for view, ms in views.items():
            r = rank_rows(
                {
                    m: per_cell[(m, p)]["auc200"]["mean"]
                    for m in ms
                    if (m, p) in per_cell
                }
            )
            for m, v in r.items():
                per_cell[(m, p)].setdefault("rank", {})[view] = v

    included = [p for p in problems if problems_cfg[p].get("status", "ok") == "ok"]
    scopes = {"all": included}
    for t in anchors["types"]:
        scopes[t] = [p for p in included if problems_cfg[p]["type"] == t]
    aggregates = {
        view: {s: aggregate(ps, per_cell, runs_by_cell, ms) for s, ps in scopes.items()}
        for view, ms in views.items()
    }

    comparison = compare_llms(llms, scopes, per_cell, methods, llm_of)

    info_path = HERE / "methods.json"
    method_info = json.load(open(info_path)) if info_path.exists() else {}
    shown = {m.split(" | ", 1)[1] for m in methods}
    method_info = {k: v for k, v in method_info.items() if k in shown}
    llms_path = HERE / "llms.json"
    llm_info = json.load(open(llms_path)) if llms_path.exists() else {}

    data = {
        "budgets": list(BUDGETS),
        "method_info": method_info,
        "llms": [dict(key=llm, **llm_info.get(llm, {})) for llm in llms],
        "experiments": experiments,
        "types": anchors["types"],
        "methods": [
            {"key": m, "llm": llm_of[m], "method": m.split(" | ", 1)[1]}
            for m in methods
        ],
        "problems": [dict(name=p, **problems_cfg[p]) for p in problems],
        "scopes": scopes,
        "aggregates": aggregates,
        "cells": {f"{m}||{p}": c for (m, p), c in per_cell.items()},
        "llm_comparison": comparison,
    }
    data = clean(data)

    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "leaderboard_data.json", "w") as fh:
        json.dump(data, fh, separators=(",", ":"))
    write_csv(data, out_dir / "metrics.csv")
    template = (HERE / "template.html").read_text()
    payload = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")
    (out_dir / "leaderboard.html").write_text(
        template.replace("/*__LEADERBOARD_DATA__*/null", payload)
    )
    return data


def write_csv(data: dict, path: Path) -> None:
    import csv

    cols = ["llm", "method", "problem", "type", "status", "runs", "failed_runs"]
    cols += ["rank", "rank_all_llms"]
    for b in BUDGETS:
        cols += [
            f"auc{b}_mean",
            f"auc{b}_ci",
            f"best{b}_mean",
            f"best{b}_ci",
            f"best{b}_n",
            f"norm_final{b}_mean",
        ]
    cols += ["valid_rate", "tokens_in", "tokens_out", "llm_calls", "auc200_per_mtok"]
    meta = {m["key"]: m for m in data["methods"]}
    probs = {p["name"]: p for p in data["problems"]}
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(cols)
        for key, c in data["cells"].items():
            m, p = key.split("||")
            row = [
                meta[m]["llm"],
                meta[m]["method"],
                p,
                probs[p]["type"],
                probs[p].get("status", "ok"),
                c["runs"],
                len(c["failed"]),
                c["rank"].get(meta[m]["llm"]),
                c["rank"].get("all"),
            ]
            for b in BUDGETS:
                row += [
                    c[f"auc{b}"]["mean"],
                    c[f"auc{b}"]["ci"],
                    c[f"best{b}"]["mean"],
                    c[f"best{b}"]["ci"],
                    c[f"best{b}"]["n"],
                    c[f"norm_final{b}"]["mean"],
                ]
            row += [
                c["valid_rate"],
                c["tokens_in"],
                c["tokens_out"],
                c["llm_calls"],
                c["auc200_per_mtok"],
            ]
            w.writerow(row)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("results", nargs="+", type=Path)
    parser.add_argument("-o", "--out", type=Path, default=HERE / "build")
    parser.add_argument(
        "--exclude-method",
        action="append",
        default=[],
        metavar="NAME",
        help="leave out a method, by name or as 'LLM | method' (its runs stay "
        "in the results); can be repeated",
    )
    parser.add_argument(
        "--rename",
        action="append",
        default=[],
        metavar="OLD=NEW",
        help="show method OLD as NEW (after the exclusions); can be repeated",
    )
    args = parser.parse_args()
    rename = dict(r.split("=", 1) for r in args.rename)
    data = build(args.results, args.out, tuple(args.exclude_method), rename)
    print(
        f"{len(data['cells'])} cells, {len(data['problems'])} problems, "
        f"{len(data['scopes']['all'])} in the aggregate views"
    )
    for view, aggs in data["aggregates"].items():
        agg = aggs["all"]
        print(f"View {view}:")
        for m, r in sorted(agg["methods"].items(), key=lambda kv: kv[1]["avg_rank"]):
            print(
                f"  {m:36s} rank {r['avg_rank']:5.2f}  AUC200 "
                f"{r['auc200']['mean']:.3f} [{r['auc200']['lo']:.3f}, "
                f"{r['auc200']['hi']:.3f}]  valid {r['valid_rate']:.2f}  tok/run "
                f"{(r['tokens_in'] + r['tokens_out']) / 1e6:.2f}M"
                f"  failed {r['failed_runs']}"
            )
        print("  Friedman:", agg["friedman"])


if __name__ == "__main__":
    main()
