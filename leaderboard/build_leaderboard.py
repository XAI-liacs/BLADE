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
against all others). The overview (the home page) ranks the methods over
all LLMs, problems and runs together: methods ranked within every (LLM,
problem) pair, over the LLMs that ran all methods. *Compare LLMs* ranks the
LLMs within every (method, problem) pair, for every set of two or more
LLMs, on the methods all of them ran. LLM descriptions come from
``llms.json``.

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
  stratified bootstrap (seeds resampled within each problem; in the
  overview and the LLM comparison within each LLM, method and problem).
* Rank: per problem, methods ranked by mean AUC@200 (1 = best, ties
  averaged), within one LLM or over all LLMs; Friedman test and Nemenyi
  critical difference over problems.
"""

import argparse
import ast
import json
import math
import zlib
from collections import defaultdict
from itertools import combinations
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


class CellBoot:
    """Bootstrap means of each cell's seeds, drawn once per cell and metric.

    Every aggregate over a set of cells averages these draws (a stratified
    bootstrap: seeds resampled within each cell), so a cell's draws are the
    same in every view and adding a method or an LLM never changes the
    intervals of the others.
    """

    def __init__(self, runs_by_cell):
        self.runs_by_cell = runs_by_cell
        self.cache = {}

    def __call__(self, cell, key, b):
        ck = (cell, key, b)
        if ck not in self.cache:
            v = np.array([r[key][b] for r in self.runs_by_cell[cell]])
            seed = zlib.crc32(f"{cell[0]}||{cell[1]}||{key}{b}".encode())
            rng = np.random.default_rng(seed)
            idx = rng.integers(0, len(v), (N_BOOT, len(v)))
            self.cache[ck] = (float(v.mean()), v[idx].mean(axis=1))
        return self.cache[ck]


def pooled(cells, runs_by_cell, boot) -> dict:
    """Mean metrics over ``cells`` (each cell weighs the same), with CIs."""
    res = {}
    for key in ("auc", "norm_final"):
        for b in BUDGETS:
            draws = [boot(c, key, b) for c in cells]
            point = float(np.mean([d[0] for d in draws]))
            lo, hi = np.percentile(np.mean([d[1] for d in draws], axis=0), [2.5, 97.5])
            res[f"{key}{b}"] = {"mean": point, "lo": float(lo), "hi": float(hi)}
    runs = [r for c in cells for r in runs_by_cell[c]]
    res["valid_rate"] = float(np.mean([r["valid_rate"] for r in runs]))
    res["tokens_in"] = float(np.mean([r["tokens_in"] for r in runs]))
    res["tokens_out"] = float(np.mean([r["tokens_out"] for r in runs]))
    res["failed_runs"] = int(sum(r["failed"] for r in runs))
    res["runs"] = len(runs)
    return res


def block_ranks(entries, blocks, value):
    """Rank ``entries`` within every block on ``value(entry, block)``.

    Returns the ranks (one list per entry, in block order), the Friedman
    test with the Nemenyi critical difference (None for fewer than 3
    entries or 2 blocks) and the number of blocks each entry wins (shared
    first places count for every entry that shares them).
    """
    ranks = {e: [] for e in entries}
    wins = {e: 0 for e in entries}
    matrix = []
    for blk in blocks:
        vals = {e: value(e, blk) for e in entries}
        r = rank_rows(vals)
        for e in entries:
            ranks[e].append(r[e])
            wins[e] += r[e] == min(r.values())
        matrix.append([vals[e] for e in entries])
    k, n = len(entries), len(blocks)
    friedman = None
    if k >= 3 and n >= 2:
        stat, pval = stats.friedmanchisquare(*np.array(matrix).T)
        cd = nemenyi_q05(k) * math.sqrt(k * (k + 1) / (6 * n))
        friedman = {"chi2": float(stat), "p": float(pval), "cd": cd, "k": k, "n": n}
    return ranks, friedman, wins


def complete(llm, name, problems, per_cell) -> bool:
    return all((f"{llm} | {name}", p) in per_cell for p in problems)


def overview(llms, scopes, types, per_cell, runs_by_cell, methods, boot):
    """Methods over all LLMs, problems and runs, per scope.

    A method is ranked when at least half of the LLMs ran it on every
    problem of the scope; the LLMs that ran all of these methods are the
    ones in the ranking (an LLM that ran only a few methods, such as an
    ablation, is shown but not ranked). Every (LLM, problem) pair is one
    block: methods are ranked within it on mean AUC@200, and the Friedman
    test and Nemenyi critical difference run over the blocks.
    """
    names = list(dict.fromkeys(m.split(" | ", 1)[1] for m in methods))
    out = {}
    for scope, ps in scopes.items():
        if not ps:
            continue
        ranked = [
            n
            for n in names
            if 2 * sum(complete(l, n, ps, per_cell) for l in llms) >= len(llms)
        ]
        in_llms = [l for l in llms if all(complete(l, n, ps, per_cell) for n in ranked)]
        if not ranked or not in_llms:
            continue
        blocks = [(l, p) for l in in_llms for p in ps]
        ranks, friedman, wins = block_ranks(
            ranked,
            blocks,
            lambda n, blk: per_cell[(f"{blk[0]} | {n}", blk[1])]["auc200"]["mean"],
        )
        rows = {}
        for n in ranked:
            cells = [(f"{l} | {n}", p) for l, p in blocks]
            row = pooled(cells, runs_by_cell, boot)
            row["avg_rank"] = float(np.mean(ranks[n]))
            row["wins"] = wins[n]
            row["rank_by_llm"] = {
                l: float(np.mean([r for r, b in zip(ranks[n], blocks) if b[0] == l]))
                for l in in_llms
            }
            row["rank_by_type"] = {
                t: float(
                    np.mean(
                        [
                            r
                            for r, b in zip(ranks[n], blocks)
                            if b[1] in scopes.get(t, [])
                        ]
                    )
                )
                for t in types
                if scope == "all" and scopes.get(t)
            }
            row["auc200_by_llm"] = {
                l: float(
                    np.mean([per_cell[(f"{l} | {n}", p)]["auc200"]["mean"] for p in ps])
                )
                for l in llms
                if complete(l, n, ps, per_cell)
            }
            row["auc200_by_problem"] = {
                p: float(
                    np.mean(
                        [per_cell[(f"{l} | {n}", p)]["auc200"]["mean"] for l in in_llms]
                    )
                )
                for p in ps
            }
            curves = [
                np.mean([r["curve"] for r in runs_by_cell[c]], axis=0) for c in cells
            ]
            row["curve"] = np.mean(curves, axis=0).tolist()
            rows[n] = row
        out[scope] = {
            "llms": in_llms,
            "methods": ranked,
            "blocks": len(blocks),
            "rows": rows,
            "friedman": friedman,
        }
    return out


def compare_llms(llms, scopes, per_cell, runs_by_cell, methods, boot) -> dict:
    """The LLMs against each other, for every set of two or more LLMs.

    Per set and scope, the methods compared are those every LLM of the set
    ran on every problem of the scope. Every (method, problem) pair is one
    block: the LLMs are ranked within it on mean AUC@200 (Friedman test and
    Nemenyi critical difference over the blocks), and every two LLMs are
    compared paired over the blocks (mean difference, wins, Wilcoxon
    signed-rank p-value).
    """
    names = list(dict.fromkeys(m.split(" | ", 1)[1] for m in methods))
    out = {}
    for size in range(2, len(llms) + 1):
        for subset in combinations(llms, size):
            res = {}
            for scope, ps in scopes.items():
                common = [
                    n
                    for n in names
                    if all(complete(l, n, ps, per_cell) for l in subset)
                ]
                if not ps or not common:
                    continue
                blocks = [(n, p) for n in common for p in ps]

                def auc(l, blk):
                    return per_cell[(f"{l} | {blk[0]}", blk[1])]["auc200"]["mean"]

                ranks, friedman, wins = block_ranks(list(subset), blocks, auc)
                rows = {}
                for l in subset:
                    cells = [(f"{l} | {n}", p) for n, p in blocks]
                    row = pooled(cells, runs_by_cell, boot)
                    row["avg_rank"] = float(np.mean(ranks[l]))
                    row["wins"] = wins[l]
                    rows[l] = row
                pairs = []
                for a, b in combinations(subset, 2):
                    va = np.array([auc(a, blk) for blk in blocks])
                    vb = np.array([auc(b, blk) for blk in blocks])
                    d = va - vb
                    pval = (
                        float(stats.wilcoxon(va, vb).pvalue)
                        if len(d) >= 5 and np.any(d != 0)
                        else None
                    )
                    pairs.append(
                        {
                            "a": a,
                            "b": b,
                            "delta": float(d.mean()),
                            "a_better": int((d > 0).sum()),
                            "b_better": int((d < 0).sum()),
                            "n": len(d),
                            "wilcoxon_p": pval,
                        }
                    )
                res[scope] = {
                    "methods": common,
                    "blocks": len(blocks),
                    "rows": rows,
                    "friedman": friedman,
                    "pairs": pairs,
                }
            out["+".join(subset)] = res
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

    boot = CellBoot(runs_by_cell)
    over = overview(
        llms, scopes, list(anchors["types"]), per_cell, runs_by_cell, methods, boot
    )
    comparison = compare_llms(llms, scopes, per_cell, runs_by_cell, methods, boot)
    shown_runs = [r for runs in runs_by_cell.values() for r in runs]
    totals = {
        "runs": len(shown_runs),
        "evaluations": int(sum(min(r["evaluations"], MAX_BUDGET) for r in shown_runs)),
        "tokens": int(sum(r["tokens_in"] + r["tokens_out"] for r in shown_runs)),
    }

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
        "overview": over,
        "llm_comparison": comparison,
        "totals": totals,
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
    cols += ["valid_rate", "tokens_in", "tokens_out", "llm_calls"]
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
