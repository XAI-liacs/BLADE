"""Summarise BLADE result folders: runs, evaluations, validity, tokens.

Reads only the files BLADE writes (progress.json, experimentlog.jsonl and
each run's log.jsonl and conversationlog.jsonl); changes nothing.

    python leaderboard/scripts/summarize_runs.py RESULTS_DIR [...] [--per-method]
        [--markdown]

Definitions:
- valid: the evaluation has a finite fitness (as in build_leaderboard.py);
- timeout / no code / other candidate error: classified from the error
  and feedback of the invalid evaluations;
- harness error: feedback starting with BLADE's HARNESS_ERROR_PREFIX;
- tokens and LLM calls: from conversationlog.jsonl (one "client" entry
  per call with the prompt tokens, one model entry with the output tokens);
  a call "hit max_tokens" when its output is >= MAX_TOKENS tokens.
"""

import argparse
import json
import math
import statistics
from collections import defaultdict
from datetime import datetime
from pathlib import Path

HARNESS_PREFIX = "Evaluation harness error (raised before the generated code"
MAX_TOKENS = 16384


def _jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    out = []
    for line in open(path, errors="replace"):
        line = line.strip()
        if line:
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return out


def _float(v) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return float("nan")


def _time(s):
    return datetime.fromisoformat(s) if s else None


def classify(rec: dict) -> str:
    feedback = str(rec.get("feedback") or "")
    error = str(rec.get("error") or "")
    if feedback.startswith(HARNESS_PREFIX) or error.startswith(HARNESS_PREFIX):
        return "harness"
    if math.isfinite(_float(rec.get("fitness"))):
        return "valid"
    text = (error + " " + feedback).lower()
    if "timeout" in text or "timed out" in text or "time limit" in text:
        return "timeout"
    if "nocode" in text or "no code" in text or "no valid python code" in text:
        return "no_code"
    return "candidate_error"


def run_stats(folder: Path) -> dict:
    recs = _jsonl(folder / "log.jsonl")
    kinds = defaultdict(int)
    for r in recs:
        kinds[classify(r)] += 1
    conv = _jsonl(folder / "conversationlog.jsonl")
    tin = tout = calls = hit = 0
    outs = []
    for m in conv:
        tok = int(m.get("tokens") or 0)
        if m.get("role") == "client":
            tin += tok
            calls += 1
        else:
            tout += tok
            outs.append(tok)
            hit += tok >= MAX_TOKENS
    return dict(
        evaluations=len(recs),
        kinds=dict(kinds),
        tokens_in=tin,
        tokens_out=tout,
        calls=calls,
        responses=len(outs),
        hit_max=hit,
        max_out=max(outs) if outs else 0,
        outs=outs,
    )


def summarize(results: Path) -> dict:
    prog = json.loads((results / "progress.json").read_text())
    exp = {
        (e.get("method_name"), e.get("problem_name"), e.get("seed")): e
        for e in _jsonl(results / "experimentlog.jsonl")
    }
    rows = []
    for r in prog["runs"]:
        st = run_stats(results / r["log_dir"])
        key = (r["method_name"], r["problem_name"], r["seed"])
        e = exp.get(key, {})
        err = (e.get("metadata") or {}).get("error") if e else None
        # BLADE records a failed run in progress.json ("error",
        # "failed_time", no end_time), not necessarily in experimentlog.
        err = err or e.get("error") or r.get("error")
        start = _time(r.get("start_time"))
        end = _time(r.get("end_time") or r.get("failed_time"))
        st.update(
            method=r["method_name"],
            problem=r["problem_name"],
            seed=r["seed"],
            budget=r["budget"],
            done=end is not None and not err,
            failed=bool(err),
            error=err,
            wall=(end - start).total_seconds() if start and end else None,
            start=start,
            end=end,
        )
        rows.append(st)
    return dict(
        name=results.name,
        start=_time(prog.get("start_time")),
        end=_time(prog.get("end_time")),
        total=prog.get("total", len(rows)),
        rows=rows,
    )


def aggregate(rows: list[dict]) -> dict:
    kinds = defaultdict(int)
    for r in rows:
        for k, v in r["kinds"].items():
            kinds[k] += v
    ev = sum(r["evaluations"] for r in rows)
    outs = [o for r in rows for o in r["outs"]]
    walls = [r["wall"] for r in rows if r["wall"] is not None and r["done"]]
    return dict(
        runs=len(rows),
        done=sum(r["done"] for r in rows),
        failed=sum(r["failed"] for r in rows),
        evaluations=ev,
        valid=kinds["valid"],
        valid_rate=kinds["valid"] / ev if ev else float("nan"),
        timeout=kinds["timeout"],
        no_code=kinds["no_code"],
        candidate_error=kinds["candidate_error"],
        harness=kinds["harness"],
        calls=sum(r["calls"] for r in rows),
        tokens_in=sum(r["tokens_in"] for r in rows),
        tokens_out=sum(r["tokens_out"] for r in rows),
        mean_out=statistics.mean(outs) if outs else float("nan"),
        median_out=statistics.median(outs) if outs else float("nan"),
        hit_max=sum(r["hit_max"] for r in rows),
        max_out=max(outs) if outs else 0,
        wall_mean=statistics.mean(walls) if walls else float("nan"),
        wall_max=max(walls) if walls else float("nan"),
    )


COLS = [
    ("runs", "runs"),
    ("done", "done"),
    ("failed", "failed"),
    ("evaluations", "evals"),
    ("valid_rate", "valid"),
    ("timeout", "timeout"),
    ("no_code", "no code"),
    ("candidate_error", "cand. err"),
    ("harness", "harness"),
    ("calls", "LLM calls"),
    ("tokens_in", "tok in"),
    ("tokens_out", "tok out"),
    ("mean_out", "out/call"),
    ("hit_max", "hit max"),
    ("max_out", "max out"),
    ("wall_mean", "wall/run s"),
]


def fmt(v, key):
    if isinstance(v, float):
        if math.isnan(v):
            return "-"
        return f"{v:.1%}" if key == "valid_rate" else f"{v:.0f}"
    return f"{v:,}" if isinstance(v, int) and v >= 10000 else str(v)


def table(groups: dict[str, dict], markdown: bool) -> str:
    head = ["", *[c[1] for c in COLS]]
    lines = [[k, *[fmt(a[c[0]], c[0]) for c in COLS]] for k, a in groups.items()]
    if markdown:
        out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
        out += ["| " + " | ".join(l) + " |" for l in lines]
        return "\n".join(out)
    w = [max(len(str(x)) for x in col) for col in zip(head, *lines)]
    return "\n".join(
        "  ".join(str(x).rjust(n) if i else str(x).ljust(n)
                  for i, (x, n) in enumerate(zip(row, w)))
        for row in [head, *lines]
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results", nargs="+", type=Path)
    ap.add_argument("--per-method", action="store_true")
    ap.add_argument("--markdown", action="store_true")
    ap.add_argument("--errors", action="store_true", help="list failed runs")
    a = ap.parse_args()
    for res in a.results:
        s = summarize(res)
        rows = s["rows"]
        groups = {}
        if a.per_method:
            by = defaultdict(list)
            for r in rows:
                by[r["method"]].append(r)
            groups = {m: aggregate(v) for m, v in by.items()}
        groups["all"] = aggregate(rows)
        tot = groups["all"]
        budget_total = sum(r["budget"] for r in rows)
        span = ((s["end"] or datetime.now()) - s["start"]).total_seconds()
        print(f"\n## {s['name']}\n")
        print(
            f"start {s['start']:%Y-%m-%d %H:%M}, "
            f"{'end ' + format(s['end'], '%Y-%m-%d %H:%M') if s['end'] else 'running'}"
            f", wall {span / 3600:.2f} h; runs {tot['done']} done / "
            f"{tot['failed']} failed / {s['total']} total; evaluated "
            f"{tot['evaluations']:,} of {budget_total:,}; output "
            f"{tot['tokens_out'] / span:.0f} tok/s over the wall time\n"
        )
        print(table(groups, a.markdown))
        if a.errors:
            for r in rows:
                if r["failed"]:
                    print(f"FAILED {r['method']} / {r['problem']} / "
                          f"{r['seed']}: {str(r['error'])[:300]}")


if __name__ == "__main__":
    main()
