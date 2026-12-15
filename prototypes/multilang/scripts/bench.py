"""Compile times, cost per evaluation, timing stability (Phase 0).

uv run python prototypes/multilang/scripts/bench.py [--json FILE] [--quick]
"""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path

import ioh

sys.path.insert(0, str(Path(__file__).resolve().parent))
import native  # noqa: E402

from iohblade.benchmarks import BBOB_SBOX  # noqa: E402

CAND = native.HERE / "candidates"
EXT = {"cpp": "cpp", "rust": "rs", "go": "go"}


def source(lang, name):
    return (CAND / lang / f"{name}.{EXT[lang]}").read_text()


def version(cmd):
    return subprocess.run(cmd, capture_output=True, text=True).stdout.splitlines()[0]


def compile_times(repeats):
    rows = []
    # Phase 0 also timed Rust builds with cargo (as fast as rustc); the
    # package builds with rustc only.
    variants = [("cpp", {}), ("rust", {}), ("go", {})]
    for name in ("parity", "cmaes"):
        for lang, kw in variants:
            walls, cpus = [], []
            for _ in range(repeats):
                b = native.build(lang, source(lang, name), use_cache=False, **kw)
                assert b.ok, b.log
                walls.append(b.wall_s)
                cpus.append(b.cpu_s)
            label = lang + (f" ({kw['mode']})" if kw else "")
            rows.append(
                {
                    "candidate": name,
                    "language": label,
                    "wall_s_median": statistics.median(walls),
                    "cpu_s_median": statistics.median(cpus),
                    "repeats": repeats,
                }
            )
            print(
                f"compile {name:6s} {label:12s} wall {statistics.median(walls):6.2f} s"
                f"  cpu {statistics.median(cpus):6.2f} s"
            )
    return rows


def python_run(code, cls_name, fid, dim, budget_factor):
    """Cost of one run through BBOB_SBOX._run_once (the Python path)."""
    problem = BBOB_SBOX(
        training_instances=[(fid, 1)],
        dims=[dim],
        budget_factor=budget_factor,
        problem_type=ioh.ProblemClass.BBOB,
    )
    namespace: dict = {}
    exec(compile(code, "candidate", "exec"), namespace)
    c0, w0 = time.process_time(), time.perf_counter()
    aocc = problem._run_once(namespace[cls_name], fid, 1, dim, {})
    return {
        "cpu_s": time.process_time() - c0,
        "wall_s": time.perf_counter() - w0,
        "evaluations": budget_factor * dim,
        "aocc": float(aocc),
    }


def native_run(lang, name, fid, dim, budget_factor, profile=False):
    b = native.build(lang, source(lang, name))
    r = native.run_driver(
        b.library, [(fid, 1, dim)], "BBOB", budget_factor, profile=profile
    )
    run = [e for e in r["events"] if e["event"] == "run"][-1]
    loaded = [e for e in r["events"] if e["event"] == "loaded"][-1]
    return {**run, "load_wall_s": loaded["wall_s"]}


def per_eval(quick):
    rows = []
    settings = [
        ("parity", 1, 5, 20_000 if quick else 200_000),
        ("parity", 15, 20, 5_000 if quick else 50_000),
        ("cmaes", 1, 5, 2_000 if quick else 20_000),
        ("cmaes", 15, 20, 500 if quick else 5_000),
    ]
    for name, fid, dim, bf in settings:
        evals = bf * dim
        res = {}
        py = python_run(
            (CAND / "python" / f"{name}.py").read_text(),
            "ParityES" if name == "parity" else "CMAES",
            fid,
            dim,
            bf,
        )
        res["python"] = py
        for lang in ("cpp", "rust", "go"):
            res[lang] = native_run(lang, name, fid, dim, bf)
        if name == "parity":
            prof = native_run("cpp", name, fid, dim, bf, profile=True)
            res["ioh_function_only"] = {"cpu_s": prof["eval_cpu_s"]}
        for lang, r in res.items():
            us = 1e6 * r["cpu_s"] / evals
            rows.append(
                {
                    "candidate": name,
                    "fid": fid,
                    "dim": dim,
                    "evaluations": evals,
                    "language": lang,
                    "cpu_s": r["cpu_s"],
                    "us_per_eval": us,
                    "aocc": r.get("aocc"),
                }
            )
            print(
                f"per-eval {name:6s} f{fid:<2d} {dim:2d}-D {lang:18s} {us:9.3f} us/eval"
                f"  (run cpu {r['cpu_s']:.3f} s)"
            )
    return rows


def stability(repeats, quick):
    rows = []
    bf = 2_000 if quick else 20_000
    for lang in ("cpp", "rust", "go"):
        cpus = [native_run(lang, "parity", 15, 10, bf)["cpu_s"] for _ in range(repeats)]
        mean = statistics.mean(cpus)
        cv = statistics.stdev(cpus) / mean if len(cpus) > 1 else 0.0
        rows.append(
            {
                "language": lang,
                "cpu_s_mean": mean,
                "cv": cv,
                "repeats": repeats,
                "evaluations": bf * 10,
            }
        )
        print(f"stability {lang:4s} mean {mean:.4f} s  CV {100 * cv:.1f}%")
    return rows


def startup(repeats):
    rows = []
    for lang in ("cpp", "rust", "go"):
        walls, loads = [], []
        for _ in range(repeats):
            t0 = time.perf_counter()
            r = native_run(lang, "parity", 1, 2, 1)
            walls.append(time.perf_counter() - t0)
            loads.append(r["load_wall_s"])
        rows.append(
            {
                "language": lang,
                "process_wall_s": statistics.median(walls),
                "dlopen_wall_s": statistics.median(loads),
            }
        )
        print(
            f"startup {lang:4s} process {1e3 * statistics.median(walls):.1f} ms,"
            f" dlopen {1e3 * statistics.median(loads):.2f} ms"
        )
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--json", type=Path)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    report = {
        "machine": {
            "platform": platform.platform(),
            "processor": platform.processor(),
            "cpus": __import__("os").cpu_count(),
        },
        "toolchains": {
            "g++": version(["g++", "--version"]),
            "rustc": version(["rustc", "--version"]),
            "go": version(["go", "version"]),
        },
        "compile": compile_times(2 if args.quick else 3),
        "per_eval": per_eval(args.quick),
        "stability": stability(3 if args.quick else 5, args.quick),
        "startup": startup(3 if args.quick else 5),
    }
    if args.json:
        args.json.write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
