"""Parity of the native path with BLADE's Python path (Phase 0).

Runs the deterministic (1+1)-ES (candidates/*/parity.*) on BBOB and SBOX-COST
through BBOB_SBOX.evaluate (Python, ioh 0.4.2) and through the native driver
(C++, Rust, Go), and compares the AOCC of every (fid, iid, dim) run. The
algorithms produce bit-identical points in every language, so any difference
comes from the evaluation side.

    uv run python prototypes/multilang/scripts/parity.py [--budget-factor N]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import ioh

sys.path.insert(0, str(Path(__file__).resolve().parent))
import native  # noqa: E402

from iohblade.benchmarks import BBOB_SBOX  # noqa: E402
from iohblade.solution import Solution  # noqa: E402

CANDIDATES = native.HERE / "candidates"
SOURCES = {
    "cpp": CANDIDATES / "cpp/parity.cpp",
    "rust": CANDIDATES / "rust/parity.rs",
    "go": CANDIDATES / "go/parity.go",
}


def python_aocc(problem_class, instances, dims, budget_factor):
    problem = BBOB_SBOX(
        training_instances=instances,
        dims=dims,
        budget_factor=budget_factor,
        problem_type=problem_class,
        name="parity",
    )
    code = (CANDIDATES / "python/parity.py").read_text()
    t0 = time.perf_counter()
    solution = problem.evaluate(Solution(code=code, name="ParityES"))
    elapsed = time.perf_counter() - t0
    data = solution.get_metadata("performance_data")
    if data is None:
        raise RuntimeError(f"Python evaluation failed: {solution.feedback}")
    return {
        (int(d["fid"]), int(d["iid"]), int(d["dim"])): float(d["auc"]) for d in data
    }, elapsed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--budget-factor", type=int, default=1000)
    parser.add_argument("--iids", default="1,3")
    parser.add_argument("--dims", default="2,5,10")
    parser.add_argument("--json", type=Path, help="write the results here")
    args = parser.parse_args()
    iids = [int(v) for v in args.iids.split(",")]
    dims = [int(v) for v in args.dims.split(",")]
    instances = [(f, i) for f in range(1, 25) for i in iids]
    runs = [(f, i, d) for d in dims for f, i in instances]

    builds = {
        lang: native.build(lang, src.read_text()) for lang, src in SOURCES.items()
    }
    for lang, b in builds.items():
        if not b.ok:
            sys.exit(f"{lang} build failed:\n{b.log}")

    report = {"budget_factor": args.budget_factor, "runs": len(runs), "classes": {}}
    worst = 0.0
    for name, cls in (("BBOB", ioh.ProblemClass.BBOB), ("SBOX", ioh.ProblemClass.SBOX)):
        reference, py_time = python_aocc(cls, instances, dims, args.budget_factor)
        entry = {"python_s": py_time}
        for lang, b in builds.items():
            t0 = time.perf_counter()
            result = native.run_driver(b.library, runs, name, args.budget_factor)
            elapsed = time.perf_counter() - t0
            got = {
                (e["fid"], e["iid"], e["dim"]): e["aocc"]
                for e in result["events"]
                if e["event"] == "run"
            }
            missing = set(reference) - set(got)
            diffs = [abs(got[k] - reference[k]) for k in reference if k in got]
            max_diff = float(max(diffs)) if diffs else float("nan")
            exact = int(sum(d == 0.0 for d in diffs))
            worst = max(worst, max_diff)
            entry[lang] = {
                "max_abs_diff": max_diff,
                "bit_identical": exact,
                "compared": len(diffs),
                "missing": len(missing),
                "driver_s": elapsed,
            }
            print(
                f"{name:4s} {lang:4s}: {len(diffs)} runs, max |dAOCC| = {max_diff:.3g},"
                f" {exact} bit-identical, {len(missing)} missing"
                f" (driver {elapsed:.2f} s, Python {py_time:.2f} s)"
            )
        report["classes"][name] = entry
    if args.json:
        args.json.write_text(json.dumps(report, indent=2))
    sys.exit(0 if worst < 1e-12 else 1)


if __name__ == "__main__":
    main()
