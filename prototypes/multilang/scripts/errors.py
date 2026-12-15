"""How failures of a native candidate show up (Phase 0).

Builds small faulty candidates in each language and records what the build
and the driver report: this becomes the feedback to the LLM in Phase 1.

    uv run python prototypes/multilang/scripts/errors.py [--json FILE]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import native  # noqa: E402

CPP = """#include "blade.hpp"
#include <stdexcept>
#include <vector>
class Bad {
public:
    Bad(int budget, int dim) : dim_(dim) {}
    void operator()(blade::BlackBox& f) {
        std::vector<double> x(dim_, 0.0);
        BODY
    }
private:
    int dim_;
};
BLADE_REGISTER(Bad)
"""

RUST = """use crate::blade::{BlackBox, Optimizer};
pub struct Bad { dim: usize }
impl Optimizer for Bad {
    fn new(_budget: usize, dim: usize) -> Self { Bad { dim } }
    fn optimize(&mut self, f: &mut BlackBox) {
        let mut x = vec![0.0; self.dim];
        BODY
    }
}
crate::blade_register!(Bad);
"""

GO = """package main
type Bad struct{ dim int }
func NewAlgorithm(budget, dim int) Optimizer { return &Bad{dim: dim} }
func (a *Bad) Optimize(f *BlackBox) {
	x := make([]float64, a.dim)
	BODY
}
"""

CASES = {
    "exception": {
        "cpp": 'f(x); throw std::runtime_error("step size became negative");',
        "rust": 'f.call(&x); x[0] = 1.0; panic!("step size became negative");',
        "go": 'f.Call(x); panic("step size became negative")',
    },
    "index_out_of_range": {
        "cpp": "f(x); x.at(dim_ + 3) = 1.0;",
        "rust": "f.call(&x); let i = self.dim + 3; x[i] = 1.0;",
        "go": "f.Call(x); i := a.dim + 3; x[i] = 1.0",
    },
    "segfault": {
        "cpp": "f(x); volatile double* p = nullptr; *p = 1.0;",
        "rust": "f.call(&x); unsafe { let p: *mut f64 = std::ptr::null_mut(); std::ptr::write_volatile(p, 1.0); } x[0] = 1.0;",
        "go": "f.Call(x); var p *float64; *p = 1.0",
    },
    "wrong_length": {
        "cpp": "std::vector<double> y(dim_ + 1, 0.0); f(y);",
        "rust": "x.push(0.0); f.call(&x);",
        "go": "f.Call(append(x, 0.0))",
    },
    "catches_stop_signal": {
        "cpp": "while (true) { try { f(x); } catch (...) {} }",
        "rust": "loop { let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| { f.call(&x); })); x[0] = 0.0; }",
        "go": "for { func() { defer func() { recover() }(); f.Call(x) }() }",
    },
    "returns_early": {
        "cpp": "f(x);",
        "rust": "f.call(&x); x[0] = 1.0;",
        "go": "f.Call(x)",
    },
    "goroutine_panic": {
        "go": 'done := make(chan bool); go func() { panic("worker failed") }(); <-done; f.Call(x)',
    },
    "compile_error": {
        "cpp": "double y = f(x) + undefined_variable;",
        "rust": "let y: f64 = f.call(&x) + undefined_variable;",
        "go": "y := f.Call(x) + undefinedVariable",
    },
    "type_error": {
        "cpp": "int y = f(x); std::vector<int> z = x;",
        "rust": "let y: i32 = f.call(&x);",
        "go": "var y int = f.Call(x)",
    },
}

TEMPLATES = {"cpp": CPP, "rust": RUST, "go": GO}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    results = []
    for case, bodies in CASES.items():
        for lang, body in bodies.items():
            code = TEMPLATES[lang].replace("BODY", body)
            b = native.build(lang, code, use_cache=False)
            row = {
                "case": case,
                "language": lang,
                "build_ok": b.ok,
                "build_log": b.log[:1200] if not b.ok else "",
            }
            if b.ok:
                r = native.run_driver(b.library, [(1, 1, 2)], timeout=60)
                runs = [e for e in r["events"] if e["event"] in ("run", "start")]
                last = runs[-1] if runs else {}
                row.update(
                    returncode=r["returncode"],
                    last_event=last.get("event"),
                    status=last.get("status"),
                    message=last.get("message", ""),
                    stderr=r["stderr"][-600:],
                )
            results.append(row)
            outcome = (
                f"rc={row.get('returncode')} {row.get('last_event')}/"
                f"{row.get('status')} {row.get('message', '')[:80]!r}"
                if b.ok
                else "BUILD FAILED"
            )
            print(f"{case:22s} {lang:5s} {outcome}")
    if args.json:
        args.json.write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
