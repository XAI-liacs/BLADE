# Multi-language candidates for BBOB: Phase 0 prototype

Prototype of the native evaluation path of
[#279](https://github.com/XAI-liacs/BLADE/issues/279): a C++ driver around
IOHexperimenter evaluates algorithms written in C++, Rust or Go, scored
exactly like BLADE's Python path. See [DESIGN.md](DESIGN.md) for the design
and the decisions for Phase 1. Linux only.

Since Phase 1 the driver, the C ABI header and the preludes live in the
package, `iohblade/native/sources/`, and the build code is `iohblade.native`
(setup: `iohblade native setup`). This folder keeps the Phase 0 candidates,
scripts and results.

[NEXT_STEPS_PROMPT.md](NEXT_STEPS_PROMPT.md) is a prompt for an agent that
continues the study (setup, pilot, main study, analysis) on the experiment
machine.

```
candidates/                 parity (1+1)-ES and a CMA-ES in Python, C++, Rust, Go
scripts/native.py           the scripts' interface to iohblade.native
scripts/parity.py           native vs Python AOCC
scripts/errors.py           how failures show up
scripts/bench.py            compile times, cost per evaluation, stability
results/                    output of the scripts on the machine below
```

## Running it

Needs g++, rustc/cargo and go, and network access once.

```bash
uv run iohblade native setup                         # ~1 min, into ~/.cache/iohblade/native
uv run python prototypes/multilang/scripts/parity.py
uv run python prototypes/multilang/scripts/errors.py
uv run python prototypes/multilang/scripts/bench.py  # add --quick for a short run
```

## Results

Machine: 4-core Linux container, g++ 13.3, rustc 1.97.0, go 1.24.7. Raw
output in `results/`.

**Parity** (`results/parity.json`, `results/parity_iid2.json`): 384 runs per
language (BBOB and SBOX-COST, f1–f24, iids 1–3, dims 2/5/10, budget factor
1000, the 5-D runs stop early). The AOCC of C++, Rust and Go equals
`BBOB_SBOX.evaluate` (ioh 0.4.2): 382 runs bit-identical, 2 differ by
3.3e-16 (numpy's vs glibc's `log10`, see DESIGN.md). The driver needs
~0.5 s for what takes ~28 s in Python.

**Build time per candidate** (median of 3, wall-clock):

| Candidate | C++ | Rust (`rustc`) | Rust (`cargo`, Phase 0 only) | Go |
|---|---|---|---|---|
| (1+1)-ES, std only | 0.39 s | 0.28 s | 0.31 s | 0.67 s |
| CMA-ES with the library set | 9.2 s (Eigen) | 1.1 s (nalgebra) | 0.9 s | 0.8 s (gonum) |

One-off: IOH + driver ~27 s; Rust crates ~15 s.

**CPU time per evaluation** (µs, one run each, budget factor 200 000 / 50 000
for the ES, 20 000 / 5 000 for CMA-ES):

| Algorithm | Function | Python | C++ | Rust | Go | IOH function alone |
|---|---|---|---|---|---|---|
| (1+1)-ES | f1, 5-D | 9.51 | 0.088 | 0.097 | 0.137 | 0.076 |
| (1+1)-ES | f15, 20-D | 95.1 | 1.96 | 2.11 | 2.33 | 1.78 |
| CMA-ES | f1, 5-D | 12.2 | 0.60 | 0.52 | 1.16 | |
| CMA-ES | f15, 20-D | 14.3 | 3.96 | 3.87 | 7.02 | |

* The cost of calling back into the driver is small: ~0.01 µs per evaluation
  for C++ and Rust, ~0.06 µs for Go (cgo).
* The (1+1)-ES in Python is pure Python (for parity), hence slow; the CMA-ES
  uses numpy. The Go CMA-ES allocates per sample. These are properties of
  these implementations, not of the languages: an example of the
  algorithm-level effects RQ3 is about.
* "IOH function alone" is measured with `--profile-evals` (two clock reads
  per evaluation included).

**Timing stability**: (1+1)-ES, f15 10-D, 200 000 evaluations, 5 repeats:
coefficient of variation of the run's CPU time 1.7% (C++), 1.4% (Rust),
1.8% (Go).

**Start-up**: whole driver process for one tiny run 2.1 ms (C++), 1.9 ms
(Rust), 3.2 ms (Go); `dlopen` 0.04–0.2 ms.

**Failures** (`results/errors.json`): see the table in DESIGN.md. Every case
gives a usable message or signal, and an algorithm that catches the stop
signal is stopped instead of running into the timeout.
