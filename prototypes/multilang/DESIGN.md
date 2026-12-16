# Native candidates for BBOB / SBOX-COST: design note (Phase 0)

Issue: [#279](https://github.com/XAI-liacs/BLADE/issues/279). Scope: Linux,
`BBOB_SBOX` only, candidates in C++, Rust and Go next to Python. Written in
Phase 0; since Phase 1 the files named below are in
`iohblade/native/sources/` (`driver.cpp`, `blade_native.h`, `cpp/`, `rust/`,
`go/`) and the build code is `iohblade.native`.

## Architecture

```
BBOB_SBOX.evaluate()                 (Python, inside the evaluation subprocess)
  ├─ build candidate  ──> libcandidate.so     (cached by hash of code + flags)
  └─ run driver       ──> blade_bbob_driver CANDIDATE.so --out result.jsonl ...
                             │ IOH C++ v0.4.2 (BBOB + SBOX), built once
                             │ loop over (fid, iid, dim): budget, AOCC, timing
                             │ dlopen + blade_optimize(task)   [C ABI]
                             ▼
                          candidate (C++ / Rust cdylib / Go c-shared)
                             prelude: BlackBox, over-budget unwinding,
                             export of blade_optimize
```

* The **driver** (`driver.cpp`) is the only implementation of the
  evaluation loop. It owns the IOH problem, the budget, the AOCC and the
  timing. It is built once per IOH version and compiler (~27 s).
* The **candidate** is a shared library loaded with `dlopen`. Linking IOH
  into every candidate would cost ~25 s per build. With `dlopen` the
  candidate is compiled on its own, and IOH is never in the candidate's
  address space as something it can call.
* One driver process evaluates one candidate on all its runs, as the Python
  path does (one process, a new algorithm object per run).
* No stdio protocol: a round-trip costs ~36 µs, against 0.08–2 µs for a BBOB
  evaluation (see README).

## C ABI (`blade_native.h`, version 1)

```c
typedef int (*blade_eval_fn)(void *ctx, const double *x, double *y);
typedef struct blade_task {
    int abi_version; int dim; long long budget;
    const double *lower, *upper;          /* dim values each */
    unsigned long long seed;
    void *ctx; blade_eval_fn eval;
    char *error; int error_size;          /* message for BLADE_FAILED */
} blade_task;
int blade_optimize(blade_task *task);    /* exported by the candidate */
```

* `eval` returns `BLADE_EVAL_OK` (writes `*y`) or `BLADE_EVAL_OVER_BUDGET`.
* `blade_optimize` returns `BLADE_DONE` (the algorithm returned),
  `BLADE_STOPPED` (the budget ran out) or `BLADE_FAILED` (error message in
  `task->error`).
* Exceptions and panics never cross the ABI. The prelude turns the
  over-budget status into the language's own unwinding and catches it again
  at `blade_optimize`.

## What the LLM writes

The algorithm only. Its shape mirrors the Python interface
(`__init__(budget, dim)`, `__call__(func)`):

| | C++17 | Rust 2021 | Go 1.24 |
|---|---|---|---|
| Algorithm | class with `Name(int budget, int dim)` and `void operator()(blade::BlackBox& f)` | struct implementing `Optimizer { fn new(budget, dim) -> Self; fn optimize(&mut self, f: &mut BlackBox) }` | type with `Optimize(f *BlackBox)` and `func NewAlgorithm(budget, dim int) Optimizer` |
| Registration (gives the name) | `BLADE_REGISTER(Name)` | `crate::blade_register!(Name);` | the type `NewAlgorithm` returns |
| Evaluate | `f(x)` (`std::vector<double>` or `const double*`) | `f.call(&x)` | `f.Call(x)` |
| Black box | `dim() budget() lower() upper() evaluations() best_y() best_x() seed()` | same, snake_case | `Dim() Budget() Lower() Upper() Evaluations() BestY() BestX() Seed()` |
| Stop at budget | throws `blade::OverBudget` (not a `std::exception`) | `panic_any(OverBudget)`, caught with `catch_unwind` | `panic(overBudget{})`, caught with `recover` |
| Library set | std + Eigen 3.4.0 | std + rand 0.8.5, rand_distr 0.4.3, nalgebra 0.33.2 | std (`math/rand/v2`) + gonum v0.17.0 |

`Name` is extracted from the registration line (C++ and Rust) or from the
type returned by `NewAlgorithm` (Go). The Python side does not need to parse
the code. The Rust candidate is the module `src/candidate.rs` (it starts with
`use crate::blade::{BlackBox, Optimizer};`). The Go candidate is a file of
`package main`.

Library versions: rand 0.8 rather than 0.9 and Rust edition 2021 rather than
2024, because most of the code LLMs have seen uses them (0.9 renamed
`thread_rng`/`gen`; 2024 requires `#[unsafe(no_mangle)]`). This needs
confirming with the first qwen3.8 runs: a high rate of API-version compile
errors would show up there.

## Budget, AOCC and timing (= Python path)

Mirrors `BBOB_SBOX._run_once` with `aoc_logger(budget, upper=1e2)` and
`correct_aoc`:

* `budget = budget_factor * dim`; bounds from IOH; a new algorithm object
  per (fid, iid, dim).
* After each counted evaluation `e`: `e > budget` → stop (the evaluation is
  counted by IOH, as in Python); `e == budget` → no AOCC term; otherwise
  `aoc += normalised log10(clip(raw_y_best, 1e-8, 1e2))`.
* After the run: `AOCC = 1 - (aoc + clip(budget - evaluations, 0, budget) *
  level(current_best_internal.y)) / budget`.
* Points that IOH rejects (e.g. NaN) are not counted, as in Python. A point
  of the wrong length is an error in the prelude (Python passes it to IOH,
  which returns NaN with a warning).
* An algorithm that catches the stop signal and keeps evaluating is stopped
  after 1000 further calls (status `ignored_budget`, exit 3). The Python path
  then runs until `eval_timeout`.
* Timing is **logged, not capped**. Per run: process CPU time
  (`CLOCK_PROCESS_CPUTIME_ID`, all threads) and wall-clock time of
  `blade_optimize`; optionally (`--profile-evals`) the CPU time spent in the
  IOH function. Per candidate: build CPU/wall time (Python side,
  `RUSAGE_CHILDREN`) and whether the build was cached. `eval_timeout` remains
  only a guard against hangs.

**Parity** (`scripts/parity.py`): a deterministic (1+1)-ES that uses only
+, −, × (SplitMix64, Irwin–Hall normals) produces the same points in all four
languages. On BBOB and SBOX-COST, f1–f24, iids 1, 2 and 3, dims 2/5 (and
10 for iids 1 and 3), 384 runs per language (the 5-D runs stop early to
cover `correct_aoc`), the native AOCC of C++, Rust and Go equals
`BBOB_SBOX.evaluate` with ioh 0.4.2: 382 runs bit-identical, 2 differ by
3.3e-16 (f5, iid 2, 5-D, BBOB and SBOX). The cause is `log10`: `aoc_logger`
uses numpy's, the driver glibc's, and they differ in the last bit for ~2%
of inputs. Not worth matching; the parity test allows 1e-12.

## Output of the driver (JSON lines, `--out` file)

Candidate output on stdout/stderr cannot corrupt it.

```
{"event":"loaded","cpu_s":..,"wall_s":..}
{"event":"start","fid":15,"iid":1,"dim":5}
{"event":"run","fid":15,"iid":1,"dim":5,"status":"stopped","aocc":0.0635,
 "evaluations":10001,"budget":10000,"best_y":22.88,"cpu_s":0.0063,"wall_s":0.0063}
```

`status`: `done`, `stopped`, `failed` (+ `message`), `ignored_budget`.
Non-finite numbers are written as `null`. A `start` without a `run` means
the process died in that run (signal in the exit status).

## Builds

| | Command (flags) | Notes |
|---|---|---|
| C++ | `g++ -std=c++17 -O2 -shared -fPIC -I prelude -I include -isystem eigen` | `-isystem`: without it GCC 13 prints MBs of `-Wignored-attributes` from Eigen. A precompiled header does not help (time is template instantiation: `-O0` 6.7 s, `-O2` 7.7 s). |
| Rust | `rustc --edition 2021 --crate-type cdylib -C opt-level=3 -C panic=unwind src/lib.rs -L dependency=... --extern rand=... --extern rand_distr=... --extern nalgebra=...` | Against the crates pre-built once in the workspace. As fast as `cargo build`, but without Cargo's target-directory lock, so parallel evaluations do not block each other. Phase 1: take the rlib paths from `cargo build --message-format=json`, not from a glob. |
| Go | `go build -buildmode=c-shared` with `GOFLAGS=-mod=mod GOPROXY=off` | Module cache and build cache are shared and safe for concurrent use. |

Pinned: IOH v0.4.2, Eigen 3.4.0, `rust/Cargo.lock`,
`go/go.sum`. Toolchains used here: g++ 13.3, rustc 1.97.0,
go 1.24.7 (Phase 4: pin them for the experiment machine).

## Failures (`scripts/errors.py`, `results/errors.json`)

| Case | C++ | Rust | Go |
|---|---|---|---|
| exception / panic | `failed`, message | `failed`, message | `failed`, message |
| index out of range | `failed` (`.at()` only; `[]` is UB) | `failed`, message | `failed`, message |
| null dereference | process killed (SIGSEGV) | process killed (SIGSEGV) | `failed`, Go runtime error |
| x of wrong length | `failed`, message | `failed`, message | `failed`, message |
| catches the stop signal | `ignored_budget` | `ignored_budget` | `ignored_budget` |
| returns early | `done`, AOCC as Python | same | same |
| panic in a goroutine | | | process aborted (SIGABRT), trace on stderr |
| compile / type error | concise compiler message (≤ 0.4 kB) | concise, with error code | concise; also "declared and not used" |

Phase 1 feedback to the LLM: the compiler message with the cache paths
removed; the message for `failed`; for a signal, e.g. "the algorithm crashed
(segmentation fault)" and the stderr tail. As in Python, it does not say on
which function it happened. Like a Python exception, a failed run ends the
evaluation.

## Decisions for Phase 1

Phase 1 implements 1–3 (paths are stripped by compiling inside the build
folder with relative paths, and Go with `-trimpath`) and only disables core
dumps of the driver; 4–5 come with the `BBOB_SBOX` integration in Phase 2.

1. Driver + `dlopen` + C ABI v1 as above; one driver binary per
   (IOH version, compiler), in the `envs.py` cache.
2. Rust builds with `rustc` against pre-built crates; C++ with `-isystem`
   Eigen; Go with the offline module cache.
3. Feedback mapping as in the failures table; strip cache paths.
4. Timing fields as above, in the solution metadata.
5. Not supported natively (clear error): HPO (SMAC, configuration spaces),
   IOH Analyzer logs (`full_ioh_log`, test runs; the driver can attach
   `ioh::logger::Analyzer` later).
6. Seeds (decided): the prompts tell native algorithms to seed their
   generator with `seed()` (`iohblade.native.api_description`). Each run
   gets its own reproducible seed, SplitMix64 over (evaluation seed, fid,
   iid, dim) (`run_seed`), reported as `seed` in the run's JSON line.
   Python candidates stay unseeded, as before.
7. Open: rlimits (CPU/memory) on the driver process.

## Phase 2: `BBOB_SBOX(language=...)`

```python
from iohblade.benchmarks import BBOB_SBOX
problem = BBOB_SBOX(language="rust", dims=[2, 5], budget_factor=2000)
```

- **Prompt:** the Python prompt's task text, with the language's
  interface (`iohblade.native.api_description`, which asks to seed the
  generator with `seed()`), a seeded random search as the example
  (`example_solution`) and the language's code fence in the answer format.
- **Evaluation:** `evaluate()` routes to `iohblade.native.evaluate_bbob`
  inside the usual evaluation subprocess, over the same (dim, instance)
  order as the Python path. Compile errors, crashes and budget violations
  give the failure fitness and feedback for the LLM. Setting up the
  toolchain, IOH and library set happens in `_ensure_env` (a harness error
  when it fails); the subprocess gets the cache and toolchain variables
  (`ENV_PASSTHROUGH`).
- **Seeds:** `seed` (default 0) is the evaluation seed; each run gets
  `run_seed(seed, fid, iid, dim)`, so an evaluation is reproducible.
- **Metadata:** `performance_data` per run with `auc`, `cpu_s`, `wall_s`
  and (native) `seed`; `build` with the compile CPU/wall time and whether
  it came from the cache. The Python path also records `cpu_s` and `wall_s`
  per run; scores are unchanged.
- **Not supported natively:** HPO and IOH Analyzer logs (`ioh_dir`,
  `full_ioh_log`) raise a `ValueError` when combined with a native language.
- **Methods** do not pass the language to the LLM yet (Phase 3), so
  `iohblade check` passes the problem but not the method for a native
  language.
