# Prompt: continue the multi-language study on the experiment machine

Paste the text below into a coding agent (e.g. Claude Code) started in a
checkout of BLADE's `feature/multilang` branch on the experiment server.

---

You are continuing the multi-language study of BLADE (package `iohblade`),
tracked in https://github.com/XAI-liacs/BLADE/issues/279. Read that issue,
`docs/multilang.rst`, `prototypes/multilang/DESIGN.md` and `CLAUDE.md` first.
Work on the `feature/multilang` branch (or a branch from it, with a pull
request against it); do not push to `main`.

## What exists (Phases 0-4, done)

- LLM-designed optimisation algorithms for BBOB and SBOX-COST in Python,
  C++, Rust and Go: `BBOB_SBOX(language="cpp" | "rust" | "go", seed=0)`, or
  `language:` in a YAML problem's `params`.
- Native evaluation (Linux only): a C++ driver around IOHexperimenter
  v0.4.2 loads the candidate as a shared library and scores it with the same
  AOCC as the Python path (equal to 1e-12). Library sets: Eigen 3.4.0
  (C++), rand 0.8.5 / rand_distr 0.4.3 / nalgebra 0.33.2 (Rust), gonum
  v0.17.0 (Go). Native candidates get a per-run seed (`seed()`).
- Only LLaMEA and RandomSearch generate other languages. The other methods
  are deliberately not adapted: do not change them.
- The only budget is the number of evaluations. CPU time, wall-clock time
  (per run, all languages) and compile time (per candidate) are logged in
  each solution's metadata in `log.jsonl` (`performance_data` entries with
  `cpu_s`, `wall_s`, `seed`; `build` with the compile time and whether it
  was cached). They are not capped; `eval_timeout` only catches hanging
  code.
- `examples/configs/multilang_bbob.yml`: LLaMEA and RandomSearch x {BBOB,
  SBOX} x {python, cpp, rust, go}, 5-D, 5 runs, budget 100, `n_jobs: 1`,
  Qwen3.8-27B through vLLM (`provider: openai`, `base_url`
  `http://localhost:8435/v1`, model name `qwen3.8-27b`, thinking off).

## Step 1: set up this machine (Ubuntu or Rocky Linux 9)

1. Follow "Setting up a server" in `docs/multilang.rst`: g++ and git from
   the distribution, Rust via rustup, Go >= 1.24 from go.dev, then
   `uv sync`, `uv run iohblade native setup`.
2. `uv run iohblade native status` must show all three toolchains.
3. `uv run iohblade check examples/configs/multilang_bbob.yml` must pass
   all checks (it compiles and scores the example of every problem).
   Rocky Linux 9 was only tested for compiling the driver (g++ 11.5); if
   anything else fails there, fix it in BLADE, not by hand on the machine.
4. Ask me which GPUs and port the vLLM server should use, start it (see
   the config's header and `docs/llm.rst`), adjust `base_url` / `model` in
   the config if needed, and run `iohblade check --llm` on the config.
5. Record the machine: CPU model, cores, RAM, OS, compiler versions
   (`iohblade native status`), GPU and vLLM version. Timings are only
   comparable on one machine, so keep `n_jobs` fixed and run nothing else
   CPU-heavy alongside the experiments.

## Step 2: pilot (Phase 6)

Make a copy of the config for the pilot: LLaMEA only, BBOB only, all four
languages, 3 runs, budget 50. Run it, then report before going on:
fraction of valid candidates and the most common failures per language,
best AOCC per language, tokens and time per LLM call, compile times, and
the total wall-clock time, with an estimate for the main study. Check that
the native prompts are understood (e.g. the Rust candidates use the
`blade_register!` macro and `seed()` correctly). Ask me before starting the
main study, and mention anything in the prompts or feedback that looks
worth changing.

## Step 3: main study (Phase 6)

`examples/configs/multilang_bbob.yml` as is (or as agreed after the pilot):
LLaMEA and RandomSearch x {BBOB, SBOX-COST} x {Python, C++, Rust, Go} x 5
runs, budget 100. Use `iohblade run --extend` / resume if it is
interrupted. Keep the results out of git unless I ask.

## Step 4: analysis tooling (Phase 5), then the statistics

Build these as reusable code in `iohblade` (with unit tests, using small
logs rather than LLM calls), and run them on the study's results:

1. Code metrics for all four languages with `lizard` (lines of code,
   cyclomatic complexity, number of functions), next to the existing
   Python-AST metrics.
2. A failure category per candidate (valid, compile error, runtime crash or
   panic, timeout, budget misuse), from the evaluation feedback, and repair
   success: how often the child of a candidate that failed to compile is
   valid, compared with Python tracebacks.
3. Tokens, compile time and CPU / wall-clock time per candidate and per run,
   by language: tables and plots, including AOCC against CPU time.
4. Algorithm-family labels (CMA-ES-like, DE, PSO, local search, hybrid,
   ...) for the best algorithms, assigned by the LLM and checked by hand on
   a sample that I review.

Then the statistics for RQ1-RQ4 in the issue: convergence and final AOCC
per language (`compare_auc`, Cliff's delta, bootstrap confidence
intervals), validity and repair (RQ2), cost (RQ3) and algorithm design
(RQ4). Write the results up as a short report with the figures.

## Rules

- Follow `CLAUDE.md` (uv, isort + black, tests for changed modules, docs
  for public API changes). Never make real LLM calls in tests.
- Tick the items in issue #279 as you finish them, with links to commits
  or pull requests.
- Ask me before long or costly runs, before changing the study design, and
  before merging anything.
