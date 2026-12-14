# Pre-registration: Bragg with a fixed prompt

Registered 2026-12-04, before any run of the campaigns below. The commit
that adds this file is the registration timestamp.

## Motivation

On the Bragg problem, 40% of the generated algorithms failed in the loop
(MA-BBOB: 17%), and 65-73% of the unsteered initial algorithms. About half
of the initial failures came from the interface, not from the
optimisation: `func.bounds` passed to scipy as a list of pairs, per-layer
operations with the array bounds, `func` used outside `__call__`, and
`minimize` used without an import after the prompt's "BFGS" hint
(`experiments/mi/review/`, analysis of 2026-12-04). The prompt also
described a 20-layer case that is not run. With the initial population
mostly broken and 6 seeds, the earlier Bragg loop results (every steered
configuration below control) say little about steering.

BLADE PR #271 fixes the prompt: it describes the interface of `func` and
makes the BFGS hint concrete; BLADE main already describes the 10-layer
problem. Problem `bragg2` (`common/transfer_problems.py`,
`TracedPhotonics(prompt="v2")`) uses that prompt verbatim. Evaluation is
unchanged.

## Stage A: single-generation screen (`transfer-bragg2`)

As `transfer-bragg`, with the new prompt: 64 unsteered initial prompts,
32 per condition for the dial at -0.3 and +0.3 (the loop's strength) and a
random direction at 0.3, and refine prompts on 16 working unsteered
initial algorithms (2 samples per condition).

**Decision rule.** Stage B runs if the failure rate of the 64 unsteered
initial algorithms (infrastructure errors excluded) is at most 40%
(`transfer-bragg`, old prompt: 73%). Otherwise the prompt is revised
first and this file is amended before any loop run.

Reported descriptively: failure rates per condition and phase, error
categories, and AOCC of the working algorithms, against `transfer-bragg`.

## Stage B: LLaMEA (`llamea-bragg2`)

Configurations control, adaptive, explore (+0.3), exploit (-0.3) and
fixed025 (unsteered start, then +0.25), as on MA-BBOB. LLaMEA, Qwen3-8B,
4 parents, 12 offspring, refine/new/simplify, budget 100, 12 new seeds
(410-421), everything else as `llamea-dial-bragg`.

**Tests.** Best AOCC after 100 evaluations, each configuration against
control, two-sided paired t-tests over the 12 seeds, Holm-corrected over
the four, with mean differences, 95% bootstrap CIs and seeds won.
Power is low (runs on Bragg were bimodal), so non-significant
differences are reported with their CIs, not as equivalence.

**Descriptive.** Failure rates (initial population and later), the share
of runs that reach the quarter-wave stack (final regret below 0.01),
families written, best-so-far curves.

## What the paper will say

The Bragg loop table is replaced by these runs, with the prompt change
stated. The single-generation results with the old prompt (dial transfer,
probe transfer, pre-screen on Bragg) stay, labelled as using BLADE's
original prompt. The failure analysis is reported as a finding: the
operator's failure rate depends strongly on how the interface is
described.

## Exclusions

None planned. A run that crashes for infrastructure reasons is restarted
with the same seed and logged in `exp05_steering/README.md`.

## Amendment (2026-12-04, before stage A produced results)

A smoke run (`llamea-bragg2-smoke`, 15 initial algorithms, 13 failed) and
the first 9 samples of stage A showed that the model ignores the prompt's
instruction not to pass `func.bounds` to scipy: it still writes
`self.bounds = func.bounds` and `minimize(..., bounds=self.bounds)`. Stage
A was stopped (partial data kept in `data/raw/transfer-bragg2-promptonly-aborted`,
not analysed) and the fix was extended, also in BLADE PR #271:
`func.bounds` keeps `lb`/`ub` arrays and is also a sequence of
`(lower, upper)` pairs (`PairBounds` here, `blackbox.Bounds` in BLADE), and
the prompt says so. Problem `bragg2` now means this prompt and interface.
Stage A restarts from scratch; design, decision rule and stage B are
unchanged.

## Amendment 2 (2026-12-04, after stage A, before stage B)

Stage A missed the decision rule: 55% of the 64 unsteered initial
algorithms failed (rule: at most 40%; old prompt 73%). The interface
failures the fix targets are gone (bounds misuse 19% -> 0%, `func` out of
scope 16% -> 0%, per-layer operations with array bounds 9% -> 0%); the
remaining failures are general coding errors (largest: `np.random.choice`
on a 2-D population, 16%). Unsteered refine prompts fail 19% (old 55%),
steered initial prompts 50-59% (old 80-88%), and working initial
algorithms score AOCC 0.26 (old 0.12). Decided after seeing these
results: stage B runs as registered, without a further prompt revision.
This is a change of the registered rule after seeing the data.

## Amendment 3 (2026-12-14, after stage B, before the extension runs)

Decided after seeing the 12-seed results (differences against control
-0.06 to -0.09 AOCC, CIs crossing zero): stage B is extended to 50 seeds
per configuration for control, adaptive, explore and exploit, with 38 new
seeds (422-459, campaign `llamea-bragg2-ext`, same code, prompt, model and
settings as `llamea-bragg2`). fixed025 is not extended. The number of
seeds is fixed here and no test is run before all 38 are done.

**Tests.** As in stage B, over the 50 seeds (410-459) pooled: each of
adaptive, explore and exploit against control, two-sided paired t-tests,
Holm-corrected over the three, with mean differences, 95% bootstrap CIs
and seeds won. Additionally, equivalence (TOST) against control with a
margin of +-0.05 AOCC. The 12-seed results stay reported as they are.
