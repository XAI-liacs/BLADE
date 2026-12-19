# Plan: the closed loop on MA-BBOB with Qwen3-14B

Written 2026-12-18, before any run of the campaign below. The commit that
adds this file fixes the design and the tests. Not yet run: it waits for
free GPUs (0, 2 and 3).

## Motivation

The single-generation dial partly replicates on Qwen3-14B
(`dial-qwen3-14b`, L30: +0.2 and +0.4 raise the exploration of the
generated code by 12 and 14 points, -0.4 raises failures by 22 points), and the reading and listening results
replicate on Qwen3-14B and Gemma-3-12B. The closed-loop results are
Qwen3-8B only. This campaign repeats the two closed-loop claims of the
paper's abstract on a second model: on MA-BBOB, the exploit dial narrows
the design space and lowers performance (8B: -0.19 AOCC at 200
evaluations), and exploring after an unsteered start improves it (8B:
fixed +0.25 vs control +0.065, CI +0.005 to +0.126, 24 seeds).

Qwen3-14B rather than Gemma-3-12B: its contrastive directions are already
computed (`data/processed/corpus-qwen3-14b`) and its dial screen is done;
Gemma has neither.

## Design

* Campaign `llamea-q14b-mabbob200` (`exp05_steering/exp_config.py`),
  run with `EXP05_MODEL=qwen3-14b` (the driver refuses otherwise). Three
  configurations: `control`; `exploit` (strength -0.3, as `exploit` on 8B); `fixed025` (initial population unsteered, then
  +0.25, as `llamea-fixed`). Direction `b_exploration_pct_resid@L30`
  (the relative depth of 8B's L27), strengths in units of its residual
  norm (456), as on 8B.
* Everything else as `llamea-confirm`: LLaMEA, MA-BBOB 5-D, 4 parents, 12
  offspring, elitist, refine/new/simplify, temperature 0.8, traced,
  extended sandbox, budget 200, from scratch.
* Seeds 600-623 (24, as `llamea-fixed`, the 8B run behind the fixed +0.25
  claim), new. (A first version of this plan, commit 5fdfe9e, had 16 seeds;
  raised to 24 for power before any run, see Power.)
* Smoke run first: `llamea-q14b-smoke` (seed 995, budget 16), to check
  that steering is applied at L30 and to measure memory and speed.

## Tests

**Primary.** Best AOCC after 200 evaluations, paired by seed (n = 24):
`exploit` vs control and `fixed025` vs control, two-sided paired t-tests,
Holm-corrected over the two, with mean differences, 95% bootstrap CIs and
seeds won.

**Power.** The 8B exploit effect (-0.19) is large and 24 seeds detect it
with high power. The 8B fixed +0.25 effect (+0.065, SD of the paired
differences about 0.15) is small: at alpha 0.05, 24 seeds give about 53%
power (16 seeds would give about 37%), so a non-significant `fixed025`
result is reported with its CI, not as a failure to replicate.

**Descriptive.** Best AOCC at 100 evaluations; area under the best-so-far
curve; failure rate; number of families, concept diversity and DE share
(`06_llamea_analyze.py`, `07_paired.py`); the comparison with the 8B
effects (difference of the 14B and 8B paired differences, unpaired,
with a bootstrap CI).

## What the paper will say

Whatever the outcome: a short paragraph and a table in the appendix
("Closed loop on Qwen3-14B"), and one sentence in the steering section
stating whether the two in-loop effects replicate on a second model.

## Exclusions

None planned. A run that crashes for infrastructure reasons is restarted
with the same seed and noted in `exp05_steering/README.md`.

## Cost

72 runs of Qwen3-14B at budget 200. One model copy needs about 30 GB plus
the cache, so two shards per 96 GB GPU (`MIN_FREE_MB=45000`). 8B runs at
budget 200 with 6 runs per shard took about 17 h; 14B generates more
slowly, so expect 25-35 h per run (the smoke run gives a better number).
As 12 shards of 6 runs (2 seeds x 3 configurations), six at a time on
GPUs 0, 2 and 3, that is two rounds, about 3-4 days:

    EXP05_MODEL=qwen3-14b MIN_FREE_MB=45000 JOBS="llamea-q14b-mabbob200:12" \
      setsid nohup bash experiments/mi/exp05_steering/scripts/run_confirm.sh "0 2 3" \
      > $MI_CACHE/logs/exp05_q14b.log 2>&1 &
