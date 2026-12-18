# Plan: the temperature-1.1 baseline on BBOB

Written 2026-12-18, before any run of the campaigns below. The commit that
adds this file fixes the design and the tests. Not yet run: it waits for a
free GPU (0, 2 or 3).

## Motivation

On MA-BBOB, the confirmation (`PREREG_confirm.md`) compared the adaptive
dial with two non-mechanistic baselines: the same schedule driving a prompt
sentence, and sampling temperature 1.1 instead of 0.8 (`temp11`). On the
three BBOB functions, the closed loop has the prompt baselines but no
temperature baseline. This campaign adds it, so that the claim "steering is
a third control channel next to prompt and temperature" is tested against
both on every problem where we ran the loop. Bragg is left out: its runs
vary too much for 10 seeds to say anything.

## Design

* Campaigns `llamea-bbob-f20-temp11`, `llamea-bbob-f2-temp11`,
  `llamea-bbob-f9-temp11` (`exp05_steering/exp_config.py`): one
  configuration, `temp11` (temperature 1.1, no steering), as in
  `llamea-confirm`. Everything else as `llamea-bbob-f*`: LLaMEA, Qwen3-8B,
  BBOB 20-D (TracedBBOB, training instances), 4 parents, 12 offspring,
  elitist, refine/new/simplify, budget 100.
* Seeds 500-509, paired by seed with the six configurations of
  `llamea-bbob-f*` (control, explore, exploit, adaptive dial,
  prompt explore, prompt exploit), which are already run and known.
* Code: the MI branch at the commit that adds this file. The driver and
  the BBOB problem code have changed since the `llamea-bbob-f*` runs
  (2026-11-15) only by additions that the control arm does not use (new
  arm options, a model check); the BBOB problem class is unchanged.
* Smoke run first: `llamea-bbob-temp11-smoke` (seed 995, budget 6).

## Tests

**Primary.** Per function, `temp11` against control on the best AOCC after
100 evaluations, paired by seed (n = 10): mean difference with 95%
bootstrap CI, seeds won, exact two-sided sign-flip test, Holm-corrected
over the three functions.

**Descriptive.** `temp11` against the explore and adaptive dials and the
prompt explore configuration (same statistics, no correction); failure
rate, number of families, concept diversity and the share of DE algorithms
per configuration (from `06_llamea_analyze.py` / `07_paired.py`); the
equivalence bound (largest |difference| inside the 90% CI) against
control. The three comparisons are added to the multiple-comparisons table
of the paper (`16_review_stats.py`), which then has 35 rows.

## What the paper will say

Whatever the outcome: the BBOB table and the multiple-comparisons table
get a `temperature 1.1` row, and the text states whether a higher
temperature matches, beats or falls short of the dials on each function,
and whether it keeps DE on f2 (where the exploit dial and both prompt
configurations lose it).

## Exclusions

None planned. A run that crashes for infrastructure reasons is restarted
with the same seed and noted in `exp05_steering/README.md`.

## Cost

30 runs of Qwen3-8B (about 17 GB of GPU memory per shard), budget 100.
Earlier BBOB runs took 21-25 h. Run as three shards (one per function, 10
runs each) on one GPU:

    JOBS="llamea-bbob-f20-temp11:1 llamea-bbob-f2-temp11:1 llamea-bbob-f9-temp11:1" \
      setsid nohup bash experiments/mi/exp05_steering/scripts/run_confirm.sh "<gpu>" \
      > $MI_CACHE/logs/exp05_bbob-temp11.log 2>&1 &

Expected: about one day on one GPU.
