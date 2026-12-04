# Pre-registration: a fixed dial after an unsteered start (MA-BBOB)

Registered 2026-12-04, before any run of the campaign below and after the
confirmation (`PREREG_confirm.md`) and the combination
(`PREREG_combo.md`) were analysed. The commit that adds this file is the
registration timestamp.

## Motivation

In the confirmation, the adaptive dial beat control (+0.075, p = 0.005).
Its success rule moves the strength −0.1 after an offspring that improves
the run's best and +0.025 otherwise, clipped to ±0.3. Improvements are
rare, so the strength sits near its upper bound for most of a run (mean
+0.256). The confirmation therefore cannot tell whether the rule matters,
or whether "no steering of the initial population, then explore" is
enough. A reviewer asked for exactly this control.

## Design

* Campaign `llamea-fixed` (`exp05_steering/exp_config.py`): one
  configuration, `fixed025`: the initial population is not steered (as
  in `adaptive`), every later algorithm is steered with a fixed strength
  of +0.25 along the same direction (`b_exploration_pct_resid@L27`), at
  the same layer and scale. Everything else as `llamea-confirm`: LLaMEA,
  Qwen3-8B, MA-BBOB 5-D, 4 parents, 12 offspring, elitist,
  refine/new/simplify, temperature 0.8, traced, extended sandbox, budget
  200, from scratch.
* Seeds 316–339, paired by seed with the four configurations of
  `llamea-confirm` and with `llamea-combo` (already run; their results
  are fixed and known).
* Run after those campaigns with the same code, model and sandbox. The
  known difference is time (load on the machine); timeout rates are
  reported to check for it.
* Power: with the SD of paired differences in the confirmation (about
  0.13–0.15), 24 seeds give about 32% power for a difference of 0.05 and
  67% for 0.075 (two-sided α = 0.05). A null result of `adaptive` vs
  `fixed025` is therefore *not* evidence that the rule is useless; it is
  reported with its CI.

## Hypotheses and tests

**Primary.** H3: the best AOCC after 200 evaluations differs between
`adaptive` and `fixed025`. Two-sided paired t-test over the 24 seeds,
α = 0.05, with the mean difference, the 95% bootstrap CI (10,000
resamples over seeds) and the number of seeds won.

**Secondary.** `fixed025` vs `control`, one-sided paired t-test
(fixed025 > control), α = 0.05.

**Descriptive (no test decides a claim).** The same comparisons at 100
evaluations and on the area under the best-so-far curve; `fixed025` vs
`temp11` and vs `adaptive_prompt`; failure rate (and the share of
timeouts), families written, concept diversity, measured exploration.

## What the paper will say

* H3 not rejected, secondary supported: "a fixed strength after an
  unsteered start does as well as the adaptive rule (difference with CI);
  the gain comes from steering towards exploration after the start, not
  from adapting the strength."
* H3 rejected in favour of `adaptive`: the success rule adds to a fixed
  strength.
* H3 rejected in favour of `fixed025`: the rule costs performance.
* Secondary not supported: reported with the estimate, and the adaptive
  result is described as not separable from a fixed strength.

## Exclusions

None planned. A run that crashes for infrastructure reasons is restarted
with the same seed and logged in `exp05_steering/README.md`.
