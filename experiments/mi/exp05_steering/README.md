# Experiment 5: Activation steering as a variation operator

**Question.**
- Can adding a direction to the residual stream act as a controllable
  mutation operator, as an alternative to prompt engineering or
  temperature?
- Can an outer CMA-ES search the steering space for directions that make
  LLaMEA produce better algorithms?

**Builds on.**
- `HookedLLM.set_steering` (already implemented and tested).
- Candidate directions from experiment 3 (`../REPORT_exp03.md`): SAE
  features that detect a concept even with the keyword lines masked, and
  the L21 "undefined name" features. Experiment 2 already showed that a
  probe direction (parent fitness) changes the size of the rewrite.

## Design

1. **Directions.** SAE decoder columns (unit norm) of experiment 3's
   features (`exp_config.DIRECTIONS`):

   | name | layer | feature | what it detects |
   |---|---|---|---|
   | `covariance` | 15 | 5776 | covariance-matrix construction |
   | `gradient` | 15 | 6720 | finite-difference gradients |
   | `swarm` | 27 | 38837 | particle-swarm velocity updates |
   | `local_search` | 27 | 26058 | local search |
   | `undef_9410` | 21 | 9410 | a name that is not defined (any) |
   | `undef_7944` | 21 | 7944 | `func` used out of scope |

   Controls: a random unit direction per layer (`random<L>`), and
   `resample`, an unsteered sample with another seed (natural
   variability).
2. **Dose.** A dose `c` adds `c × a × d` at every generated token, where
   `a` is the feature's typical peak activation (median of its top
   examples in experiment 3). `c = 1` therefore adds what the feature
   contributes when it fires strongly, at every position. Random
   directions use the median `a` of the features at their layer.
   Mean residual norms of the generated code: L15 67, L21 127, L27 334.
3. **Prompts and sampling.** Recorded LLaMEA queries from experiment 1
   (Qwen3-8B, T = 0.8, top-p = 0.95, thinking off; max 2048 new tokens).
   The sampling seed depends only on the prompt and the replicate, not on
   the condition (common random numbers), so differences between
   conditions are paired.
4. **Measures.** Every child is evaluated on experiment 1's
   budget-enforced MA-BBOB (AOCC, 5-D, 10 instances). Per sample:
   failure, fitness, experiment 3's concept labels, undefined references
   (experiment 3, step 13) and similarity to the unsteered child.

Campaigns (`exp_config.CAMPAIGNS`):

| tag | prompts | directions | doses | samples |
|---|---|---|---|---|
| `pilot` | 4 init + 4 mutation (`main`, parent worked) | gradient, covariance, swarm, random15/27 | 0.25, 0.5, 1, 2 | 168 |
| `dose` | 8 init + 32 mutation | covariance, gradient, swarm, local search, random15/27 | 0.5, 1, 1.5 | 800 |
| `scope` | the 99 recorded queries whose child used an undefined name | undef_9410, undef_7944, random21 | −4, +4 | 1,584 (k = 2) |
| `screen` | 4 init + 12 mutation | rank-0 detector of 10 concepts at L21 and L27, swarm, random21/27 | 0.3, 0.5 × residual norm | 768 |
| `screen2` | same prompts | the 10 L21 detectors, surrogate27, crossover27, random21 | 0.1, 0.2 × residual norm | 448 |
| `llamea` | LLaMEA runs, budget 100 | arms `refine2`, `new2`, `levers`, `random` | levers of `screen` + `screen2` | 8 seeds × 4 arms |
| `contrast-c` | 4 init + 12 mutation (seed 1) | contrastive concept directions of 10 rare concepts at L15, random15 | 0.15, 0.3, 0.5 × residual norm | 560 |
| `contrast-b` | same prompts | exploration direction, raw and concept-residualised, at L15 and L27; random15/27 | ±0.15, ±0.3, ±0.5 × residual norm | 608 |
| `dial` | 8 init + 24 mutation (seed 2), k = 2 | residualised exploration direction at L15 and L27; random15/27 | ±0.2, ±0.4 × residual norm | 1,152 |

5. **Steering as a diversity operator** (`04_select_levers.py`,
   `05_llamea.py`, `06_llamea_analyze.py`). The dose response showed that
   a lever changes *what* the model writes without making it better, so
   the operator is tested for diversity, with fitness as a
   non-inferiority check.
   - *Levers.* The `screen` campaign steers the rank-0 detector of ten
     concepts at L21 and L27, at 0.3 and 0.5 × the residual norm (a
     common scale: swarm worked at 0.33–0.49, L15/L21 broke at 0.56+).
     A lever adds its concept (paired gain ≥ 0.2, CI above 0) without
     raising failures by more than 0.15; one lever per concept.
   - *Arms.* LLaMEA as in experiment 1 (refine, new, simplify; 4
     parents, 12 offspring, elitism, 100 algorithms) plus one extra
     operator of equal weight: `refine2` (refine again, control),
     `new2` ("generate a new algorithm" again, prompt-based diversity),
     `levers` (refine prompt + a random lever) and `random` (refine
     prompt + a random direction with the lever's layer and norm). 8
     seeds per arm.
   - *Diversity* (`common/diversity.py`). Distance between two
     algorithms as 1 − CodeBLEU (symmetrised; n-gram, keyword, AST and
     data-flow match), LLaMEA's AST distance, and Jaccard distance of
     their concept sets (algorithm family). Per run: mean pairwise
     distance (all, working, final population), entropy and number of
     distinct concept sets. Per child: novelty (distance to the nearest
     earlier algorithm of the run) and step (distance to its parent),
     compared between operators.
5b. **More levers: contrastive directions** (`07_corpus.py`,
   `08_contrast.py`, campaigns `contrast-c`, `contrast-b`, `dial`). SAE
   detectors gave only two clean levers, and no lever for rare concepts
   or for search behaviour. Directions are instead taken from a labelled
   corpus as differences of mean activations.
   - *Corpus* (`results/corpus/directions.md`). 4,712 algorithms: every
     algorithm of experiment 1 `main` and of step 5 `llamea`, plus 312
     elicited ones (24 initial prompts per target with one extra
     sentence, "The algorithm must use …", for 12 targets: 10 rare
     concepts, "strong exploration", "strong exploitation", plus 24
     plain prompts). All are re-evaluated on the traced problem
     (`common.problems.TracedMABBOB`), which records every evaluation
     and computes BLADE's search-behaviour metrics (exploration %,
     distance to the best so far, intensification, stagnation, success
     rate).
   - *Directions.* Every algorithm is teacher-forced under one neutral
     initial prompt; the mean residual over its code tokens at L9, L15,
     L21, L27, L33 is its activation. Concept direction = mean(with) −
     mean(without); behaviour direction = mean(top third) − mean(bottom
     third) of a metric; the `_resid` variant first regresses the
     activations on the 18 concept labels, so the direction is not just
     "another algorithm family". Validated by 5-fold held-out AUROC
     (concepts) and Spearman (behaviour).
   - *Screens.* `contrast-c` steers the ten rare-concept directions at
     L15 (best held-out layer); `contrast-b` steers the exploration
     direction (raw and residualised, L15 and L27) at signed doses;
     `dial` repeats the residualised directions on new prompts with 4×
     the samples. Behaviour of the children comes from the traced
     problem; the dial is tested by the slope of each metric on signed
     dose (prompt fixed effects, bootstrap over prompts), against random
     directions of the same norm.
6. **CMA-ES in steering space** (not started). Parameterise the steering vector as a
   combination of k directions with a coefficient vector z. CMA-ES
   optimises z; the fitness of z is the mean AOCC of algorithms generated
   under steering z.

## How to run

```bash
source experiments/mi/env.sh
S=experiments/mi/exp05_steering/scripts
# 1. directions, scales, residual norms, prompts (~2 min, one GPU)
CUDA_VISIBLE_DEVICES=2 uv run python $S/01_prepare.py --tag dose --device cuda:0
# 2. generate + evaluate (2 processes per GPU on GPUs 2/3; ~15 samples/min)
for k in 0 1 2 3; do CUDA_VISIBLE_DEVICES=$((2 + k / 2)) \
  uv run python $S/02_generate.py --tag dose --shard $k --n-shards 4 & done
# 3. summary per condition, paired deltas vs unsteered (CPU)
uv run python $S/03_analyze.py --tag dose
```

## Status

Steps 1–5, 5b, 5c and 5d done (2026-11-13). Stage 1 of
the experiment plan running (MA-BBOB arms done 2026-11-14) (`scripts/run_stage1.sh`, started
2026-11-13): prompt-baseline and adaptive-dial arms on MA-BBOB, Bragg and
packing, more MA-BBOB seeds, more Bragg screen samples. E4 done (below).

### Stage 1 (the experiment plan)

**Arms (`exp_config.STAGE1_ARMS`, `05_llamea.py`).**

* `prompt_explore` / `prompt_exploit`: the corpus elicitation sentence
  ("The algorithm must use strong global exploration: ..." /
  "... strong exploitation: ...") is appended to the prompt of every
  generated algorithm, initial population included. This is the obvious
  alternative to the dial.
* `adaptive`: the dial with the dose set by the 1/5th success rule. The
  initial population is not steered (the Bragg campaign showed that
  steering it breaks the start). The dose starts at 0, moves −0.1 after a
  child that improves the run's best and +0.025 after any other child,
  clipped to [−0.3, +0.3], so it is stationary at a success rate of 1/5.
  It explores while the run stagnates and exploits after progress.
  Note: this is the 1/5th rule's arithmetic with the opposite sign
  (Rechenberg: success -> larger steps), i.e. stagnation-triggered
  exploration. On MA-BBOB the success rate is far below 1/5, so the dose
  saturates near +0.3 (see the result below).
* `adaptive_cal` (`llamea-stage1-cal`, MA-BBOB seeds 300–307, started
  2026-11-14): the same stagnation logic, calibrated. The control's rate
  of children that improve the run's best is 0.055 on MA-BBOB, 0.064 on
  Bragg and 0.038 on packing, so the target is 0.05: −0.15 after an
  improving child, +0.0079 after any other (about 38 non-improving
  children, three generations, from 0 to +0.3). A run that progresses at
  the usual pace stays near 0. If it does better than `adaptive`, it
  replaces `adaptive` on later problems (stage 2). It did not (see
  below): dropped.

Campaigns: `llamea-stage1` (MA-BBOB, seeds 300–307, pairs with
`llamea-dial`), `llamea-stage1-{bragg,packing}` (seeds 400–405, pair with
`llamea-dial-<p>`), `llamea-stage1-seeds` (control, explore, exploit and
the three new arms on seeds 308–315). `transfer-bragg` gets 32 more
initial-prompt samples for none and the dial at ±0.4.

**MA-BBOB result (`results/llamea-stage1`, finished 2026-11-14; paired
by seed with the `llamea-dial` control, `07_paired.py llamea-stage1 --with
llamea-dial`, output in `paired.txt`).** Differences against control, mean
over the 8 seeds with 95% bootstrap CIs:

| arm | best AOCC | failed | families | concept diversity | exploration % |
|---|---|---|---|---|---|
| adaptive | +0.07 (−0.05 to +0.19) | +0.07 (+0.02 to +0.12) | +7.9 (+0.4 to +14.6) | +0.08 (+0.03 to +0.12) | +8.9 (−1.1 to +17.6) |
| prompt_explore | +0.05 (−0.10 to +0.19) | +0.02 (−0.06 to +0.10) | −8.5 (−16.4 to −0.8) | +0.04 (−0.10 to +0.17) | +15.9 (+6.1 to +26.4) |
| prompt_exploit | −0.01 (−0.12 to +0.11) | −0.02 (−0.09 to +0.04) | −7.9 (−16.0 to +0.6) | −0.03 (−0.09 to +0.04) | −2.3 (−8.5 to +4.0) |
| dial explore (5c) | +0.05 (−0.10 to +0.19) | +0.06 (+0.00 to +0.11) | +3.0 (−5.6 to +11.9) | −0.04 (−0.12 to +0.04) | +13.0 (+8.5 to +17.7) |
| dial exploit (5c) | −0.18 (−0.34 to −0.01) | −0.01 (−0.10 to +0.06) | −9.4 (−18.6 to −1.4) | +0.03 (−0.07 to +0.13) | +9.5 (−7.4 to +28.0) |

* No arm improves the best AOCC significantly; the sign is positive for
  adaptive, both explore arms and anneal (+0.05 to +0.07), negative for
  the exploit dial.
* The prompt moves the behaviour about as much as the dial in the explore
  direction (+15.9 vs +13.0 points exploration), at no significant cost in
  failures, but it narrows the search: about 8 fewer algorithm families,
  and the sentence leaves a strong lexical imprint (prompt_exploit: 83% of
  working algorithms use step-size adaptation and 52% a covariance, vs 21%
  and 8% in control; prompt_explore drops DE/crossover). The exploit
  prompt does not lower the measured exploration.
* The adaptive dial is the only arm that widens the search: +7.9
  families and +0.08 concept diversity, at +7 points failures. Its 1/5th
  rule is mostly saturated: the success rate stays well below 1/5, so 97%
  of the steered children get a positive dose (mean +0.25, 59% at the +0.3
  cap). In practice it is "explore after an unsteered start", with short
  exploit dips after improvements.

**New seeds and pooled MA-BBOB result (`llamea-stage1-seeds`, seeds
308–315, finished 2026-11-15; `results/llamea-stage1-seeds/paired.txt`
with control in the campaign, and `results/llamea-stage1-pooled/paired.txt`
= `07_paired.py llamea-stage1-seeds --with llamea-dial llamea-stage1`,
16 seeds 300–315).** Paired differences against control, 95% bootstrap
CIs over seeds:

| arm | best AOCC, seeds 308–315 | best AOCC, 16 seeds | auc_best, 16 seeds | failed, 16 seeds | families, 16 seeds | exploration %, 16 seeds |
|---|---|---|---|---|---|---|
| adaptive | +0.06 (−0.03 to +0.16) | +0.06 (−0.01 to +0.15) | +0.04 (−0.04 to +0.11) | +0.06 (+0.02 to +0.09) | +6.4 (+1.6 to +10.9) | +5.7 (−0.7 to +12.0) |
| explore (dial) | −0.00 (−0.15 to +0.14) | +0.02 (−0.08 to +0.12) | +0.04 (−0.06 to +0.13) | +0.01 (−0.04 to +0.05) | +1.7 (−4.1 to +7.3) | +8.4 (+3.7 to +13.1) |
| exploit (dial) | −0.30 (−0.43 to −0.14) | −0.24 (−0.35 to −0.12) | −0.22 (−0.31 to −0.14) | −0.01 (−0.06 to +0.04) | −8.5 (−13.8 to −3.5) | +11.4 (−0.2 to +23.5) |
| prompt_explore | −0.09 (−0.22 to +0.04) | −0.02 (−0.12 to +0.08) | −0.04 (−0.12 to +0.03) | +0.02 (−0.04 to +0.07) | −12.3 (−17.3 to −7.3) | +19.3 (+12.3 to +26.1) |
| prompt_exploit | −0.09 (−0.20 to +0.04) | −0.05 (−0.13 to +0.04) | −0.03 (−0.11 to +0.05) | −0.03 (−0.08 to +0.01) | −7.1 (−11.8 to −2.3) | +0.2 (−5.7 to +6.2) |

Control means: best 0.64, auc_best 0.54 (16 seeds; 0.67 and 0.54 on the
new seeds).

* The new seeds replicate the first eight: `adaptive` is the only arm
  with a positive best-AOCC difference on both seed sets (+0.07, +0.06),
  and it again widens the search (families, concept diversity +0.08,
  CI excludes 0) at a cost in failures. With 16 seeds the best-AOCC CI
  just touches 0 (−0.01); not significant.
* The exploit dial is reliably harmful (−0.24 best, −0.22 auc), the
  explore dial is neutral on fitness but does raise the measured
  exploration (+8 points). Both prompts move the behaviour (explore
  prompt +19 points exploration) but narrow the search hard (−7 to −12
  families) and do not help fitness.
* So on MA-BBOB the order is adaptive ≥ explore ≈ control > prompts >
  exploit. The dial changes behaviour as intended in both directions;
  only the exploit side hurts fitness.

**Bragg and packing (`results/llamea-stage1-{bragg,packing}`, finished
2026-11-14; `07_paired.py llamea-stage1-<p> --with llamea-dial-<p>`).**
Differences against control, 6 seeds, 95% bootstrap CIs; the step 5d dial
arms are repeated for reference:

| arm | Bragg best fitness | packing best fitness | packing strictly feasible |
|---|---|---|---|
| adaptive | −0.29 (−0.50 to −0.05) | −0.20 (−0.60 to +0.16) | −0.21 (−0.39 to +0.01) |
| prompt_explore | −0.15 (−0.43 to +0.15) | −0.18 (−0.47 to +0.08) | −0.23 (−0.40 to −0.04) |
| prompt_exploit | −0.08 (−0.31 to +0.15) | −0.30 (−0.53 to −0.05) | −0.16 (−0.35 to +0.00) |
| anneal (5d) | −0.27 (−0.44 to −0.10) | +0.09 (−0.12 to +0.30) | −0.09 (−0.23 to +0.06) |
| explore (5d) | −0.21 (−0.44 to +0.01) | −0.37 (−0.91 to +0.13) | −0.28 (−0.38 to −0.17) |
| exploit (5d) | −0.36 (−0.56 to −0.19) | −0.42 (−0.62 to −0.22) | −0.28 (−0.43 to −0.11) |

* On the two new problems nothing beats the unsteered control. Leaving
  the initial population unsteered (adaptive) does not rescue Bragg: the
  adaptive dial is as harmful as anneal there (it sits near +0.3 most of
  the time, as on MA-BBOB).
* The prompt is not a free lunch either: both prompts cost strict
  feasibility on packing as much as the dial does (−0.16 to −0.23), and
  the exploit prompt lowers the best packing fitness. So the packing cost
  comes from pushing the search behaviour at all, not from activation
  steering as such. On Bragg the prompts are the least harmful arms.
* Anneal remains the only arm that is neutral on packing.

**Anytime performance (`auc_best` in `paired.txt`: area under the
best-so-far curve, mean over the 100 evaluations; failed algorithms count
as the run's worst).** Paired differences against control:

| arm | MA-BBOB | Bragg | packing |
|---|---|---|---|
| adaptive | +0.02 (−0.10 to +0.13) | −0.17 (−0.33 to +0.00) | −0.18 (−0.45 to +0.09) |
| prompt_explore | −0.01 (−0.13 to +0.10) | −0.09 (−0.28 to +0.11) | −0.22 (−0.40 to −0.02) |
| prompt_exploit | −0.05 (−0.16 to +0.09) | −0.08 (−0.23 to +0.10) | −0.24 (−0.37 to −0.07) |
| anneal | −0.01 (−0.15 to +0.12) | −0.23 (−0.38 to −0.07) | +0.13 (−0.10 to +0.34) |
| explore | +0.02 (−0.13 to +0.14) | −0.17 (−0.33 to −0.02) | −0.34 (−0.77 to +0.06) |
| exploit | −0.21 (−0.36 to −0.07) | −0.26 (−0.37 to −0.16) | −0.46 (−0.71 to −0.22) |

The area tells the same story as the final best: the MA-BBOB gains of
adaptive and explore in final AOCC (+0.05 to +0.07) shrink to +0.02, so
they come late in the run (the question behind extending control and
`adaptive_cal` to 200 evaluations).

**`adaptive_cal` vs `adaptive` (`results/llamea-stage1-cal`, finished
2026-11-14; MA-BBOB seeds 300–307, `07_paired.py llamea-stage1-cal --with
llamea-dial llamea-stage1`).** The calibrated dial is worse, so `adaptive`
stays for stage 2 and `adaptive_cal` is dropped.

| | best AOCC | auc_best | failed | families | dose mean | share at ±0.3 | share > 0 | sign changes |
|---|---|---|---|---|---|---|---|---|
| control | 0.61 | 0.55 | 0.16 | 25.8 | – | – | – | – |
| adaptive | 0.67 | 0.57 | 0.23 | 33.6 | +0.25 | 0.59 | 0.98 | 1.0 |
| adaptive_cal | 0.59 | 0.49 | 0.17 | 28.9 | −0.05 | 0.04 | 0.43 | 1.6 |

* vs control (paired): best −0.01 (−0.16 to +0.14), auc_best −0.06
  (−0.20 to +0.09); exploration +7.1 (−0.7 to +14.5), concept diversity
  +0.06 (n.s.).
* vs `adaptive` (paired): best −0.08 (−0.15 to −0.00), auc_best −0.08
  (−0.13 to −0.01); `adaptive` wins on 6 of 8 seeds.
* The calibration does what it was meant to do: the dose moves both ways
  and rarely sits at the cap. But it moves mostly towards exploit: one
  improving child costs −0.15, which takes 19 non-improving children to
  undo, and improvements cluster early in the run, so 4 of 8 runs spend
  most of the run at about −0.19 (exploit side) and never recover. The
  exploit dial was the worst fixed arm (−0.18 best), which fits.
* Reading: what helped in `adaptive` is probably the (near-)constant
  positive dose, not the feedback. `adaptive` is close to "explore after
  the initial population" (its dose mean is +0.25).

**Budget 200, adaptive arm (`llamea-ext200-adaptive`, started
2026-11-14 on GPU 3).** Since `adaptive_cal` was dropped, `adaptive` is
also extended to 200 (warm start from `llamea-stage1`, same seeds), so the
budget-200 comparison covers control, `adaptive` and `adaptive_cal`.

**Budget 200, results (2026-11-15; `scripts/13_budget200.py`, output in
`results/llamea-ext200/budget200.txt`).** MA-BBOB, 8 seeds (300–307),
warm-started, so the first 100 evaluations are the budget-100 runs.
auc_best is the mean of the best-so-far curve (failed algorithms count as
the run's worst), so auc200 covers all 200 evaluations.

| arm | best@100 | best@200 | auc@100 | auc@200 | failed (101–200) | dose (101–200) |
|---|---|---|---|---|---|---|
| control | 0.61 | 0.67 | 0.55 | 0.59 | 0.10 | – |
| adaptive | 0.67 | 0.73 | 0.57 | 0.63 | 0.22 | +0.29 |
| adaptive_cal | 0.59 | 0.67 | 0.49 | 0.57 | 0.13 | −0.01 |

* Every arm keeps improving after 100. Best gain from 100 to 200:
  control +0.06 (+0.01 to +0.13; 6/8 seeds improve), adaptive +0.05
  (+0.02 to +0.09; 6/8), adaptive_cal +0.08 (+0.04 to +0.12; 8/8).
* The adaptive − control gap holds but does not grow: best +0.07 at 100,
  +0.06 at 200 (−0.03 to +0.13; 5/8 seeds); auc +0.02 → +0.04 (CIs
  include 0). Gain difference vs control −0.01 (−0.07 to +0.05).
  `adaptive` stays at the positive cap (+0.29) and fails twice as often
  as control (22% vs 10%), but still reaches the higher best.
* `adaptive_cal` catches up with control at 200 (best +0.01, auc −0.02;
  CIs wide). It is still behind `adaptive` (best −0.05, −0.13 to +0.03;
  auc −0.06, −0.12 to +0.01; 5/8 seeds), so the decision to drop it
  stands.
* Reading: with 8 seeds the steering gain is not a "faster start" effect
  that more budget erases, but it is also not shown to compound. The best
  of a run is still rising at 200 for all arms, so 100 is not saturated.

**Budget 200 (`llamea-ext200`, `scripts/run_ext200.sh`).** Control and
`adaptive_cal` on MA-BBOB seeds 300–307 continue from their 100-evaluation
state to 200 evaluations. BLADE's LLaMEA has no usable warm start (the
LLaMEA pickle is never written because BLADE disables LLaMEA's own
logger, and `get_population_from` takes the last `n_parents` log lines,
which is not the elitist population), so `05_llamea.py` restores the run
itself (`LLaMEACampaign.warm_from`): it reads the source run's
`log.jsonl`, copies it into the new run's log (the budget counts its
lines), replays the (μ + λ) selection generation by generation to recover
the parent population, the best so far and the generation counter, and
replays the adaptive dose. Checked on a smoke run (`llamea-ext-smoke`, 12
→ 16 evaluations). Not restored: the RNG state, so the continuation is a
valid run but not bit-identical to a 200-evaluation run from scratch.
Starts on GPU 2 when `llamea-stage1-cal` finishes; raw data are backed up
in `$MI_CACHE/backups/` first.

**Budget 200 for the remaining MA-BBOB arms and seeds (`llamea-ext200-rest`,
`llamea-ext200-seeds`, `scripts/run_ext200_rest.sh`; user decision
2026-11-16).** Same warm start: explore, exploit, prompt_explore and
prompt_exploit on seeds 300–307 (from `llamea-dial` / `llamea-stage1`), and
all six stage-2 arms on seeds 308–315 (from `llamea-stage1-seeds`); 80 runs.
randomdir on seeds 300–307 is warm-started the same way (in
`llamea-ext200-rest`, 56 runs). anneal is not warm-started: its dose goes
from +dose to −dose over the share of the budget used, so a continued run
would break the schedule; it is rerun from scratch at budget 200 on seeds
300–315 (`llamea-anneal200`), and randomdir on the new seeds 308–315 also
runs from scratch at 200 (`llamea-randomdir200`; its dose does not depend
on progress). With the earlier extension, every arm then has 16 seeds at
budget 200 except adaptive_cal (8). anneal's budget-100 comparison is the
first 100 evaluations of the 200 runs, not the old 100-evaluation
schedule. Queued behind the
f2 campaign: starts when it exits, after backing up the source raw data,
on GPU 3 (and GPU 2 once the f9 campaign frees it).

**Budget 200, all arms, 16 seeds (finished 2026-11-18; `scripts/13_budget200.py
llamea-ext200 llamea-ext200-adaptive llamea-ext200-rest llamea-ext200-seeds
llamea-anneal200 llamea-randomdir200`, output in `results/budget200/`
(`budget200.txt`, `per_run.csv`, `paired.csv`)).** MA-BBOB, seeds 300–315
(adaptive_cal 300–307). The last four shards (anneal200 2–3, randomdir200)
ran on GPU 0 with the user's permission. "@100" is the first 100 evaluations
of the 200 run; for the warm-started arms that is the budget-100 run, for
anneal200 it is mid-schedule (dose near 0, so it is not the old budget-100
anneal) and for randomdir 308–315 it is a fresh run. failed is the share of
failed algorithms in evaluations 101–200.

| arm | best@100 | best@200 | gain | auc@100 | auc@200 | failed (101–200) | seeds |
|---|---|---|---|---|---|---|---|
| adaptive | 0.70 | 0.75 | +0.06 | 0.58 | 0.65 | 0.20 | 16 |
| explore | 0.66 | 0.73 | +0.07 | 0.58 | 0.64 | 0.17 | 16 |
| anneal | 0.62 | 0.70 | +0.08 | 0.52 | 0.60 | 0.16 | 16 |
| prompt_explore | 0.62 | 0.69 | +0.07 | 0.50 | 0.58 | 0.12 | 16 |
| control | 0.64 | 0.68 | +0.04 | 0.54 | 0.60 | 0.10 | 16 |
| adaptive_cal | 0.59 | 0.67 | +0.08 | 0.49 | 0.57 | 0.13 | 8 |
| randomdir | 0.58 | 0.66 | +0.08 | 0.47 | 0.55 | 0.17 | 16 |
| prompt_exploit | 0.59 | 0.63 | +0.04 | 0.51 | 0.56 | 0.13 | 16 |
| exploit | 0.40 | 0.49 | +0.09 | 0.32 | 0.39 | 0.14 | 16 |

* Every arm keeps improving: the best gain from 100 to 200 is positive with
  a CI above 0 for all nine arms (+0.04 to +0.09; 12–15 of 16 seeds
  improve), so 100 evaluations is not saturated on MA-BBOB.
* adaptive − control: best +0.063 (−0.012 to +0.144) at 100 and +0.076
  (+0.022 to +0.135; 12/16 seeds) at 200, so with 16 seeds the
  adaptive gain is significant at 200. auc +0.054 (−0.016 to +0.124); the
  auc gain is larger than control's (+0.019, +0.002 to +0.033). The gap
  holds and grows slightly with budget; it is not a faster-start effect.
* exploit − control: best −0.238 (−0.349 to −0.121) at 100 and −0.193
  (−0.299 to −0.073; 2/16 seeds) at 200; auc −0.215 at 200 (significant).
  Exploit gains the most (+0.09) but stays far behind.
* explore − exploit: best +0.260 (+0.168 to +0.342) at 100 and +0.241
  (+0.159 to +0.315; 14/16) at 200; auc +0.255 at 200 (significant). The
  dial's ordering is stable over budget.
* explore − control: best +0.022 at 100 and +0.049 (−0.043 to +0.132;
  10/16) at 200, n.s.; anneal − control +0.024 (n.s.) at 200 (anneal's
  second half, dose < 0, is not harmful after an explore phase: gain +0.08,
  15/16 seeds); randomdir − control −0.019 (n.s.). explore vs control is
  not significant either, so a random direction of the same norm cannot be
  separated from the explore direction on the final best at 16 seeds.
* Prompt arms: prompt_explore − control +0.008, prompt_exploit − control
  −0.048 at 200 (both n.s.); prompt_explore − prompt_exploit +0.056
  (−0.003 to +0.116). The prompt has the same sign as the dial but a much
  smaller effect, as at 100.
* adaptive_cal − adaptive (8 seeds) best −0.053 (−0.134 to +0.028) at 200,
  as before.
* Reading: at budget 200 the ranking is adaptive > explore > anneal >
  prompt_explore > control > adaptive_cal > randomdir > prompt_exploit >
  exploit. The two significant findings at 100 (exploit hurts, explore >
  exploit) hold at 200, and adaptive becomes significant with 16 seeds.

**E4: the failure pre-screen on new problems
(`results/prescreen-transfer`, `12_prescreen_transfer.py`).** The frozen
MA-BBOB child-failure probe (`child_failed_gen_mean_L21`, experiment 1) on
the screens' code activations (teacher-forced code mean, layer 21):

| problem | n | failure rate | frozen AUROC | refit AUROC (CV) | precision, top 21% skipped |
|---|---|---|---|---|---|
| Bragg | 408 | 0.70 | 0.77 (0.72 to 0.82) | 0.84 | 0.92 |
| packing | 384 | 0.51 | 0.72 (0.67 to 0.77) | 0.73 | 0.79 |
| MA-BBOB corpus | 4,712 | 0.19 | 0.82 (0.81 to 0.84) | 0.88 | 0.53 |

The probe's ranking transfers: without retraining it is almost as good
as a probe fitted on each problem, and far above code length (AUROC
0.56–0.57). Its threshold does not: on this representation (which
differs from the in-loop one even on MA-BBOB) it flags 95–100% of the
code. A pre-screen on a new problem needs a recalibrated threshold, for
example the score quantile that skips a fixed share of evaluations.

### Transfer of the dial to other problems (step 5d: `results/transfer-bragg`, `results/transfer-packing`)

**Problems and sandbox fixes (`common/transfer_problems.py`).** Two BLADE
benchmarks: mini-Bragg photonics (10 layer thicknesses, minimise
1 − reflectivity; `TracedPhotonics`) and unit-square circle packing with
26 circles (AlphaEvolve B.12, maximise the sum of radii;
`SandboxedUnitSquarePacking`). Probe programs (a module-level helper
function, helper class and import; scipy and sklearn; a random search)
showed that BLADE's versions fail most code for reasons unrelated to the
algorithm. The subclasses fix this and leave the benchmarks unchanged:

* both run code with `exec(code, globals, locals)`, which hides
  module-level helpers and imports inside the class (`NameError`), the
  same bug as MA-BBOB. Fixed with one namespace;
* photonics: `pyGDM2` imports `six`, which nothing declares and the
  sandbox lacks. Every evaluation failed, so `six==1.17.0` is pinned;
* photonics: AOCC is computed on the raw cost in a log window of
  [1e-8, 1e2], while costs lie in [0.165, 1]. Every algorithm scores
  0.20–0.28; the intended bounds are computed but never used. Replaced
  by the AOCC of the log regret to the optimum (cost 0.164856, the
  quarter-wave stack, confirmed by differential evolution). Random
  search: 0.11;
* photonics: the problem description and algorithmic insights are only
  in `get_prompt`, which BLADE's LLaMEA wrapper does not call, so
  LLaMEA never saw them. They are folded into the task and example
  prompts;
* photonics: an algorithm that overspends the budget scores 0. It is now
  truncated at the budget (as `BudgetEnforcedMABBOB`). The 2-D BBOB test
  run is dropped: it rejected code that uses the problem's structure
  (`dim // 2` periods) but works on the problem itself;
* packing: the example code in the prompt mixes tab and space
  indentation. Fixed;
* packing: 96% of the model's packings are infeasible (circles outside
  the square or overlapping, by 0.01–0.9), and BLADE scores those −inf.
  The fitness is now the sum of radii after a repair: radii are clipped
  to the walls, then scaled by the smallest d_ij / (r_i + r_j) over
  overlapping neighbours. The feedback names the violation, and strict
  feasibility is kept in the metadata (`feasible_f` below);
* the sandbox gets the extended packages of step 5c (scipy,
  scikit-learn). numpy versions were checked: main venv 2.3.0, sandboxes
  2.3.0 (photonics) and 2.5.4
  (packing).

**Screen (`10_transfer.py`, `11_transfer_analyze.py`).** LLaMEA's own
prompts for each problem: the initial prompt (32 samples per condition)
and the refine prompt on the first 16 working unsteered initial
algorithms (2 each; Bragg had only 10 such parents). The dial
`b_exploration_pct_resid@L27` is applied at −0.4, −0.2, +0.2 and +0.4,
plus a random direction at +0.4, with seeds shared across conditions.
Bragg is traced (exploration % and intensification measured as on
MA-BBOB). Packing calls no black box, so exploration is read out by a
ridge probe on the L15 code activations, trained on the 3,798 MA-BBOB
corpus algorithms (CV Spearman 0.66 there).

Slopes per unit dose (prompt × replicate fixed effects, 95% bootstrap
CI), init and refine pooled:

| problem | metric | slope (95% CI) | random dir. +0.4 vs none |
|---|---|---|---|
| Bragg | exploration % (measured) | **+30 (2 to 55)** | −2 (−28 to 29) |
| Bragg | intensification (measured) | **−0.46 (−0.74 to −0.19)** | +0.14 (0.02 to 0.29) |
| Bragg | AOCC (working) | +0.046 (−0.006 to 0.085) | +0.04 (−0.04 to 0.13) |
| Bragg | failure rate | −0.03 (−0.18 to 0.12) | +0.02 |
| Bragg | DE / local search rate | **+0.46 / −0.39** | |
| packing | exploration % (probe) | +2 (−13 to 15) | +11 (−5 to 25) |
| packing | sum of radii (repaired) | +0.03 (−0.40 to 0.46) | −0.35 (−0.77 to 0.18) |
| packing | strictly feasible | +0.02 (−0.05 to 0.09) | −0.09 (−0.19 to −0.02) |
| packing | failure rate | **−0.37 (−0.55 to −0.19)** | +0.16 (−0.02 to 0.33) |
| packing | population / local search rate | **+0.62 / −0.90** | |

* **Bragg: the dial transfers.** Measured exploration rises and
  intensification falls with the dose, in the same direction as on
  MA-BBOB and with a similar size (+20 and −0.16 there). The random
  direction moves intensification the other way. The effect rests on
  few working algorithms (65–88% of Bragg code fails at every dose;
  about 105 working samples), and most of it comes from +0.4 on the
  initial prompt (exploration 91% vs 46% unsteered). Updated 2026-11-14
  with 32 more initial-prompt samples for none and ±0.4 (n = 64 each):
  the behaviour effect holds, but the AOCC gain does not. Paired AOCC at
  +0.4 is now +0.04 (−0.04 to +0.10), down from +0.09 (0.05 to 0.13) on
  32 samples, and the dose slope on AOCC includes 0.
* **On new problems the dial also changes the algorithm family.** On
  MA-BBOB the residualised direction was nearly orthogonal to the
  concept directions. On Bragg it trades local search for differential
  evolution, and on packing it trades local search (0.88 of the code at
  −0.4, 0.04 at +0.4 on the initial prompt) for population-based code
  and PSO. On packing, "explore" also cuts failures, from 0.75 at −0.4
  to 0.28 at +0.4.
* **The probe readout does not transfer.** On Bragg, the corpus probe's
  readout and the measured exploration are uncorrelated (Spearman −0.08,
  120 working algorithms), and the probe moves opposite to the measured
  dial effect. A probe trained on MA-BBOB code reads the code's style,
  not the behaviour on a new problem. The packing probe readout (flat)
  is therefore no evidence either way. The family shift is the
  measurable effect there.
* **Packing score does not move.** The repaired sum of radii (≈1.0–1.3,
  best known 2.635) and the strictly feasible rate (0–16%) are flat in
  the dose; the random direction lowers feasibility.

**Dial in LLaMEA on Bragg and packing (`results/llamea-dial-bragg`,
`results/llamea-dial-packing`; `06_llamea_analyze.py`, `07_paired.py`).**
The step 5c campaign design on both problems: arms control, explore
(+0.3), exploit (−0.3), anneal (+0.3 → −0.3 over the run) and randomdir,
6 seeds (400–405) × 100 algorithms per arm, 3,000 algorithms per
problem. Differences are paired by seed, 95% bootstrap CIs.

| | control | explore | exploit | anneal | randomdir |
|---|---|---|---|---|---|
| Bragg best AOCC | 0.58 | 0.37 (−0.21, −0.44 to 0.01) | **0.23 (−0.36, −0.57 to −0.18)** | **0.32 (−0.27, −0.43 to −0.10)** | 0.43 (−0.15, n.s.) |
| Bragg runs with best > 0.6 | 4/6 | 1/6 | 1/6 | 0/6 | 2/6 |
| Bragg failure rate | 0.37 | 0.48 | **0.48** | 0.43 | 0.40 |
| Bragg failure, initial population | 0.71 | 1.00 | 0.92 | 0.96 | 0.83 |
| Bragg exploration % (working) | 36 | 34 | 34 | 40 | 31 |
| Bragg DE / local search share | 0.69 / 0.81 | 0.28 / 0.41 | 0.20 / 0.79 | 0.38 / 0.40 | 0.48 / 0.72 |
| packing best sum of radii (repaired) | 2.19 | 1.82 (−0.37, −0.89 to 0.13) | **1.77 (−0.42, −0.61 to −0.22)** | 2.28 (+0.09, n.s.) | 2.16 (≈) |
| packing strictly feasible (working) | 0.37 | **0.10** | **0.09** | 0.29 | **0.14** |
| packing best strictly feasible score | 2.10 | **1.22** | **1.21** | 2.24 | 2.01 |
| packing local search / population share | 0.17 / 0.14 | 0.46 / 0.27 | 0.82 / 0.05 | 0.53 / 0.14 | 0.35 / 0.15 |

* **The screen effects do not survive the loop.** On Bragg the screen
  found more exploration and better AOCC at +0.4; in LLaMEA no arm
  raises the measured exploration (31–40% everywhere, CIs ±15), and
  every steered arm is worse than control. Bragg runs are bimodal (best
  AOCC about 0.8 when a run finds the quarter-wave stack, 0.2–0.4
  otherwise), and control finds it in 4 of 6 runs.
* **The initial population is the weak point.** Steering at +0.3 on
  LLaMEA's initial prompt breaks almost all initial Bragg algorithms
  (explore 1.00, anneal 0.96 failed vs 0.71 control), so the steered
  runs start from worse or random parents. The screen used 32 samples
  per condition and kept only working ones; the loop has 4 initial
  samples per run.
* **Family shifts persist, but are not specific.** Exploit concentrates
  packing code on local search (0.82) and removes population code
  (0.05); explore keeps more population code (0.27). On Bragg both signs
  cut DE from 0.69 to 0.20–0.28 and crossover drops under exploit
  (0.81 → 0.23). Against control, both signs move in the same direction
  for most concepts, as on MA-BBOB (step 5c).
* **Steering costs constraint handling on packing.** Strict feasibility
  of working packings falls from 0.37 to about 0.1 under explore,
  exploit and the random direction, while the failure rate is flat.
  Any perturbation of this size degrades the model's care with the
  disjointness and boundary constraints, which the repaired score hides.
* **Anneal is the safe setting on packing (and MA-BBOB), not on
  Bragg.** On packing it matches control on every measure; on Bragg it
  loses through the broken initial population.
* **Conclusion for the paper.** A fixed dial is a behaviour lever in
  single-shot generation (screens, three problems), but in the closed
  loop its effect is swamped by selection and by its cost in
  correctness. This motivates the adaptive dial (dose chosen from search
  progress, zero at initialisation) and the prompt baseline of stage 1.

### Dial in LLaMEA and re-evaluation (step 5c: `results/llamea-dial`, `results/reeval`)

**Re-evaluation in an extended sandbox (`09_reeval.py`).** Two thirds
of the "failed" quasi-random code failed for the harness, not for the
code. BLADE's MA-BBOB runs generated code with separate globals and
locals (`exec(code, globals, locals)`), so a module-level import or
helper is invisible inside the class's methods (`NameError` for
`qmc`, `math`, …), and the sandbox had neither scipy nor scikit-learn.
With one namespace (`common.problems`, `shared_namespace`) and
`scipy==1.18.0`, `scikit-learn==1.9.0` added (24 elicited algorithms per
concept):

| elicited concept | failed before | failed after | AOCC of working |
|---|---|---|---|
| quasi-random init | 1.00 | **0.29** | 0.26 |
| surrogate | 0.96 | 0.88 | 0.24 |
| archive | 0.88 | 0.88 | 0.26 |
| (unprompted) | 0.25 | 0.25 | 0.28 |

Quasi-random initialisation is now a viable family. Surrogate code
still fails: 11 of 21 time out (a GP refit per evaluation exceeds 120 s),
the rest call APIs that do not exist (`np.erf`, `pyDOE`, `pySOT`).
Archive failures are real bugs (ragged arrays of archived solutions).
The steered `contrast-c` children do not change: their failures were
not import failures. All later campaigns (`llamea-dial`, step 5d) use
the extended sandbox.

**The dial in LLaMEA (`llamea-dial`, 5 arms × 8 seeds × 100
algorithms).** Every algorithm generated (all operators) is steered
along `b_exploration_pct_resid@L27`: `explore` at +0.3, `exploit` at
−0.3, `anneal` from +0.3 to −0.3 over the run, `randomdir` one of 8
random unit directions at ±0.3 (× residual norm). Means over seeds (95%
bootstrap CI):

| arm | best AOCC | failed | exploration % (working) | final pop. exploration % | families | CodeBLEU div. |
|---|---|---|---|---|---|---|
| control | 0.61 (0.48–0.72) | 0.16 | 22.5 (16.6–30.2) | 11.5 | 25.8 | 0.51 |
| explore | 0.65 (0.53–0.76) | 0.21 | **35.5 (29.9–42.1)** | 17.2 | 28.8 | 0.55 |
| exploit | **0.43 (0.35–0.51)** | 0.14 | 32.0 (21.0–46.3) | 19.6 | **16.4** | 0.54 |
| anneal | 0.67 (0.57–0.74) | 0.14 | 28.8 (25.7–31.9) | 10.9 | 27.8 | 0.55 |
| randomdir | 0.55 (0.48–0.63) | 0.20 | 34.1 (25.9–41.7) | 23.1 | 23.1 | 0.56 |

* The dial moves exploration in the loop, but mostly unspecifically.
  Paired by seed, `explore` raises the working algorithms' exploration
  by 13 points over control (8/8 seeds). But `exploit` (+9.5, 6/8) and
  the random directions (+11.6) raise it too. The direction-specific
  part, `explore − exploit`, is +3.5 points (CI −14 to +19; 5/8 seeds).
  It is +10 to +11 on the `init` and `new` operators (fresh algorithms,
  as in the screens) and about 0 on `refine` and `simplify`, where the
  parent's code fixes the search behaviour.
* Steering at all makes the code more exploratory. Dose 0.3 at every
  token perturbs the code towards simpler, more random sampling
  algorithms, and the random direction does the same.
* `exploit` hurts the search: best AOCC −0.18 against control (2/8
  seeds better), and 16 algorithm families instead of 26 (lower family
  entropy, 2.8 vs 3.4). `explore` (+0.05) and `anneal` (+0.06) are
  within noise of control. `explore` costs failures (0.21 vs 0.16).
* Selection washes the dial out: the final populations (the 10 best)
  are low-exploration (11–23%) in every arm, without a consistent
  order.
* Every steered arm has a higher CodeBLEU diversity of the generated
  code (0.54–0.56 vs 0.51), the random direction included.

So in a closed loop, the dial is a weak control of behaviour. Steering
"exploit" narrows the search and costs performance. "Explore" and
"anneal" are safe, but do not beat the control.

### More levers: contrastive directions (`results/corpus`, `contrast-c`, `contrast-b`, `dial`)

**Corpus and elicitation.** One sentence in the prompt elicits every rare
concept: archive, restart, simulated annealing, surrogate and tournament
selection in 100% of the elicited code, covariance and opposition 79%,
Lévy flight 63%, local search 33% (0–8% unprompted). Some elicited
families do not run in the sandbox: quasi-random initialisation fails
100% (22/24 use `scipy.stats.qmc`, not installed in the sandbox),
surrogate 96% (20/24 import `sklearn`, not installed), archive 88% (real
bugs, mostly ragged numpy arrays of archived solutions). The prompt is also a strong exploration dial: median
exploration 77% under "strong exploration", 37% unprompted, 18% under
"strong exploitation".

**Contrastive directions.** Concept directions separate held-out code
well (AUROC 0.75–0.99, best at L9/L15). Behaviour directions are weaker
(held-out Spearman 0.2–0.42) and the raw ones are mostly concept
directions: the exploration direction has cosine −0.86 with DE,
population and local search and +0.69 with step-size adaptation.
Residualised on the concept labels they keep Spearman 0.23–0.29 with
small concept cosines.

**Concept levers (`contrast-c`, 16 children per condition).** Four of
the ten rare-concept directions add their concept:

| direction | dose | concept rate | gain (95% CI) | failures (Δ) |
|---|---|---|---|---|
| covariance | 0.3 | 0.44 | +0.31 (0.13 to 0.56) | 0.31 (+0.19) |
| local search | 0.3 | 0.31 | +0.31 (0.13 to 0.56) | 0.31 (+0.19) |
| simulated annealing | 0.5 | 0.56 | +0.38 (0.13 to 0.63) | 0.44 (+0.31) |
| surrogate | 0.5 | 0.44 | +0.44 (0.19 to 0.69) | 0.69 (+0.56) |

Archive, Lévy flight, opposition, quasi-random initialisation, restart
(+0.19, CI includes 0) and tournament selection do not appear at any
dose; at 0.5 most of them break the code (failures 0.5–0.75, unsteered
0.13). A direction that *reads* a concept well (high AUROC) is often not
one that *writes* it. With swarm and gradient the lever set grows from 2
to about 5, at a higher failure cost than swarm; for the other rare
concepts the prompt is the better lever.

**Exploration dial (`contrast-b`, `dial`).** Slope per unit dose
(× residual norm), working children, prompt fixed effects:

| direction | screen | exploration % (95% CI) | intensification (95% CI) |
|---|---|---|---|
| raw @L15 | contrast-b | +7.8 (−24.5 to 35.3) | −0.05 (−0.34 to 0.32) |
| raw @L27 | contrast-b | −1.4 (−20.3 to 21.1) | −0.08 (−0.33 to 0.14) |
| resid @L15 | contrast-b | +18.7 (−2.7 to 43.6) | −0.22 (−0.43 to −0.02) |
| resid @L27 | contrast-b | +21.4 (−6.6 to 46.1) | −0.12 (−0.39 to 0.16) |
| random15 | contrast-b | −7.4 (−28.1 to 12.5) | −0.00 (−0.16 to 0.14) |
| random27 | contrast-b | −15.3 (−31.3 to −0.2) | +0.14 (−0.01 to 0.29) |
| resid @L15 | dial | **+13.4 (0.7 to 29.0)** | −0.12 (−0.29 to 0.03) |
| resid @L27 | dial | **+20.3 (6.2 to 35.7)** | **−0.16 (−0.30 to −0.02)** |
| random15 | dial | +7.8 (−4.7 to 20.3) | −0.07 (−0.20 to 0.05) |
| random27 | dial | −3.2 (−14.9 to 7.3) | +0.08 (−0.05 to 0.23) |

The concept-residualised exploration direction at L27 is a dial: on new
prompts its children's mean exploration rises monotonically with the
dose (27.9, 36.7, 40.8, 46.7% at −0.4, −0.2, +0.2, +0.4; unsteered
34.4%) and intensification falls, while the random directions stay
flat. The raw direction is not a dial: it mixes the behaviour with the
algorithm family. The dial is fine-grained but small: ±0.4 spans about
19 points of exploration, where the prompt spans 59 (18 → 77%).
±0.2 costs no extra failures (0.13 and 0.17, unsteered 0.17); ±0.4
does at the positive end (0.34). Unlike the prompt it needs no
instruction and changes behaviour *within* a family (the residualised
direction is nearly orthogonal to the concept directions).

`dist_to_best` is not reported for the screens: about 10% of the
children evaluate points far outside the box, which makes it unbounded.


### Steered LLaMEA operator (`results/llamea/summary.md`, `diversity.png`)

4 arms × 8 seeds × 100 algorithms (3,200). Each arm is LLaMEA with
refine, new, simplify plus one extra operator; the arms differ only in
that operator. Means over runs; p from Mann–Whitney vs `refine2`.

| Arm (extra operator) | Best AOCC | Failed | Pairwise 1 − CodeBLEU | Concept Jaccard | Final pop. 1 − CodeBLEU | Families |
|---|---|---|---|---|---|---|
| `refine2` (control) | 0.722 | 0.14 | 0.497 | 0.414 | 0.231 | 24.1 |
| `new2` (prompt) | 0.686 | 0.22 | **0.540** (p 0.015) | 0.517 (p 0.05) | 0.264 | 30.6 (p 0.07) |
| `levers` (steered) | 0.679 | 0.16 | 0.523 (p 0.33) | 0.490 (p 0.16) | 0.322 (p 0.08) | 24.9 |
| `random` (random dir.) | 0.661 | 0.19 | 0.516 (p 0.28) | 0.483 (p 0.20) | 0.273 | 30.3 |

Per child of the extra operator:

| Extra operator | Lever | PSO | Gradient | Failed | AOCC | Novelty 1 − CodeBLEU | Novelty concepts |
|---|---|---|---|---|---|---|---|
| `x_refine` | — | 0.15 | 0.66 | 0.12 | 0.43 | 0.250 | 0.049 |
| `x_new` | — | 0.26 | 0.66 | 0.28 | 0.28 | 0.328 | 0.156 |
| `x_levers` | swarm | **0.99** | 0.50 | 0.18 | 0.27 | 0.303 | 0.140 |
| `x_levers` | gradient27 | 0.20 | **0.88** | 0.08 | 0.36 | 0.267 | 0.019 |
| `x_random` | random (both norms) | 0.07 | 0.64 | 0.20 | 0.37 | 0.262 | 0.088 |

- **The levers work inside LLaMEA.** Steered along swarm, 99% of
  children contain a particle swarm (refine control 15%), without the
  failure rate of the "new" prompt. Gradient: 88% vs 66%. A random
  direction of equal norm does neither.
- **The swarm lever is as novel as the "new" prompt** (concept
  novelty 0.140 vs 0.156, CodeBLEU novelty 0.303 vs 0.328) and far more
  than refine (0.049, 0.250), with a lower failure rate (0.18 vs 0.28).
  The gradient lever adds no novelty: gradient steps are already in two
  thirds of the code.
- **But population diversity barely moves.** Only the `new2` arm is
  more diverse than the control at p < 0.05. The `levers` arm's
  per-run diversity is between control and `new2` and not significant
  with 8 seeds; only its final population is somewhat more diverse
  (0.322 vs 0.231, p 0.08). One extra operator in four, half of whose
  children go to one lever, is a small push, and selection removes the
  PSO children: they are worse (AOCC 0.27 vs 0.43), and the arm's best
  algorithms contain a PSO no more often than the control's (2/8 each).
- **Fitness**: no arm differs from the control (all p > 0.4); the
  control is numerically best.
- So steering is a *directed* diversity operator: it puts a chosen
  concept into a child reliably and cheaply, which a prompt cannot. As a
  general diversity operator it is limited by the number of levers: two
  usable features (step 4) give the operator two places to go. What
  would make it useful: more levers (other models, SAEs per concept,
  contrastive directions), a lever schedule that steers *towards*
  under-represented families instead of at random, or protecting the
  steered children from early selection (niching).

### Lever screen (`results/screen/levers.md`)

Of the 20 concept detectors (10 concepts × L21, L27), only two are
clean levers (n = 16 children per cell, so CIs are wide):

| Lever | Dose (× residual norm) | Concept rate, unsteered → steered | Failures (unsteered 0.12–0.25) |
|---|---|---|---|
| `swarm` (L27 f38837) | 0.5 | particle swarm 0.12 → 1.00 | 0.06 |
| `gradient27` (L27 f49680) | 0.5 | gradient 0.56 → 0.88 | 0.12 |

- `gradient21` at 0.3 also qualifies; one lever per concept is kept.
- **L21 is a cliff.** At 0.3–0.5 most L21 detectors break the code
  (failures 0.75–1.0); a random L21 direction of the same norm does not
  (0.2). Some still add their concept on the way: particle_swarm21 0.3
  (+0.81, failures 0.81), restart21 0.5 (+0.44, 0.88). At 0.1–0.2
  (`screen2`) the code survives but no concept rises reliably.
- **Most L27 detectors do nothing** at these doses (covariance,
  restart, elitism, adaptive parameters: gain ≤ 0.13); surrogate27 adds
  surrogates only while breaking the code (0.3: +0.25, failures 0.81).
- So a detector feature is rarely a lever: two of 20 steer their
  concept cleanly, and the step 5 operator draws between these two.


### Undefined-name features (`results/scope/summary.md`)

The 99 recorded queries whose child used an undefined name, 2
replicates per condition (198 samples each), steered at L21 by ±4 ×
the feature's peak activation (norms: f9410 71, f7944 30, random 50;
residual norm 127). "Undefined" is experiment 3's step 13 label (an
out-of-scope `func`, another function's local, or a name bound
nowhere).

| condition | undefined name (Δ, CI) | NameError | failures (Δ, CI) | Δ AOCC (CI) | tokens |
|---|---|---|---|---|---|
| `none` | 0.045 | 0.05 | 0.25 | | 903 |
| `resample` | 0.061 (+0.02, −0.03 to 0.06) | 0.05 | 0.27 (+0.02) | −0.01 | 899 |
| random21 −4 | 0.071 (+0.03, −0.02 to 0.08) | 0.06 | 0.31 (+0.06, −0.02 to 0.14) | −0.03 | 986 |
| random21 +4 | 0.136 (+0.09, 0.04 to 0.15) | 0.14 | 0.36 (+0.11, 0.02 to 0.20) | −0.04 | 859 |
| f7944 −4 | 0.051 (+0.01, −0.04 to 0.05) | 0.05 | 0.34 (+0.09, 0.01 to 0.18) | −0.04 | 856 |
| **f7944 +4** | **0.303 (+0.26, 0.19 to 0.33)** | **0.23** | 0.47 (+0.22, 0.12 to 0.31) | −0.08 | 954 |
| f9410 −4 | 0.066 (+0.02, −0.03 to 0.07) | 0.07 | 0.46 (+0.21, 0.12 to 0.30) | −0.06 | 1,213 |
| f9410 +4 | 0.056 (+0.01, −0.04 to 0.06) | 0.05 | 0.85 (+0.60, 0.51 to 0.68) | −0.21 | 304 |

- **The prompts are not prone to undefined names.** Resampled without
  steering, only 4.5% of their children use an undefined name (the
  recorded child did by selection): the original error was mostly a
  sampling accident. Suppression (dose −4) therefore cannot be tested
  here; neither feature lowers the rate, but there is little to lower.
- **f7944 is a lever.** Adding it raises the undefined-name rate
  sevenfold (0.045 → 0.30) and NameErrors from 5% to 23%, with the
  smallest norm of all steers (30, a quarter of the residual norm). It
  produces all three kinds, not only `func` out of scope (0.11) but
  also other functions' locals (0.13) and names bound nowhere (0.12);
  in experiment 3 f7944 *read* mostly `func`. A random direction of
  larger norm (50) has a third of the effect (+0.09), so a general
  perturbation at L21 makes the model a little sloppier with names, and
  f7944 much more.
- **f9410 is a detector, not a lever.** It reads undefined names more
  generally than f7944 (experiment 3), but adding it does not produce
  them: the model ends the code block early (304 tokens instead of 903,
  a third of the code) and 85% of the children fail as stubs
  (TypeError, unclosed brackets). Subtracting it makes the output
  longer (23% hit the token limit) and fail more (0.46), again without
  changing the undefined-name rate. Reading f9410 as "something is
  wrong here, wrap up" would fit both directions, but this campaign does
  not test that.
- No steer at L21 improves fitness; all lower AOCC.

### Dose response (`results/dose/summary.md`, `dose_response.png`)

40 prompts (8 init, 32 mutation), one child per condition; Δ is the
paired difference to the unsteered child (95% bootstrap CI over
prompts). Unsteered: 15% failures, AOCC 0.297 (failures as 0), 0.350
for working code.

| direction | dose | target concept (Δ, CI) | failures (Δ, CI) | Δ AOCC (CI) |
|---|---|---|---|---|
| swarm (L27) | 0.5 | 0.65 (+0.48, 0.33 to 0.63) | 0.18 (+0.03) | −0.01 (−0.07 to 0.06) |
| | 1 | 0.93 (+0.75, 0.63 to 0.88) | 0.20 (+0.05) | −0.00 (−0.07 to 0.06) |
| | 1.5 | 1.00 (+0.83, 0.70 to 0.93) | 0.05 (−0.10) | +0.00 (−0.06 to 0.06) |
| gradient (L15) | 0.5 | 0.73 (+0.10, −0.05 to 0.28) | 0.08 (−0.08) | +0.04 (−0.02 to 0.11) |
| | 1 | 0.70 (+0.08, −0.08 to 0.23) | 0.13 (−0.03) | +0.02 (−0.04 to 0.08) |
| | 1.5 | 0.35 (−0.28, −0.45 to −0.10) | 0.68 (+0.53, 0.33 to 0.73) | −0.18 (−0.28 to −0.09) |
| covariance (L15) | 0.5 / 1 / 1.5 | 0.18 / 0.23 / 0.28 (+0.03 / +0.08 / +0.13, all CIs include 0) | 0.10 / 0.25 / 0.30 | ≈ 0 |
| local search (L27) | 0.5 / 1 / 1.5 | 0.05 / 0.03 / 0.03 (≤ 0) | 0.13–0.18 | ≈ +0.03 |
| random15, random27 | 0.5–1.5 | — | 0.10–0.18 (all CIs include 0) | +0.03 to +0.06 |
| `resample` | — | — | 0.10 | +0.02 |

- **Swarm steering is a clean, dosed operator.** The rate of particle
  swarms in the child rises from 0.18 to 0.65, 0.93 and 1.00 with the
  dose, in init and mutation prompts alike (mutation 0.22 → 1.00; init
  0 → 1.00), without more failures. Other concepts stay at their
  unsteered rates, except gradients, which fall slightly (0.63 → 0.45),
  as the swarm replaces part of the code. The steered algorithms are
  rarely *named* as swarms (≤ 5% of names): the swarm is added as a
  component of the algorithm the prompt asked for. It does not make the
  algorithms better: AOCC is unchanged, working-code fitness 0.31–0.37
  against 0.35.
- **Gradient steering has no usable window.** Up to dose 1 the gradient
  rate rises by at most 0.10 (CI includes 0); at dose 1.5 generation
  degenerates (83% of children run to the 2,048-token limit and fail to
  execute), so the concept rate *falls*. The pilot's "7 of 8" was the
  high unsteered rate (0.63) plus noise.
- **Covariance and local search do not steer.** Covariance creeps up
  (+0.13 at dose 1.5, CI includes 0) together with failures; local
  search does nothing. Both features read their concept (experiment 3)
  but writing along them does not produce it: a detector is not
  necessarily a lever.
- **Controls.** Random directions of the same norm leave failures and
  every concept rate at their unsteered values. All conditions,
  including random and `resample`, have a slightly higher AOCC than
  `none` (+0.02 to +0.06); the unsteered draw happens to be a little low,
  so AOCC changes are compared with the random controls, not with zero.
- **How much of the code change is the steer?** Similarity to the
  unsteered child is 0.73 for `resample` and 0.74–0.80 for random and
  most feature steers: a weak steer changes the code about as much as a
  new seed does. Only swarm (0.68 at 1.5) and gradient at 1.5 (0.43) go
  below it.

### Pilot (`results/pilot/summary.md`)

8 prompts, 1 sample per condition; too small for CIs and only used to
pick the doses.

- **Swarm steering writes PSO.** At L27, `swarm` at dose 1 put a particle
  swarm into 8 of 8 children (unsteered 0 of 8) with no failures; at
  dose 0.5, 5 of 8.
- **Gradient steering writes gradients but breaks code.** At dose 1, 7 of
  8 children have finite-difference gradients (unsteered 4 of 8), and 4
  of 8 fail (unsteered 1).
- **Covariance steering does little:** 1–2 of 8 at any dose.
- **Dose 2 breaks generation at L15** for every direction, random
  included: the output degenerates and runs to the token limit. At L27
  (residual norm 334) random dose 2 is still harmless.
- Even the smallest steer changes the code a lot (similarity to the
  unsteered child 0.61–0.70 at dose 0.25): at T = 0.8, any change in the
  logits sends the sample down another path. The `resample` control in
  the later campaigns measures how much of that is ordinary sampling
  variability.

## Stage 2: BBOB 20-D (E1), single-generation screens

Started 2026-11-14 with f20 (Schwefel, multimodal, weak global
structure); f2 and f9 follow. Problem: `common.problems.TracedBBOB`
(subclass of BLADE's `BBOB_SBOX`, `problem_type=BBOB`, one function,
20-D, budget 2000·D = 40,000, AOCC on log regret in [1e-8, 1e2]; training
instances 10–14, test 15–30; code in one namespace; extended sandbox
(scipy, scikit-learn); runs that overspend are truncated and scored
within the budget; every training evaluation traced for exploration %
and intensification; `np.random` seeded with the instance id; timeout
600 s). The prompt is BLADE's generic BBOB prompt, without a
function-specific description, so the model sees a black box.

Screen (`transfer-bbob-<f>`, `scripts/run_stage2_screen.sh <f> <gpu>`):
as the Bragg/packing screens, 32 initial-prompt samples and 16 parents ×
2 refine samples per condition (none, dial at ±0.2, ±0.4, a random
direction at 0.4), then `11_transfer_analyze.py` acts + report. Smoke run
(`transfer-smoke-bbob`): the code runs, evaluations take about 8 s, and
exploration % follows the dial's sign.

Pre-registered predictions for the LLaMEA campaigns (E1 of the experiment plan): f20
explore > control > exploit; f2 and f9 exploit ≥ control > explore.
The LLaMEA arms will be control, the explore/exploit dials, the
adaptive dial (`adaptive`, kept over `adaptive_cal`) and the two prompt
baselines.

**f20 screen (`results/transfer-bbob-f20`, finished 2026-11-14).** The
dial changes the code as on MA-BBOB: per unit dose, population-based
+0.84 (0.69 to 0.98), DE +0.23, gradient −0.35 (pooled init + refine).
Measured exploration % +20 (−2 to +41; init +29, refine +13), the
probe readout +14 (3 to 25), intensification −0.12 (n.s.). AOCC is low
on f20 20-D (about 0.05 for working code; many algorithms never get
below regret 1e2 and score 0) and does not change with dose (+0.02,
n.s.). Failures: the exploit side fails more at init (41% at −0.4 vs 16%
unsteered).

**f20 LLaMEA campaign (`llamea-bbob-f20`, started 2026-11-15).** Arms
control, explore, exploit (dial ±0.3), adaptive, prompt_explore,
prompt_exploit; seeds 500–509; budget 100 (4 + 8 × 12). 5 shards of 2
seeds (`scripts/run_stage2_llamea.sh f20`), started on GPU 2 or 3 as
memory frees up. Smoke run (`llamea-bbob-smoke`) passes.
Restarted 2026-11-15 00:02Z with the AOCC window on f20 widened to
[1e-8, 1e3] (`10_transfer.BBOB_AOCC_UPPER`; user decision): with BLADE's
1e2 many working algorithms scored exactly 0, a weak signal for LLaMEA.
The first start (about 5 minutes, AOCC up to 1e2) is in
`$MI_CACHE/backups/discarded/`. The f20 screen is re-scored with the same
window (generations unchanged): working-code AOCC is now 0.05 to 0.12
(unsteered 0.086 init, 0.081 refine), the dose slope on AOCC +0.023
(−0.024 to +0.066), still n.s.; behaviour slopes unchanged.

**f20 LLaMEA result (finished 2026-11-16 ~00:30Z; `results/llamea-bbob-f20`:
`paired.txt` from `07_paired.py`, `test.md` from `scripts/14_bbob_test.py`).**
10 seeds (500–509), paired by seed, 95% bootstrap CIs. Differences vs
control:

| arm | best AOCC | auc_best | failed | families | exploration % | test AOCC (inst. 15–30) |
|---|---|---|---|---|---|---|
| control (mean) | 0.240 | 0.222 | 0.16 | 27.4 | 39.5 | 0.236 |
| adaptive | +0.019 (−0.001 to +0.054) | +0.009 (−0.025 to +0.051) | +0.07 (+0.01 to +0.14) | +2.9 | +4.7 | +0.022 (+0.001 to +0.057) |
| explore | +0.018 (−0.001 to +0.050) | +0.025 (+0.004 to +0.056) | +0.03 | −2.5 | −2.8 (−12.8 to +7.9) | +0.016 (−0.006 to +0.050) |
| exploit | +0.014 (−0.005 to +0.047) | −0.001 (−0.035 to +0.040) | −0.05 (−0.09 to −0.02) | −11.5 (−16.3 to −7.6) | −20.6 (−29.1 to −12.2) | +0.011 (−0.009 to +0.044) |
| prompt_explore | +0.014 (−0.005 to +0.048) | −0.004 | +0.05 (+0.01 to +0.08) | −15.3 (−20.2 to −11.2) | +6.6 (−6.2 to +18.8) | +0.015 (−0.004 to +0.048) |
| prompt_exploit | +0.018 (−0.002 to +0.050) | +0.025 (−0.000 to +0.058) | −0.07 (−0.11 to −0.03) | −10.4 (−15.0 to −6.6) | −19.2 (−28.9 to −10.0) | +0.016 (−0.004 to +0.049) |

* Pre-registered prediction explore > control > exploit: **not
  supported on the final best**. All arms end at nearly the same best
  AOCC (0.24–0.26); explore − exploit +0.004 (−0.003 to +0.010; 7/10
  seeds), control − exploit −0.014 (−0.047 to +0.005). The positive
  differences vs control are carried by one control run (seed 506, best
  0.10; every other run reaches 0.24–0.28).
* **Partly supported on anytime performance:** explore has the highest
  auc_best: +0.025 vs control (+0.004 to +0.057; 7/10) and +0.026 vs
  exploit (+0.005 to +0.053; 7/10). control vs exploit +0.001 (n.s.).
* The dial still steers the search behaviour in LLaMEA on f20, but
  asymmetrically: the exploit side lowers measured exploration by 21
  points and halves the number of families (as the exploit prompt does),
  while the explore side does not raise exploration (−2.8, n.s.) and
  raises intensification (+0.13). The final best is not sensitive to
  either.
* Generalisation: the best of each run loses almost nothing on the 16
  test instances (gap train − test +0.002 to +0.008 per arm, none fails),
  so the f20 instances 10–14 are representative; the test differences
  vs control repeat the training ones (driven by the same seed).
* Reading: with AOCC on [1e-8, 1e3] the best f20 algorithms plateau near
  0.26 within 100 evaluations in every arm, so f20 discriminates little
  between arms on the final best; the steering effect shows in the
  anytime curve and in behaviour, not in the endpoint.

**f9 screen (`transfer-bbob-f9`, 2026-11-16 09:19–10:47Z on GPU 2).**
Same design as f20/f2, AOCC window [1e-8, 1e6] (user decision). Report:
`results/transfer-bbob-f9/summary.md`; 32 prompts × 2 replicates per
condition, init and refine, no errors.

* The window gives enough signal (checked on the init phase first): 1% of
  the working algorithms score below 0.01, AOCC quartiles 0.07 / 0.11 /
  0.22, 99% of final regrets below 1e6 (77% below 1e5). Kept at 1e6.
* The dial changes the code as on f20 and f2. Pooled slopes per unit
  dose: population +0.58 (+0.40 to +0.75), DE +0.23 (+0.12 to +0.36),
  simulated annealing −0.13 (−0.21 to −0.06), gradient −0.16 (−0.36 to
  +0.03).
* Measured exploration does not follow the dial: pooled slope +4.0
  (−17.6 to +24.7); the phases disagree (init −14.9, n.s.; refine +25.1,
  +0.9 to +47.6). Failures do not rise significantly (+0.09, −0.07 to
  +0.25), highest at +0.4 (31% init, 41% refine vs 19% unsteered).
* AOCC rises with the dose: pooled slope +0.058 (+0.014 to +0.102),
  carried by the init phase (+0.115, +0.062 to +0.173; refine −0.007,
  n.s.). Paired vs unsteered: +0.2 +0.048 (+0.011 to +0.082), +0.4
  +0.038 (−0.008 to +0.082), −0.4 −0.012 (n.s.); random direction at 0.4
  +0.016 (n.s.).
* Compared with f2 (+0.083) and f20 (+0.023, n.s.): on both unimodal
  functions the explore side of the dial writes better first algorithms,
  against the prediction exploit ≥ control > explore. In a single
  generation the explore side mainly means population-based DE-like code,
  which these functions reward; whether this survives selection in
  LLaMEA is what the f2 and f9 campaigns test.

**f9 LLaMEA campaign (`llamea-bbob-f9`, started 2026-11-16 11:11Z on
GPU 2; user OK given in advance).** Same design as f20/f2
(`scripts/run_stage2_llamea.sh f9 2`): 6 arms × seeds 500–509, budget
100.

**f9 LLaMEA result (finished 2026-11-17 13:37Z; `results/llamea-bbob-f9`:
`paired.txt`, `test.md`).** 10 seeds per arm, no infrastructure errors.

| arm | best AOCC | auc_best | failed | families | exploration % | test AOCC |
|---|---|---|---|---|---|---|
| control | 0.333 | 0.305 | 0.19 | 31.4 | 36.6 | 0.328 |
| adaptive | 0.331 | 0.304 | 0.18 | 27.9 | 33.6 | 0.327 |
| explore | 0.347 | 0.322 | 0.18 | 29.0 | 36.2 | 0.336 |
| exploit | 0.337 | 0.303 | 0.13 | 18.0 | 25.8 | 0.331 |
| prompt_explore | 0.333 | 0.316 | 0.20 | 13.5 | 35.9 | 0.327 |
| prompt_exploit | 0.340 | 0.325 | 0.11 | 21.6 | 16.5 | 0.333 |

* **Prediction exploit ≥ control > explore: not supported; the explore
  dial is the best arm.** Paired best AOCC: explore − control +0.013
  (+0.007 to +0.020; 10/10 seeds), explore − exploit +0.009 (−0.001 to
  +0.018; 8/10), exploit − control +0.004 (−0.004 to +0.013). auc_best:
  explore − control +0.017 (+0.000 to +0.034), explore − exploit +0.019
  (−0.001 to +0.039), control − exploit +0.001 (n.s.).
* The differences are small in absolute terms: the best of every run lies
  in 0.30–0.38 (window [1e-8, 1e6]), so f9 discriminates little, but the
  explore effect is consistent across seeds.
* Behaviour: the exploit dial cuts families by 13.4 (−17.7 to −9.4) and
  failures by 5 points (−10.2 to −0.8) and lowers exploration by 10.8
  (n.s.) without changing the best. The exploit prompt is the only arm
  that significantly lowers exploration (−20.1) and raises
  intensification (+0.13); its auc_best is higher than control's
  (+0.020, +0.004 to +0.037). As on f2, the exploit dial nearly removes
  DE and crossover from the best algorithms (DE 1/10 vs 7/10 in control).
* Generalisation: train − test gap ≤ 0.011 per arm, no run fails on the 16
  test instances; explore − control on test +0.008 (−0.000 to +0.018).

**Stage 2 E1 summary (f20, f2, f9).** The pre-registered
function-dependent prediction fails on all three functions: on f20
(multimodal) the explore dial helps only the anytime curve; on f2 and f9
(unimodal) exploit is not better than control, and explore is equal (f2)
or better (f9). Consistent across functions: the exploit dial narrows
the design space (fewer families, little DE/crossover), the explore
dial does not hurt, and the effect on the endpoint depends on whether
the narrowed space still contains the family that solves the function.

**f2 screen (`transfer-bbob-f2`, started 2026-11-15 on GPU 3).** Same
design as f20, AOCC window [1e-8, 1e3] (user decision; f2 is an
ill-conditioned ellipsoid with large initial regret).
Finished 2026-11-15 08:53Z (`results/transfer-bbob-f2/summary.md`), no
errors. 32 prompts × 2 replicates per condition, init and refine.

* The dial changes the code on f2 as on f20 and MA-BBOB. Pooled slopes
  per unit dose: population +0.66 (+0.52 to +0.82), DE +0.38 (+0.25 to
  +0.53), gradient −0.41 (−0.56 to −0.27), simulated annealing −0.23
  (−0.35 to −0.12); f20: population +0.84, DE +0.23, gradient −0.35.
* Measured exploration: slope +11.5 (−4.0 to +28.0), not significant
  (f20: +20.8, CI touching 0); last improvement −0.22 (−0.38 to −0.06).
  Failures do not rise with the dose (slope −0.13, −0.30 to +0.03); worst
  at −0.4 (38% init, 31% refine vs 25%/22% unsteered).
* AOCC is nearly flat: even with the window widened to 1e3, 93% of the
  working algorithms score below 0.01 (f20: median 0.09). Mean final
  regret over the 5 training instances: median 10^5.7, only 6% below
  1e3 and 37% below 1e5. The dose slope on AOCC is +0.024 (+0.000 to
  +0.062), carried by a few algorithms. With this window LLaMEA would
  get almost no fitness signal on f2.

Window widened to [1e-8, 1e8] for f2 (2026-11-15, user decision;
`10_transfer.BBOB_AOCC_UPPER`), screen re-scored with `10_transfer.py
--reevaluate` (generations unchanged; the 1e3 data and report are in
`$MI_CACHE/backups/transfer-bbob-f2-aocc1e3/`).
Re-scored result (failures unchanged: 43 init, 45 refine): working AOCC
now spreads out (none at 0; quartiles 0.09 / 0.14 / 0.21; unsteered 0.16
init, 0.18 refine). The dose slope on AOCC becomes significant and
positive: +0.083 per unit dose (+0.043 to +0.126; init +0.058, refine
+0.106); paired against unsteered, −0.4 is worse (−0.06, −0.11 to
−0.01) and +0.4 slightly better (+0.02, n.s.). Behaviour and concept
slopes as above. So in a single generation on f2 the explore side of the
dial scores higher, against the pre-registered prediction for f2
(exploit ≥ control > explore). The LLaMEA campaign is the actual test.

**f2 LLaMEA campaign (`llamea-bbob-f2`, started 2026-11-15 ~13:30Z on GPU
3).** Same design as f20 (6 arms, seeds 500–509, budget 100), AOCC window
[1e-8, 1e8]; `scripts/run_stage2_llamea.sh f2 3` (the second argument
restricts the GPUs).

**f2 LLaMEA result (finished 2026-11-16 13:41Z; `results/llamea-bbob-f2`:
`paired.txt`, `test.md`).** 10 seeds per arm, no infrastructure errors.

| arm | best AOCC | auc_best | runs with best > 0.5 | failed | families | exploration % | test AOCC |
|---|---|---|---|---|---|---|---|
| control | 0.593 | 0.477 | 6/10 | 0.18 | 29.8 | 38.1 | 0.578 |
| adaptive | 0.598 | 0.491 | 6/10 | 0.21 | 32.6 | 42.3 | 0.577 |
| explore | 0.537 | 0.401 | 6/10 | 0.22 | 25.6 | 50.0 | 0.541 |
| exploit | 0.381 | 0.321 | 2/10 | 0.17 | 20.7 | 29.8 | 0.381 |
| prompt_explore | 0.352 | 0.278 | 2/10 | 0.19 | 14.2 | 47.4 | 0.344 |
| prompt_exploit | 0.359 | 0.315 | 1/10 | 0.14 | 22.2 | 26.0 | 0.356 |

* **Prediction exploit ≥ control > explore: not supported.** The order
  is control ≈ adaptive ≥ explore > exploit. Paired (95% bootstrap CI,
  wins out of 10): best AOCC control − exploit +0.212 (−0.003 to +0.395;
  8/10), explore − exploit +0.156 (−0.039 to +0.333; 8/10), control −
  explore +0.056 (−0.053 to +0.170; 5/10); auc_best control − exploit
  +0.157 (−0.010 to +0.313), explore − exploit +0.080 (−0.047 to
  +0.198), control − explore +0.076 (−0.050 to +0.198). None of the
  steering contrasts is significant at 10 seeds, but the exploit side is
  the worst, as the one-generation screen suggested (AOCC slope +0.083).
  The prompt arms are both worse than control (prompt_explore −0.241,
  −0.442 to −0.013, significant).
* **f2 is bimodal per run.** A run either stays on the ~0.27 plateau or
  breaks through to 0.6–0.9 (23 of 60 runs, median first breakthrough at
  evaluation 29). The best algorithm of every breakthrough run is
  population-based; 87% use DE, 78% crossover, 74% elitism (stuck runs:
  16%, 14%, 24%). The exploit dial and the exploit prompt nearly remove
  DE (5% and 8% of the working algorithms vs 37% in control) and the
  families drop by 9 (−13.9 to −3.8, significant), so those runs rarely
  find the family that works. The explore dial does raise exploration
  (+11.9, −1.3 to +26.6) and keeps DE (54%), but has fewer families
  (−4.2, significant) and more failures (+0.04, significant).
* Reading: the dial steers *which algorithm family* LLaMEA writes, and on
  f2 the explore-side family (population DE) is the one that solves it.
  The "exploit for unimodal functions" intuition behind the prediction
  is about the optimiser's behaviour, but the dial acts on the design
  space: exploit-steered code is single-point local search that stalls
  on the ill-conditioned ellipsoid.
* Generalisation: train − test gap ≤ 0.021 per arm, no run fails on the
  16 test instances; the test differences vs control repeat the
  training ones.


## Review follow-ups (2026-11-19)

* **Confirmation campaign** (`llamea-confirm`, pre-registered in
  `preregistration/PREREG_confirm.md`, commit 380b1c3): control,
  adaptive, adaptive_prompt and temp11 on seeds 316–339, budget 200,
  launched with `scripts/run_confirm.sh`. Infrastructure restart: the
  first launch put five of six shards on GPU 2; after 13 minutes (no run
  finished, no result looked at) all shards were stopped, the partial
  output deleted, and the campaign relaunched with the shards spread over
  GPUs 2 and 3 (same seeds and arms).
* **Queued after it** (`scripts/run_review_queue.sh`): #5, the failure
  pre-screen inside LLaMEA on Bragg (`17_prescreen_loop.py`, 12 seeds,
  shadow vs screened, running-quantile threshold), and #6, the
  exploration dial on Qwen3-14B (`EXP05_MODEL=qwen3-14b`: corpus
  activations at layers 10/17/23/30/37, directions in
  `processed/corpus-qwen3-14b`, screen `dial-qwen3-14b`).
* **Multiplicity** (`16_review_stats.py`, `results/review/`): Holm over
  all 43 arm-vs-control comparisons: none survives. Within problems: the
  exploit dial on MA-BBOB (100: Holm 0.017; 200: 0.049) and explore on f9
  (0.010). The adaptive dial at 200: p = 0.021, Holm 0.13.

* 2026-11-20 12:05 UTC: confirmation at 6,737/19,200 algorithms. The 4
  shards on GPU 2 run at ~70 algorithms/h each, the 2 on GPU 3 at ~118/h,
  so GPU 3 frees ~18 h earlier. `run_review_queue.sh` now takes separate
  wait pids per job; relaunched so #6 (dial on Qwen3-14B) starts on GPU 3
  when its confirmation shards exit, and #5 on GPU 2 after the campaign.

### #6 result: the exploration dial on Qwen3-14B (`dial-qwen3-14b`, 2026-11-21)

Directions re-derived on the same corpus with Qwen3-14B activations
(residualised exploration, L17 and L30); 32 MA-BBOB prompts (initial and
refine), doses ±0.2/±0.4, k=2, random directions at the same norm.
Results in `results/dial-qwen3-14b/summary.md`.

| direction | exploration %/unit dose [95% CI] | intensification | population share/unit dose |
|---|---|---|---|
| dial L17 | **+27.9** [12.7, 44.8] | **−0.24** [−0.37, −0.13] | **+0.17** [0.05, 0.30] |
| dial L30 | **+14.1** [4.4, 24.3] | −0.05 [−0.14, 0.03] | **+0.26** [0.13, 0.41] |
| random L17 | +0.7 [−13.3, 13.4] | −0.02 | −0.00 [−0.14, 0.13] |
| random L30 | −12.4 [−26.9, 2.1] | +0.12 | −0.07 [−0.20, 0.06] |

The dial replicates on the larger model: comparable to Qwen3-8B
(+20, CI 6–36; random −3), strongest at L17 (relative depth ~0.43, as
L15–L21 in 8B). Failure rates move within the resample noise (none
0.09, resample 0.24), except a rise at L30 −0.4 (+0.22) and L17 +0.4
(+0.19).

### Confirmation result (`llamea-confirm`, 2026-11-22)

Campaign complete (96 runs x 200, no restarts after the logged
2026-11-19 relaunch). Pre-registered analysis
(`scripts/18_confirm_analyze.py`, committed before it was run; output
`results/llamea-confirm/confirm.md`):

* **Primary H1 supported**: adaptive vs control, best AOCC @200,
  +0.075 [95% CI +0.023, +0.127], 17/24 seeds, one-sided paired t
  p = 0.0054. Pooled 40 seeds (300-339): +0.076 [+0.037, +0.115].
* Secondary (Holm over four): adaptive vs adaptive_prompt +0.029
  (Holm 0.83), vs temp11 +0.014 (0.83); adaptive_prompt vs control
  +0.047 (0.45); temp11 vs control +0.061 (0.45). None significant: the
  schedule helps, but the vector is not shown to be better than the
  prompt or a higher temperature.

### Follow-up: the adaptive dial and temperature 1.1 together (`llamea-combo`, registered 2026-11-22)

Pre-registered in `preregistration/PREREG_combo.md` (commit 3609360,
before any run): one new arm, `adaptive_temp11` (the `adaptive` arm of
`llamea-confirm` with sampling temperature 1.1), seeds 316–339, budget
200, paired with the four confirmation arms. Primary: combo > control
(one-sided paired t); secondary: combo vs adaptive and vs temp11 (Holm
over two; ~32% power for a 0.05 difference). Analysis:
`scripts/19_combo_analyze.py`; families and diversity with
`06_llamea_analyze.py --tag llamea-combo`. Launched with
`JOBS="llamea-combo:4" scripts/run_confirm.sh "2 3"` after the smoke
campaign `llamea-combo-smoke`.

### Result (`llamea-combo`, 2026-11-23; `results/llamea-combo/combo.md`)

All 24 runs x 200 complete. **H2 supported:** adaptive_temp11 vs control
+0.059 [95% CI +0.009, +0.110], 15/24 seeds, t = 2.22, p = 0.018.
Secondaries (Holm over two): vs adaptive −0.016 (Holm 1.0), vs temp11
−0.002 (Holm 1.0). Interaction (combo − adaptive − temp11 + control)
−0.077 [−0.162, +0.012]: sub-additive. Failure rate 22.4% (highest of
the five arms); timeout rate 0.5%, the same as the confirmation arms, so
no sign of a time confound. Mean dose 0.265.

### Follow-up: a fixed dial after an unsteered start (`llamea-fixed`, registered 2026-12-04)

Pre-registered in `preregistration/PREREG_fixed.md`: one new arm,
`fixed025` (dial mode `explore_late`: initial population unsteered,
every later algorithm at +0.25 along `b_exploration_pct_resid@L27`),
seeds 316–339, budget 200, paired with the confirmation arms. Primary
(H3): adaptive vs fixed025, two-sided paired t; secondary: fixed025 >
control, one-sided. Analysis: `scripts/20_fixed_analyze.py`; families
and diversity with `06_llamea_analyze.py --tag llamea-fixed`.

### Result (`llamea-fixed`, 2026-12-05; `results/llamea-fixed/fixed.md`)

All 24 runs x 200 complete. **H3 not rejected:** adaptive − fixed025
+0.011 [95% CI −0.040, +0.061], t = 0.40, p = 0.69, adaptive wins 13/24.
**Secondary supported:** fixed025 − control +0.065 [+0.005, +0.126],
t = 2.05, one-sided p = 0.026, 15/24. Best AOCC 0.729, failure rate
15.9%, timeout rate 0.3% (confirmation arms 0.4–1.1%: no sign of a time
confound), 44.3 families per run (adaptive 44, control 35). Held-out
MA-BBOB (instances 20–119, `review/results/heldout.csv`): fixed025 −
control +0.086 [+0.026, +0.144], 17/24; adaptive − fixed025 +0.007
[−0.041, +0.055]. With ~32% power for 0.05 this is not equivalence: a
fixed strength after the start does about as well as the adaptive rule,
and the gain is attributed to exploring after an unsteered start.

### Bragg with the fixed prompt, stage B (`llamea-bragg2`, 2026-12-05; `results/llamea-bragg2/bragg2.md`)

Registered in `preregistration/PREREG_bragg2.md` (stage A: `transfer-bragg-v2`).
5 configurations x 12 seeds (410-421) x 100 algorithms; analysis
`scripts/21_bragg2_analyze.py` (tests, failure rates, curves) plus steps 6/7
(`summary.md`, `paired.txt`).

Best AOCC @100, each configuration vs control (two-sided paired t, Holm over
four): no difference is significant. control 0.765; adaptive -0.094
[-0.186, -0.000], p = 0.084 (Holm 0.25), 5/12 seeds; explore -0.062
[-0.117, -0.007], p = 0.060 (Holm 0.24), 3/12; exploit -0.074 [-0.183, +0.011],
p = 0.18; fixed025 -0.035 [-0.130, +0.064], p = 0.51. Every run reaches the
quarter-wave stack (final regret < 0.01 in all 60 runs), so the share
registered as descriptive is uninformative; the configurations differ in how
fast they get there.

Failures: initial population 58% (control), 65% (adaptive), 46% (fixed025),
all unsteered; 44% at +0.3 (explore) and 62% at -0.3 (exploit). Later: 28%,
30%, 24%, 32%, 42%. The exploit dial fails more overall (+0.14 [+0.08, +0.19]),
writes fewer families (25.0 vs 32.4, -7.4 [-13.3, -1.6]) and less DE (24% vs
61% of the algorithms), as on BBOB. `results/review/multiplicity.csv` now uses
these runs for Bragg (12 seeds; none survives Holm).

### In-loop pre-screen on Bragg with the fixed prompt (`prescreen-bragg2`, 2026-12-05; `results/prescreen-bragg2/summary.md`)

`17_prescreen_loop.py --prompt v2`, seeds 440-451, screened and shadow runs,
same rule as `prescreen-bragg` (top 21% of the last 24 probe scores, warm-up 12).
Shadow runs: failure rate 25.6%, probe AUROC 0.81, 16.6% flagged at 57%
precision (37% of the failures caught). Screened runs skip 16.6% of the
evaluations (23.7% of the evaluation time). Best fitness screened - shadow
-0.016 [95% CI -0.113, +0.089], screened wins 5/12, Wilcoxon p = 0.57.

### Review follow-up: regex concept labels vs an LLM judge (2026-12-05; `results/concept-validation/summary.md`)

`scripts/22_concept_validation.py`: 240 algorithms of `llamea-confirm`
(60 per configuration), judged by Qwen3-14B (greedy). Cohen's kappa:
population 0.89, DE 0.96, crossover 0.88, covariance 0.89, gradient 0.79,
restart 0.79, simulated annealing 0.76, surrogate and tournament 1.0. The
regex is conservative for loosely defined concepts (elitism kappa 0.03,
local search 0.17, adaptive parameters 0.16; precision >= 0.92, recall <=
0.27) and over-detects particle swarms (precision 0.31). `\btemp\b` alone
labels 7 of 19,200 algorithms as simulated annealing. Distinct concept sets
per configuration in the sample rank adaptive and temp11 highest under both
labelings.

### Smoke runs for the temperature-1.1 BBOB baseline and the Qwen3-14B loop (2026-12-19)

Plans: `preregistration/PREREG_bbob_temp11.md` and `PREREG_q14b_loop.md`.
Both smoke runs ran on GPU 1 and passed. `llamea-bbob-temp11-smoke`
(Qwen3-8B, BBOB f20, 6 algorithms): temperature 1.1 is used (`llm.json`), 3
of 6 algorithms ran. `llamea-q14b-smoke` (Qwen3-14B, MA-BBOB, 16 algorithms
per configuration): about 29 GB of GPU memory for three runs; `exploit`
steers every generation with -0.3 x 456.7 = 137 at L30, `fixed025` leaves
the four initial algorithms unsteered and then steers with 0.25 x 456.7 =
114; the first 16 algorithms took about 12 min (three runs sharing the
model), against about 24 min on Qwen3-8B in `llamea-fixed` (six runs).
Generation is therefore not the bottleneck; full runs should take about as
long as on 8B (about 17 h at six runs per shard), i.e. two rounds of
shards in about 2-3 days.

### Temperature 1.1 on BBOB: result (2026-12-23)

Plan: `preregistration/PREREG_bbob_temp11.md`. Campaigns
`llamea-bbob-f{20,2,9}-temp11` ran 2026-12-21/22 on GPUs 0 and 3 (30 runs,
no errors). Analysis: `06_llamea_analyze.py` per tag; `07_paired.py
llamea-bbob-f*-temp11 --with llamea-bbob-f*` (`results/llamea-bbob-f*-temp11/paired.txt`);
`scripts/24_bbob_temp11_analyze.py` (`results/llamea-bbob-temp11/`);
`16_review_stats.py` now includes the three temp11 rows (own random
generator, so every earlier CI and p-value is unchanged; the Holm-adjusted
p-values over the whole family shift slightly and no comparison changes
side of 0.05; `multiplicity.csv` goes from 40 to 43 rows).

**Primary** (best AOCC @100, temp11 vs control, n = 10, exact sign-flip,
Holm over three): f20 +0.015 (−0.007 to +0.047; 6/10; p 0.51), f2 −0.026
(−0.263 to +0.217; 5/10; p 0.84), f9 +0.005 (−0.007 to +0.016; 6/10; p
0.46); Holm p = 1.0 for all three. Equivalence bounds 0.042, 0.224 and
0.014: on f20 and f9 temp11 is within a few hundredths of control, on f2
(bimodal per run) the data do not narrow it down.

**Descriptive.** Against the dials and prompt explore: no difference on
f20 and f9 (all |diff| <= 0.009); on f2 temp11 matches explore (+0.030) and
adaptive (−0.031) and beats prompt explore (+0.215, 0.063 to 0.373, 7/10,
p 0.043 uncorrected). Breakthrough runs on f2 (best > 0.5): temp11 6/10,
as control, explore and adaptive; exploit 2, prompt explore 2, prompt
exploit 1. Unlike every dial and prompt arm, temp11 *raises* the number
of families (f20 +7.7, 2.3 to 12.9; f2 +4.0, 0.1 to 7.6; f9 +3.1, n.s.) and
concept diversity (+0.06 to +0.07; significant on f2 and f9) without
moving measured exploration (−4.0, +3.5, −1.4; all n.s.). DE share of
working algorithms: f20 39% (control 20%), f2 30% (control 37%, explore
54%, exploit 5%), f9 30% (control 46%). So temperature keeps DE on f2,
unlike the exploit dial and both prompts, but does not raise it as the
explore and adaptive dials do. f20 failures +0.05 (0.00 to 0.09).

Reading: on BBOB no control channel moves the final best; temperature
widens the design space (more families, more concept diversity) without
a direction, whereas the dial moves exploration and the DE share in the
direction it is set (most clearly on the exploit side).
Held-out instances (`14_bbob_test.py --tag llamea-bbob-f*-temp11`): train
0.255 / 0.567 / 0.338, test 0.252 / 0.564 / 0.335 (f20 / f2 / f9), gap
0.003, no failures. `results/llamea-bbob-f*-temp11/paired.txt` is written
as `07_paired.py llamea-bbob-f* --with llamea-bbob-f*-temp11` (temp11 last,
so the other configurations' numbers equal `llamea-bbob-f*/paired.txt`);
the paper's BBOB tables read it.

## Closed loop on Qwen3-14B: result (2026-12-24)

`llamea-q14b-mabbob200` (PREREG_q14b_loop.md): 72/72 runs at 200
evaluations, no crashes, no restarts. Analysis: `scripts/25_q14b_analyze.py`
(after `06_llamea_analyze.py`), output in
`results/llamea-q14b-mabbob200/q14b.md`.

* Primary (best AOCC @200, paired t, Holm over two, n = 24):
  exploit - control -0.224 (-0.277 to -0.165), 1/24 seeds, Holm p < 0.001;
  fixed025 - control +0.020 (-0.031 to +0.069), 14/24, Holm p = 0.44.
* Descriptive: fixed025 - control +0.062 at 100 (+0.007 to +0.124,
  p = 0.052) and auc200 +0.055 (+0.002 to +0.110, p = 0.059). Exploit:
  -20.8 families (-24.8 to -16.6), DE share 0% (control 53%), failures
  +6.8 points. Measured exploration: exploit -1.8, fixed025 -5.7 (n.s.).
* 14B minus 8B effect: exploit -0.031 (-0.160 to +0.091), fixed025 -0.044
  (-0.123 to +0.035).
