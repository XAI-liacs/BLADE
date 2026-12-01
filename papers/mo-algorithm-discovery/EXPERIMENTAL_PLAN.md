# Specialists vs. Generalists: Pareto Fronts of LLM-Designed Optimisers Across BBOB Landscapes

Experimental plan · branch `paper/mo-algorithm-discovery` · status: draft (Dec 2026)

## 1. Idea in one paragraph

Instead of asking an LLM-driven algorithm-design method for *one* good
optimiser, we ask LLaMEA-MO for a **Pareto front of single-objective
optimisers** where each objective is the anytime performance (AOCC) on one
BBOB function. The two functions come from different BBOB groups (e.g. a
highly ill-conditioned unimodal function vs. a weakly structured multimodal
one). The front then contains *specialists* (excellent on f_x, poor on f_y and
vice versa) and *generalists* (acceptable on both). The **shape of the front**
quantifies how much the two landscapes conflict from an algorithm-design point
of view, and the **algorithms along the front** show *which algorithmic
components* buy performance on one landscape at the cost of the other. This
connects algorithm discovery, landscape analysis and explainability.

## 2. Research questions and hypotheses

| RQ | Question | Hypothesis |
|----|----------|------------|
| RQ1 | Does LLaMEA-MO produce well-spread, reproducible fronts of optimisers for a pair of BBOB functions? | H1: For cross-group pairs the fronts are non-trivial (≥3 mutually non-dominated, noise-robust algorithms) and reproducible across runs (narrow empirical attainment band). |
| RQ2 | Does the *strength of the trade-off* reflect how different the two landscapes are? | H2: Conflict (Sect. 6.2) is highest for cross-group pairs, lower for within-group pairs and ≈0 for identity pairs; it correlates positively with ELA distance between the functions. Specifically: G3 (ill-conditioned) vs. G5 (weak structure) and G1 (separable) vs. G3 (rotated, ill-conditioned) conflict most. |
| RQ3 | What distinguishes specialists from generalists algorithmically and behaviourally? | H3: Specialists for unimodal/ill-conditioned functions are exploitative (step-size and covariance/scale adaptation, no restarts); specialists for multimodal weak-structure functions are explorative (large populations, restarts, archives). Generalists combine both, mostly through *restart/portfolio* mechanisms, and are more complex code. |
| RQ4 | Do generalists generalise better? | H4: Knee-point (generalist) algorithms have better mean AOCC on the 22 *unseen* BBOB functions and on unseen dimensions than the specialists of the same front. |
| RQ5 | Is the MO search worth it compared to scalarised / single-objective searches with the same LLM budget? | H5: LLaMEA-MO's front has a higher hypervolume than the union of budget-matched single-objective runs (f_x only, f_y only, mean of both), mainly through the middle of the front; single-objective specialists may still reach the extremes. |

## 3. What exists in BLADE / LLaMEA today (verified in code)

* `LLaMEA(llm, budget, variant="mo")` (`iohblade/methods/llamea.py`) wraps
  `llamea.LLaMEA_MO` (llamea 1.6.1): (5+10) elitist, NSGA-II survivor
  selection (non-dominated sorting + crowding distance, via pymoo), and a
  `ParetoArchive` of all non-dominated candidates of the run. It requires a
  problem tagged `ObjectiveType.MULTI_OBJECTIVE` that declares its objective
  names in `get_config()["config"]["keys"]`.
* BLADE keeps the front in `method.pareto_front` but returns only **one**
  representative (best mean objective) to the experiment; only that one is
  test-evaluated by `Experiment`. → Fronts must be reconstructed from
  `log.jsonl` and re-evaluated post hoc (Sect. 8, task T3).
* `Fitness` (`iohblade/fitness.py`) supports dict-valued objectives with Pareto
  dominance; `toy_multiobjective` is the only MO benchmark and is the template
  for the new problem.
* `BBOB_SBOX` (`iohblade/benchmarks/BBOB/bbob_sboxcost.py`) already computes
  per-(fid, iid, dim) AOCC and stores it in `metadata["performance_data"]`, but
  returns a single mean. It supports `problem_type=ioh.ProblemClass.BBOB`.
* `plots.plot_pareto_front`, `plot_code_evolution_graphs`,
  `behaviour_metrics.compute_behavior_metrics` and the ModCMA-ES baseline
  (`iohblade/baselines/modcma.py`) can be reused.

## 4. Experimental design

### 4.1 The bi-objective problem `BBOB_Pair`

New problem (subclass of `BBOB_SBOX`, own file
`iohblade/benchmarks/BBOB/bbob_pair.py`, registry key `bbob-pair`):

* **Objectives**: `obj_a = mean AOCC on f_a`, `obj_b = mean AOCC on f_b`, both
  maximised, both in [0, 1] (same AOCC bounds 1e-8…1e2 on log-scale as now).
  Returned as `Fitness({"obj_a": …, "obj_b": …})`; the real fids are only in
  the problem config/metadata, not in the objective names the LLM sees.
* **Instances**: 10 training iids (1–10) and 10 disjoint test iids (11–20) per
  function, as proposed. For identity controls (Sect. 4.2) objective B uses
  iids 21–30 (train) / 31–40 (test).
* **Suite**: `ioh.ProblemClass.BBOB` (noiseless, standard BBOB).
* **Dimensions**: train on d ∈ {5, 10}, budget 2000·d evaluations (BLADE
  default factor); test additionally on d ∈ {2, 20}. Fallback if the pilot
  shows median evaluation time > 120 s: train on d = 5 only.
  Per candidate: 2 functions × 10 iids × 2 dims = 40 runs.
* **Variance reduction**: seed `np.random`/`random` per (fid, iid, dim) run so
  that all candidates see common random numbers (generated code that builds
  its own unseeded RNG stays stochastic; we measure this in the pilot).
* **Feedback to the LLM**: "The algorithm scored A on landscape family A and B
  on landscape family B (AOCC, higher is better)". Both scores are necessary
  for the LLM to make targeted trade-offs.
* **Prompt**: the generic BBOB prompt ("noiseless unconstrained functions"),
  extended by "it is evaluated on two different families of functions". The
  function names are **not** revealed in the main study (ablation A2).
* **Failure**: `Fitness({"obj_a": 0.0, "obj_b": 0.0})` (worst AOCC), so
  broken code is dominated, not NaN.
* Example solution in the prompt (random search) must evaluate in
  `tests/unit/test_benchmark_examples.py`; add `to_dict`, tags
  (`BBO`, `CO`, `NOISELESS`, `MULTI_OBJECTIVE`, `CONTINUOUS`) and `keys`.

### 4.2 Function pairs

BBOB groups: G1 separable (f1–f5), G2 low/moderate conditioning (f6–f9),
G3 high conditioning, unimodal (f10–f14), G4 multimodal with adequate global
structure (f15–f19), G5 multimodal with weak global structure (f20–f24).

**Representative set A (main study)** — one function per group, chosen to be
non-trivial (not saturating AOCC like f1/f5) and to stress a distinct
algorithmic capability:

| Group | fid | Function | Capability it rewards |
|-------|-----|----------|------------------------|
| G1 | f3 | Separable Rastrigin | coordinate-wise search, exploiting separability |
| G2 | f8 | Rosenbrock | following a curved valley |
| G3 | f10 | Ellipsoid (rotated) | learning scale/covariance, fast exploitation |
| G4 | f15 | Rastrigin (rotated) | large-scale exploration with global structure |
| G5 | f21 | Gallagher 101 peaks | restarts, diversity, no global structure |

* **Cross-group pairs (10)**: all C(5,2) pairs of set A → the main
  5×5 "conflict matrix".
* **Within-group controls (3)**: (f10, f12 Bent Cigar), (f15, f17 Schaffer F7),
  (f21, f22 Gallagher 21).
* **Identity controls (2)**: (f10, f10′) and (f21, f21′) with disjoint
  instance sets → the front should collapse to the diagonal; its residual
  spread measures evaluation noise and is the **noise floor** for every
  conflict measure.
* **Representative set B (robustness, phase 3)**: f2, f6, f12, f17, f20 —
  repeat the 10 cross-group pairs with 3 runs each to check that conclusions do
  not hinge on the choice of representative.

### 4.3 Methods compared

| ID | Method | Objective | Purpose |
|----|--------|-----------|---------|
| MO | LLaMEA `variant="mo"`, (5+10), elitist | (obj_a, obj_b) | the method under study |
| SO-a | LLaMEA (plain), (5+10) elitist as MO | AOCC on f_a only (existing `BBOB_SBOX` with `training_instances=[(a, i)…]`) | pure specialist anchor |
| SO-b | as SO-a | AOCC on f_b only | pure specialist anchor |
| SO-mean | as SO-a | mean AOCC on f_a and f_b | scalarised generalist (weighted sum w = 0.5) |
| RS | BLADE `RandomSearch` (independent LLM samples) | (obj_a, obj_b), non-dominated filter post hoc | is evolution needed at all? |
| Human | Random search, ModCMA-ES (default + IPOP/BIPOP restarts), DE (scipy), PSO, Nelder–Mead with restarts | — (evaluated once on both) | reference points in objective space |

Notes:
* SO-a/SO-b runs depend only on one function → run once per *function* (8
  functions), reused across all pairs.
* SO-a, SO-mean, SO-b are the weighted-sum decomposition with w ∈ {1, ½, 0}.
  Optional for 3 key pairs: w ∈ {¼, ¾}.
* **Budget matching** (RQ5) without extra runs: compare MO with budget B to
  the union of the *first B/3 candidates* of SO-a, SO-b and SO-mean (prefixes
  of the logged runs), and — as an upper bound for SO — to the union of their
  full runs (3B).

### 4.4 Settings

* LLM budget: B = 150 candidates per run (≈ 15 generations of 10 offspring).
  Pilot decides between 100/150/200 based on hypervolume convergence.
* Runs: 5 independent runs per (method, pair) — minimum for empirical
  attainment functions; 10 runs for the 3 headline pairs if budget allows.
* LLM: one cost-efficient code model as primary (the one used in our recent
  LLaMEA studies, fixed version string logged); a second LLM family for 3
  headline pairs (ablation A3).
* Evaluation timeout: 300 s per candidate (40 runs); `max_workers=1` inside
  LLaMEA, parallelism across runs via BLADE's experiment runner.
* All other LLaMEA settings at the `mo` preset defaults; mutation prompts as
  in standard LLaMEA (refine / new / simplify).

### 4.5 Ablations (phase 3, 3 headline pairs)

* **A1 population**: (10+20) instead of (5+10) — does a larger parent set give
  more spread (crowding has more niches)?
* **A2 informed prompt**: reveal the two function names (as
  `specific_fid` does) — does LLM prior knowledge (e.g. "use CMA-ES for the
  ellipsoid") shift or widen the front? Also a measure of data leakage.
* **A3 LLM**: second model family.
* **A4 three objectives**: one triple (f3, f10, f21) to show the approach
  scales to a 2-D front surface.

## 5. Phases and compute budget

| Phase | Content | Candidates (≈ LLM calls) |
|-------|---------|--------------------------|
| P0 Implementation | `BBOB_Pair`, re-evaluation and analysis scripts, unit tests, YAML configs | – |
| P1 Pilot | pair (f10, f21) + identity (f10, f10′); 2 MO runs, B = 100; noise study (Sect. 6.1); timing | ~ 400 |
| P2 Main | MO on 15 pairs × 5 runs; SO-a/b on 8 functions × 5; SO-mean on 10 cross pairs × 5; RS on 10 cross pairs × 3 | 11 250 + 6 000 + 7 500 + 4 500 ≈ 29 000 |
| P3 Robustness/ablation | set B 10 pairs × 3 MO runs; A1–A4 on 3 pairs × 3 runs | ~ 4 500 + 5 400 ≈ 10 000 |
| P4 Post-hoc evaluation | re-evaluate archive members: 5 seeds × train + test iids, d ∈ {2, 5, 10, 20}; full 24-function profile on test iids; IOH logs for behaviour metrics | CPU only |

CPU estimate (to be refined in P1): ~40 runs of 10–20k evaluations per
candidate ≈ 30–90 s → P2 ≈ 250–700 core-hours, P4 of similar size. LLM cost
scales with ~39k calls (+ pilot).

**Go/no-go after P1**: (i) re-evaluation noise of a fixed algorithm (std of
obj) must be clearly below the spread of the pilot front (> 3×); (ii) median
evaluation time < 120 s; (iii) ≥ 3 noise-robust non-dominated algorithms in the
(f10, f21) front. If (i) fails: add seeds per instance (2 runs per iid) or
fewer, longer instances; if (iii) fails: try A1 (larger population) first.

## 6. Measurements and analysis

### 6.1 Noise and front robustness

* Re-evaluate 10 random candidates of the pilot 10× → per-objective std σ.
* For every reported front: re-evaluate each archive member with 5 seeds;
  keep the **denoised front** (non-dominated on mean objectives) and report
  how many original archive members survive. Use ε-dominance with ε = 2σ when
  counting front members.
* Report train and test (iids 11–20) fronts separately; Spearman rank
  correlation of each objective train vs. test.

### 6.2 Front quality and trade-off measures (RQ1, RQ2, RQ5)

Objective space is normalised per function to [0, 1] using the best AOCC
observed for that function over *all* methods and runs (ideal) and the
random-search AOCC (nadir proxy), so different pairs are comparable.

* **Hypervolume** (reference point = random-search AOCC on both objectives)
  per run; median and IQR across runs.
* **Empirical attainment functions** (median and 25/75 % attainment surfaces;
  `moocore`/`eaf`), and EAF difference plots MO vs. SO-union vs. RS.
* **Conflict index** C = 1 − HV(front) / HV(ideal box): 0 ⇔ one algorithm is
  best on both functions; larger ⇔ stronger trade-off. Identity pairs give
  the noise floor C₀.
* **Specialisation gap** for each objective: performance of the best
  f_a-specialist on f_b relative to the best f_b-specialist on f_b (and vice
  versa) — the "price of specialising".
* **Front shape**: convex vs. concave (sign of the area between the front and
  the line through its extremes), knee location.
* **Across-candidate correlation**: Spearman ρ between obj_a and obj_b over
  *all* evaluated candidates of a run (alignment of the two landscapes as seen
  by the LLM's algorithm distribution).
* Statistics: Mann–Whitney U on per-run HV (MO vs. each baseline) with Holm
  correction; effect size (Vargha–Delaney A₁₂).

### 6.3 Landscape similarity (RQ2)

* **ELA features** (pflacco: meta-model, y-distribution, level-set,
  dispersion, information content, nearest-better clustering) on 50·d LHS
  samples per (fid, iid, d), averaged over the 10 training iids;
  standardised; distance = Euclidean on the standardised features (also
  cosine; also on a curated subset to avoid redundancy). Possibly reuse the
  feature pipeline from `paper/newEla`.
* **High-level properties**: Hamming distance on (separable, conditioning,
  multimodality, global structure) as a coarse alternative.
* **Algorithm-portfolio distance**: Spearman correlation of the AOCCs of a
  fixed portfolio (all human baselines + all generated algorithms of all
  runs, ≥ 10 000 algorithms) on the two functions — the "performance-space"
  similarity.
* Test H2: Spearman correlation of conflict index C (15 pairs; 25 with set B)
  with each distance; bootstrap CIs over runs; partial correlation controlling
  for function difficulty (ideal AOCC).
* Figure: 5×5 matrix — upper triangle conflict index, lower triangle ELA
  distance; small multiples of the 10 fronts.

### 6.4 Explaining specialists vs. generalists (RQ3) — the XAI core

For each archive member assign its **position on the front**:
angle θ = atan2(norm. obj_b, norm. obj_a) (0° = f_a specialist, 90° = f_b
specialist, 45° ≈ generalist) and a label {spec-a, generalist, spec-b} by
terciles of θ. Then:

1. **Code features**: AST metrics (llamea `ast_features`, BLADE
   `misc/ast.py`: complexity, #parameters, loops), and *component tags*
   extracted by an LLM classifier with a fixed rubric and validated on a
   manually labelled sample of 100 algorithms (Cohen's κ): restarts,
   covariance/scale adaptation, step-size control, population size,
   coordinate-wise moves, local search, archive/memory, surrogate, mixture of
   operators.
2. **Behaviour features**: `behaviour_metrics.compute_behavior_metrics` on IOH
   logs of the test runs (exploration/exploitation ratio, intensification,
   average distance to best, improvement statistics, stagnation streaks).
3. **Interpretable model**: predict θ (regression) and the label
   (classification) from code + behaviour features with gradient-boosted
   trees; SHAP values to rank which components drive specialisation;
   cross-validated by run (leave-one-run-out) to avoid leakage between
   siblings.
4. **Causal check by component knock-out**: for 3 pairs pick the two
   specialists and the knee algorithm; remove/replace the top-3 SHAP
   components by hand (e.g. disable restarts, freeze step size) and
   re-evaluate → does the algorithm move along the front as predicted?
5. **Genealogy**: code-evolution graphs (`plot_code_evolution_graphs`)
   coloured by θ; do generalists descend from specialists of either side
   (lineage crossing), and how many generations does it take to fill the
   middle of the front?
6. **Algorithm footprints**: AOCC of every front member on all 24 BBOB
   functions (test iids) as a heatmap ordered by θ → do f_a-specialists also
   do well on other functions of group(f_a)? (Footprints link back to RQ2.)

### 6.5 Generalisation (RQ4)

* Unseen instances (iids 11–20), unseen dimensions (2, 20) and unseen
  functions (other 22 BBOB functions) for every denoised front member.
* Compare mean AOCC on unseen functions: knee algorithm vs. both specialists
  vs. SO-mean best vs. human baselines (paired Wilcoxon across pairs × runs).
* Also: is the knee algorithm of the (f_a, f_b) front competitive with the
  algorithm LLaMEA designs when trained on all 24 functions (existing BLADE
  BBOB setting)?

## 7. Planned figures and tables

1. Concept figure: objective space with specialists, knee, human baselines.
2. Fronts for 3 headline pairs: all candidates (grey), median attainment
   surface, denoised front coloured by θ, SO anchors and human baselines.
3. 5×5 conflict-vs-ELA-distance matrix + scatter of C against distance (H2).
4. HV / EAF-difference comparison MO vs. SO-union (budget matched) vs. RS.
5. SHAP summary: components that drive θ; knock-out arrows in objective space.
6. Footprint heatmap: front members × 24 functions.
7. Table: HV, conflict index, front size, train–test ρ per pair.

## 8. Implementation tasks (P0)

| ID | Task | Location |
|----|------|----------|
| T1 | `BBOB_Pair` problem (Sect. 4.1) incl. seeding, registry key, example solution, unit tests (fitness keys, failure fitness, `to_dict`, roundtrip), YAML schema regeneration | `iohblade/benchmarks/BBOB/bbob_pair.py`, `registry.py`, `tests/unit/` |
| T2 | Experiment scripts/YAML configs for P1–P3 (one config per phase; pairs as a matrix) | `papers/mo-algorithm-discovery/configs/` |
| T3 | Front reconstruction from `log.jsonl` (all candidates, Pareto filter) + verify that `log.jsonl` stores dict fitness per candidate (pilot check) | `papers/mo-algorithm-discovery/analysis/fronts.py` |
| T4 | Re-evaluation of archive members (seeds, test iids, dims, 24-function footprint, IOH logs) | `.../analysis/reevaluate.py` |
| T5 | Human baselines in objective space | `.../analysis/baselines.py` |
| T6 | ELA pipeline and distances | `.../analysis/ela.py` |
| T7 | Metrics: HV, EAF, conflict index, θ, statistics | `.../analysis/metrics.py` |
| T8 | Component tagging (LLM rubric + validation set), SHAP model, knock-outs | `.../analysis/explain/` |
| T9 | Figures notebook | `.../analysis/figures.ipynb` |

Nice-to-have upstream improvements (separate PRs to `main`): let
`Experiment` test-evaluate and log the whole `method.pareto_front`, and add an
attainment-surface plot to `iohblade.plots`.

## 9. Threats to validity and mitigations

* **Evaluation noise creates spurious fronts** → common random numbers,
  identity-pair noise floor, 5-seed re-evaluation, ε-dominance.
* **Choice of representative function** → representative set B.
* **Difficulty imbalance** (one function saturates or is hopeless) →
  pre-check in P1 with human baselines that both functions in each pair have
  AOCC headroom; per-function normalisation in analysis.
* **AOCC emphasises anytime performance** → also report final precision
  (log₁₀ of best-f gap at budget) for the front members.
* **LLM prior knowledge / leakage** (CMA-ES etc. are well known) → names
  hidden in main study; ablation A2; compare generated code against
  human baselines for near-copies.
* **Few pairs for correlation (H2)** → 15 (+10) pairs, bootstrap CIs, report
  effect sizes rather than only p-values.
* **LLM non-determinism and model updates** → pinned model version, all
  prompts/responses logged (BLADE conversation logs), results committed under
  `papers/mo-algorithm-discovery/results/`.
* **Dimension dependence** → train on two dims, test on four.

## 10. Timeline (indicative)

| Weeks | Work |
|-------|------|
| 1–2 | P0 implementation + tests |
| 3 | P1 pilot, go/no-go, fix B, dims, seeds |
| 4–6 | P2 main runs (parallel); T4–T7 on incoming data |
| 7–8 | P3 robustness/ablations; T8 explainability analysis and knock-outs |
| 9–10 | Figures, writing |

Possible venues: GECCO 2027 (if deadlines allow), PPSN 2027, or a journal
version (TELO / ECJ) including set B and the three-objective extension.

## 11. Open decisions

1. Primary LLM and per-run budget B (pilot).
2. Training dimensions {5, 10} vs. {5} only (pilot timing).
3. Whether the human-baseline set should include the BBOB-2009 "best"
   portfolio data (COCO archives) as an additional reference.
4. Whether to upstream T1 (`BBOB_Pair`) to `main` as a general benchmark
   (useful beyond this paper) — recommended.
