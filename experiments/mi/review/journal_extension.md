# Journal extension: deferred work (from the GECCO 2027 internal review, 2026-12-05)

Two independent reviewers read the two paper versions (`main.tex` and
`alternative.tex`); both recommended weak accept (confidence 4). The text
fixes and the cheap experiments were done for GECCO:

* code-only reader and LLM-judge controls for the crash probe, and
  prefix probes: `exp01_probing/scripts/11_reader_controls.py`;
* regex concept labels against an LLM judge:
  `exp05_steering/scripts/22_concept_validation.py`;
* ranked multi-parent counterfactuals:
  `exp02_feedback_attribution/scripts/07_prepare_multiparent.py` and
  `08_summarise_multiparent.py` (campaign `cf-multi`).

What follows is left for the journal version.

## Content

* **SAE concept detection** (Sec. 4.3 of `main.tex`, removed in
  `alternative.tex`): concept features beyond their keywords, keyword
  masking, concept levers (`swarm`, `gradient`) and the undefined-name
  (`NameError`) feature. The data are in the Zenodo record
  (`exp03_concept_features`).

## Experiments

* **Random directions of both signs and several norms in the loop**, plus a
  population-only (concept) direction. The exploit dial raises failures
  (Bragg +14 points) and only one random direction (+0.3) was run, so the
  harm of exploit steering could be generic damage rather than narrowing
  of the design space. About 3 configurations x 16 seeds x 200 evaluations
  on MA-BBOB.
* **A loop replication on Qwen3-14B** (control, fixed explore after an
  unsteered start, temperature 1.1). All loop claims rest on Qwen3-8B.
  High cost (roughly 2x the GPU time per run of Qwen3-8B).
* **More seeds for explore-from-the-start against the prompt and
  temperature baselines** (about 40 seeds), to separate steering from
  adding variation. Fixed explore from the start was not significant
  (16 seeds) and the confirmation could not separate the dial from the
  prompt schedule or temperature 1.1 (24 seeds). Moderate to high cost.
* **When does internal control beat external control?** Problems where
  the prompt cannot express the wanted change (e.g. a family the prompt
  biases against) are the natural place to look.
* **Early stopping of the generation with a prefix probe**: the crash
  probe on the first 10% of the code tokens already ranks crashes
  (see `exp01_probing/results/main/followup/reader_controls.csv`); a loop
  that stops and resamples flagged generations would save LLM time as well
  as evaluations, which a smoke test cannot.
* **Ranked parents over several generations**: with four ranked parents the
  scores matter, mostly through the order (`results/cf-multi/`). Separate
  order from labels in the loop (e.g. random listing order with true
  scores), and test other operators than recombination.
* **Steering parent selection** and **strength control with bandits**
  (already listed as future work in the paper).
* **Larger and API-adjacent models**, other AAD frameworks (EoH, ReEvo,
  FunSearch-style prompts).

## Analyses and presentation

* **Families over working algorithms only**, reported next to the
  concept-Jaccard diversity, with a discussion of where the two disagree
  (exploit: fewest families but the highest Jaccard diversity on MA-BBOB;
  the adaptive dial's +10.9 families comes with +6 points of failures).
* **Pre-screen non-inferiority margin**: 0.10 AOCC is larger than the gain
  the paper calls meaningful (+0.075). Re-analyse with a tighter margin
  (e.g. 0.05) or present the result descriptively.
* **Rename the "exploration dial"** (e.g. "design-space direction"): its
  robust effect is the population/DE share, while measured exploration
  does not move significantly on any transfer problem. The GECCO version
  keeps the name and says what it moves.
* Bragg: the plan for `llamea-bragg2` (`preregistration/PREREG_bragg2.md`)
  registered a paired t-test per configuration, five configurations
  (including fixed +0.25) and a 40% decision rule that was missed and
  overridden; the paper shows four configurations and uses sign-flip tests
  in the multiplicity table. A journal version should report the plan and
  its deviations in full.
* Minor items from the reviews: the dial-versus-prompt range comparison
  uses different prompt sets (Sec. 6.2); Table transfer has no
  random-direction row; Table mabbob-search mixes 8 and 16 seeds; explain
  the Gemma over-budget stacking loss (Table incremental); the related
  work of Huang et al. (2026) on attention-based attribution for heuristic
  selection.
