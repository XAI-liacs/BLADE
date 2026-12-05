# Review follow-up analyses (2026-12-04)

Analyses of stored data, run in answer to an external review. None of them
generates new algorithms. Run from the BLADE root with the project venv
(`pyflakes` is needed for `lint.py`: `uv pip install pyflakes`).

| Script | Question | Result (`results/`) |
|---|---|---|
| `lint.py experiments/mi/exp01_probing main <out>` | Does a static linter predict crashes as well as the probe? | `lint_main.csv`. pyflakes flags 1.2% of offspring (all crash) and finds 7% of crashes (AUROC 0.52-0.54). The probe adds +0.08 [0.05, 0.11] over metadata + text + linter and reaches AUROC 0.85 on the crashes the linter misses. |
| `tost.py <cf_samples.csv> <out>` | How large an effect do the counterfactual nulls exclude? | `tost.csv`. 90% CIs (two one-sided tests) for the scored-parent variants. Fitness bounds 0.015-0.034 AOCC. A score of 0.01 lowers similarity to the parent by 0.016. |
| `expl_all.py <results dir> <out>` | Is the measured exploration in the loop driven by conditioning on working offspring? | `expl_all.csv`. With failures counted as 0, explore still +6.4 [2.7, 10.2]. |
| `heldout.py <out> <tag>...`, `heldout_analyze.py` | Winner's curse: do the best algorithms of each run keep their ranking on held-out MA-BBOB instances (20-119)? | `heldout.csv`. Yes; differences to control are as large or larger on held-out instances (adaptive +0.093 [0.049, 0.138] in the confirmation; fixed +0.25 after an unsteered start, `llamea-fixed`, +0.086 [0.026, 0.144]). |

`heldout.py` evaluates with the held-out instances passed as training
instances, because `evaluate(test=True)` segfaults (it attaches a
temporary `ioh.logger.Combine` that is garbage-collected while in use).
Two best algorithms crash on a held-out instance and count as 0 in the
analysis.

The pre-registered control run `llamea-fixed`
(`../preregistration/PREREG_fixed.md`) is analysed separately.
