# BLADE leaderboard

Source of the [BLADE leaderboard](https://xai-liacs.github.io/BLADE/leaderboard.html):
the experiment configurations, the fixed normalisation anchors, the method
descriptions and the script that turns the raw results into the
interactive page.

| File | What |
|---|---|
| `build_leaderboard.py` | Computes all metrics from BLADE result folders and renders the page. |
| `template.html` | The page; the build inlines the data. |
| `anchors.yml` | Per problem: direction, the fixed anchors (0 = the example in the prompt, 1 = the reference value) and the reference's source. |
| `example_scores.txt` | Scores of the prompt examples (`iohblade check`), the lower anchors. |
| `methods.json` | The *Methods* tab: every method's effective configuration as it ran. |
| `configs/` | The experiments behind the current results (see below). |

## Experiments

All use Qwen/Qwen3.8-27B-FP8 on a local vLLM server, budget 200, 5 seeds,
on the `default` suite:

| Config | Results folder | What |
|---|---|---|
| `configs/leaderboard.yml` | `leaderboard-qwen3.8-27b` | All 8 single-objective methods on the 28 problems. |
| `configs/leaderboard-evalfix.yml` | `leaderboard-qwen3.8-27b-evalfix` | The 3 problems whose evaluators were fixed in #261, all methods. |
| `configs/leaderboard-methods.yml` | `leaderboard-qwen3.8-27b-methods` | EoH, ReEvo, LHNS-VNS and MCTS-AHD after the fixes of #263, plus LLaMEA (5+5) (not shown). |
| `configs/leaderboard-hpo.yml` | `leaderboard-qwen3.8-27b-hpo` | LLaMEA-HPO on the 5 BBOB groups. |

Run one with `uv run iohblade run leaderboard/configs/<config>.yml` (see
the [YAML experiments guide](https://xai-liacs.github.io/BLADE/yaml_experiments.html)).

## Build the page

The raw results (all four folders) are on Zenodo:
[doi:10.5281/zenodo.24820191](https://doi.org/10.5281/zenodo.24820191). Requires numpy, scipy and pyyaml (all
installed with BLADE). With the result folders in `results/`:

```bash
uv run python leaderboard/build_leaderboard.py \
  results/leaderboard-qwen3.8-27b \
  results/leaderboard-qwen3.8-27b-evalfix \
  results/leaderboard-qwen3.8-27b-methods \
  results/leaderboard-qwen3.8-27b-hpo \
  --exclude-method LLaMEA-5+5 \
  -o leaderboard/build
cp leaderboard/build/leaderboard.html docs/_extra/leaderboard/index.html
cp leaderboard/build/metrics.csv docs/_extra/leaderboard/metrics.csv
```

The order of the folders matters: a later folder replaces the earlier
folders' runs of the same method and problem. This reproduces the published
page byte for byte. The build also writes `leaderboard_data.json`, all data
of the page.

## Adding a method or LLM

Run it on the `default` suite with budget 200 and seeds 0-4 (5 runs), add
its results folder to the build command, and describe its configuration in
`methods.json` (keyed by the method's name). The anchors are fixed: new
results never change existing normalized scores. A problem whose evaluator
is in doubt can be given `status: under_review` in `anchors.yml`; it is
then shown but left out of the aggregated views and ranks.
