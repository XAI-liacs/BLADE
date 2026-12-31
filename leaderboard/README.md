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
| `llms.json` | The *Methods* tab: each LLM's model, settings and BLADE version. |
| `configs/` | The experiments behind the current results (see below). |

## Experiments

All run on a local vLLM server, budget 200, 5 seeds, on the `default`
suite. Qwen/Qwen3.8-27B-FP8:

| Config | Results folder | What |
|---|---|---|
| `configs/leaderboard.yml` | `leaderboard-qwen3.8-27b` | All 8 single-objective methods on the 28 problems (LLaMEA as 4+12, not shown). |
| `configs/leaderboard-evalfix.yml` | `leaderboard-qwen3.8-27b-evalfix` | The 3 problems whose evaluators were fixed in #261, all methods. |
| `configs/leaderboard-methods.yml` | `leaderboard-qwen3.8-27b-methods` | EoH, ReEvo, LHNS-VNS and MCTS-AHD after the fixes of #263, plus LLaMEA-5+5. |
| `configs/leaderboard-hpo.yml` | `leaderboard-qwen3.8-27b-hpo` | LLaMEA-HPO on the 5 BBOB groups. |

mistralai/Mistral-Small-4-119B-2603-NVFP4 (BLADE main at 8c5b837):

| Config | Results folder | What |
|---|---|---|
| `configs/leaderboard-mistral-small-4.yml` | `leaderboard-mistral-small-4` | All 8 single-objective methods on the 28 problems (LLaMEA as 4+12, not shown). |
| `configs/leaderboard-mistral-small-4-hpo.yml` | `leaderboard-mistral-small-4-hpo` | LLaMEA-HPO on the 5 BBOB groups. |
| `configs/leaderboard-mistral-small-4-llamea55.yml` | `leaderboard-mistral-small-4-llamea55` | LLaMEA-5+5. |

Qwen/Qwen3.8-27B-FP8 with thinking (reasoning effort medium) and
thinkingmachines/Inkling-2-Mini (reasoning effort 0.0), both with at most
32,768 output tokens (BLADE main at 8c5b837 plus #277):

| Config | Results folder | What |
|---|---|---|
| `configs/leaderboard-qwen3.8-27b-thinking.yml` | `leaderboard-qwen3.8-27b-thinking` | LLaMEA-5+5, EoH and RandomSearch on the 28 problems. |
| `configs/leaderboard-inkling-2-mini.yml` | `leaderboard-inkling-2-mini` | LLaMEA-5+5, EoH, FunSearch, MCTS-AHD, RandomSearch and ShinkaEvolve on the 28 problems (ReEvo and LHNS-VNS were too slow on one GPU). |
| `configs/leaderboard-inkling-2-mini-hpo.yml` | `leaderboard-inkling-2-mini-hpo` | LLaMEA-HPO on the 5 BBOB groups. |
| `configs/leaderboard-inkling-2-mini-reevo-lhns.yml` | `leaderboard-inkling-2-mini-reevo-lhns` | ReEvo and LHNS-VNS on the 28 problems, later, on three GPUs (data parallel), from leaderboard-next at 1eb4a75 (the changes since the other Inkling runs only touch logging). 125 of the 140 ReEvo runs end early; they are kept as failed. |

The `trial-*.yml` configs are the budget-12 trials used to set these two up.

ATLAS (#291) and HiFo-Prompt (#290), added later, from BLADE 1.3.0
with both methods merged (branch commits e00bcdd and bedd0fe), with the
same LLM settings as the runs above:

| Config | Results folder | What |
|---|---|---|
| `configs/leaderboard-qwen3.8-27b-atlas-1e-{4,5,3,1}.yml` | `leaderboard-qwen3.8-27b-atlas-1e-{4,5,3,1}` | ATLAS (named ATLAS-small in the raw data: initial archive 20 instead of 50) on the 28 problems, split into four groups by the scale of the fitness (the deduplication threshold, see `methods.json`). |
| `configs/leaderboard-qwen3.8-27b-hifo-prompt.yml` | `leaderboard-qwen3.8-27b-hifo-prompt` | HiFo-Prompt on the 28 problems, defaults. |
| `configs/leaderboard-mistral-small-4-{atlas-1e-*,hifo-prompt}.yml` | `leaderboard-mistral-small-4-{atlas-1e-*,hifo-prompt}` | The same for Mistral Small 4. |
| `configs/leaderboard-inkling-2-mini-{atlas-1e-*,hifo-prompt}.yml` | `leaderboard-inkling-2-mini-{atlas-1e-*,hifo-prompt}` | The same for Inkling 2 Mini. |

ATLAS runs its embedding model on the CPU (`embedding_device: cpu`),
since the GPUs are full with vLLM. Neither method was run with Qwen3.8-27B
with thinking.

For every LLM the leaderboard's LLaMEA is the LLaMEA-5+5 configuration (an
elitist (5+5) strategy with the refine, new and simplify operators); the
(4+12) runs stay in the raw data. `scripts/` holds the run scripts
(`start_vllm.sh`, `start_vllm_qwen.sh` and `start_vllm_inkling.sh` start the
servers of Mistral, Qwen with thinking and Inkling; `run_full.sh` runs a
config).

Run one with `uv run iohblade run leaderboard/configs/<config>.yml` (see
the [YAML experiments guide](https://xai-liacs.github.io/BLADE/yaml_experiments.html)).
`output_dir` is relative to the config file, so every experiment writes its
results folder to `leaderboard/results/`.

The LLaMEA methods in these configs set `static_check: null`. The published
runs predate LLaMEA's static check, which BLADE's `llamea` method turns on by
default since llamea 1.7.0, so the configs keep it off to reproduce (and
`--extend`) them.

One correction to the raw results: in `leaderboard-qwen3.8-27b-thinking`,
three candidates of `run-EoH-qwen3.8-27b-thinking-fourier_uncertainty_C4-2`
(evaluations 47, 62 and 159) exploited an evaluator bug at a triple root
(score 0.1955, below the proven lower bound). They are rescored with the
fixed evaluator (XAI-liacs/BLADE#288) to 1.529; the original `log.jsonl` and
`progress.json` are kept next to them as `*.before-fourier-fix`.

## Build the page

The raw results (all eleven original folders, in three archives; the fifteen ATLAS and HiFo-Prompt folders are not yet uploaded) are on Zenodo:
[doi:10.5281/zenodo.25082696](https://doi.org/10.5281/zenodo.25082696). Requires numpy, scipy and pyyaml (all
installed with BLADE). With the result folders in `leaderboard/results/`, where
the configs write them (unpack the Zenodo archives' `results/` folders there):

```bash
uv run python leaderboard/build_leaderboard.py \
  leaderboard/results/leaderboard-qwen3.8-27b \
  leaderboard/results/leaderboard-qwen3.8-27b-evalfix \
  leaderboard/results/leaderboard-qwen3.8-27b-methods \
  leaderboard/results/leaderboard-qwen3.8-27b-hpo \
  leaderboard/results/leaderboard-mistral-small-4 \
  leaderboard/results/leaderboard-mistral-small-4-hpo \
  leaderboard/results/leaderboard-mistral-small-4-llamea55 \
  leaderboard/results/leaderboard-qwen3.8-27b-thinking \
  leaderboard/results/leaderboard-inkling-2-mini \
  leaderboard/results/leaderboard-inkling-2-mini-hpo \
  leaderboard/results/leaderboard-inkling-2-mini-reevo-lhns \
  leaderboard/results/leaderboard-qwen3.8-27b-atlas-1e-4 \
  leaderboard/results/leaderboard-qwen3.8-27b-atlas-1e-5 \
  leaderboard/results/leaderboard-qwen3.8-27b-atlas-1e-3 \
  leaderboard/results/leaderboard-qwen3.8-27b-atlas-1e-1 \
  leaderboard/results/leaderboard-qwen3.8-27b-hifo-prompt \
  leaderboard/results/leaderboard-mistral-small-4-atlas-1e-4 \
  leaderboard/results/leaderboard-mistral-small-4-atlas-1e-5 \
  leaderboard/results/leaderboard-mistral-small-4-atlas-1e-3 \
  leaderboard/results/leaderboard-mistral-small-4-atlas-1e-1 \
  leaderboard/results/leaderboard-mistral-small-4-hifo-prompt \
  leaderboard/results/leaderboard-inkling-2-mini-atlas-1e-4 \
  leaderboard/results/leaderboard-inkling-2-mini-atlas-1e-5 \
  leaderboard/results/leaderboard-inkling-2-mini-atlas-1e-3 \
  leaderboard/results/leaderboard-inkling-2-mini-atlas-1e-1 \
  leaderboard/results/leaderboard-inkling-2-mini-hifo-prompt \
  --exclude-method "qwen3.8-27b | LLaMEA" \
  --exclude-method "mistral-small-4 | LLaMEA" \
  --rename "LLaMEA-5+5=LLaMEA" \
  --rename "ATLAS-small=ATLAS" \
  -o leaderboard/build
cp leaderboard/build/leaderboard.html docs/_extra/leaderboard/index.html
cp leaderboard/build/metrics.csv docs/_extra/leaderboard/metrics.csv
```

The order of the folders matters: a later folder replaces the earlier
folders' runs of the same method and problem. `--exclude-method` takes a
method name (all LLMs) or `"LLM | method"`; here it leaves out the (4+12)
LLaMEA runs, and `--rename` then shows the (5+5) runs as LLaMEA and the ATLAS-small runs as ATLAS. This reproduces the published
page byte for byte. The build also writes `leaderboard_data.json`, all data
of the page.

## Adding a method or LLM

Run it on the `default` suite with budget 200 and seeds 0-4 (5 runs), add
its results folder to the build command, and describe its configuration in
`methods.json` (keyed by the method's name) or, for an LLM, in `llms.json`
(keyed by the LLM's name in the experiment). The overview ranks the methods
over the LLMs that ran all of them, the other tabs rank them per LLM, and
the *Compare LLMs* tab compares the LLMs on the methods they share. The
anchors are fixed: new
results never change existing normalized scores. A problem whose evaluator
is in doubt can be given `status: under_review` in `anchors.yml`; it is
then shown but left out of the aggregated views and ranks.
