# Opening the Black-Box Operator: Mechanistic Interpretability for LLM-Driven Algorithm Design

Code for the paper. It contains a copy of the BLADE benchmark toolbox
(`iohblade/`, the Python package `iohblade`) with one addition, a hooked
Hugging Face LLM (`iohblade.llm.HookedLLM`) that records and steers the
residual stream while the model writes algorithms, and the experiments of
the paper (`experiments/mi/`).

## Setup

Python 3.11+, [uv](https://docs.astral.sh/uv/) and a CUDA GPU (one
Qwen3-8B generation process needs about 25 GB).

```bash
uv sync --group dev --group mi
export MI_CACHE=/path/to/cache        # model weights and caches, ~50 GB
source experiments/mi/env.sh
uv run pytest tests/unit/test_hooked_llm.py
```

The models are downloaded from Hugging Face on first use (`Qwen/Qwen3-8B`,
`Qwen/Qwen3-14B`, `google/gemma-3-12b-it`, the Qwen-Scope SAEs and the
transcoders; the exact revisions are listed in the data record's README).

## Data

All generated algorithms, logs, labels, activations and SAE codes are on
Zenodo: [10.5281/zenodo.24558495](https://doi.org/10.5281/zenodo.24558495).
Unzip the three archives in the repository root; they fill
`experiments/mi/*/data/`. The small result files the paper's tables and
figures are made from are in `experiments/mi/*/results/`.

## Experiments

| Paper | Folder | Main scripts |
|---|---|---|
| Sec. 4.1, probes | `experiments/mi/exp01_probing` | `01_generate`, `02_build_dataset`, `03_train_probes`, `06_incremental_value` |
| Sec. 4.2, pre-screen | `experiments/mi/exp01_probing`, `experiments/mi/exp05_steering` | `05_prescreen_generate`, `07_prescreen_analysis`, `09_search_effect`, `10_smoke_test`; `17_prescreen_loop` (Bragg) |
| Sec. 4.3, SAE concepts | `experiments/mi/exp03_concept_features` | `01_validate_saes` to `13_undefined_generality` |
| Sec. 5, counterfactuals and attribution | `experiments/mi/exp02_feedback_attribution` | `03_prepare_counterfactuals` to `06_attribution_graphs` |
| Sec. 6, steering | `experiments/mi/exp05_steering` | `07_corpus`, `08_contrast` (directions); `01_prepare`, `02_generate`, `03_analyze` (single generations); `10_transfer`, `11_transfer_analyze`; `05_llamea`, `06_llamea_analyze`, `13_budget200`, `14_bbob_test`, `16_review_stats` (LLaMEA) |
| Sec. 6.4, confirmation | `experiments/mi/exp05_steering`, `experiments/mi/preregistration` | `run_confirm.sh`, `18_confirm_analyze`, `19_combo_analyze` |

Every experiment folder has a README with the design, the commands and the
results, and an `exp_config.py` with every campaign's settings. The
replications on Qwen3-14B and Gemma-3-12B are the campaigns tagged
`*-qwen3-14b` and `*-gemma-3-12b`; `experiments/mi/cross_model` compares
them. The pre-registrations are in `experiments/mi/preregistration`.

## Licence

MIT (see `LICENSE`).
