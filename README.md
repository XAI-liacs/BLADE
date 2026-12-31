<p align="center">
  <img alt="BLADE: Benchmarking LLM-driven Automated Design and Evolution of iterative optimisation heuristics" src="docs/media/blade-banner.png" width="100%">
</p>

> ⭐ If you like this, please give the repo a star – it helps!

<p align="center">
  <a href="https://pypi.org/project/iohblade/"><img src="https://img.shields.io/pypi/v/iohblade?label=PyPI" alt="PyPI version" height="20"></a>
  <a href="https://pypi.org/project/iohblade/"><img src="https://img.shields.io/pypi/dm/iohblade?label=downloads" alt="PyPI downloads per month" height="20"></a>
  <img src="https://img.shields.io/badge/Python-3.11.5+-blue" alt="Python 3.11.5+" height="20">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-green" alt="MIT license" height="20"></a>
  <a href="https://codecov.io/gh/XAI-liacs/BLADE"><img src="https://codecov.io/gh/XAI-liacs/BLADE/graph/badge.svg?token=ZOT67R1TP7" alt="Code coverage" height="20"></a>
  <img src="https://img.shields.io/badge/Maintained%3F-yes-brightgreen.svg" alt="Maintained" height="20">
</p>
<p align="center">
  <a href="https://xai-liacs.github.io/BLADE/"><img src="https://img.shields.io/badge/docs-online-blue" alt="Documentation" height="20"></a>
  <a href="https://xai-liacs.github.io/BLADE/leaderboard.html"><img src="https://img.shields.io/badge/leaderboard-online-orange" alt="Leaderboard" height="20"></a>
  <a href="https://doi.org/10.1145/3712255.3734347"><img src="https://img.shields.io/badge/DOI-10.1145%2F3712255.3734347-blue" alt="DOI of the GECCO 2025 paper" height="20"></a>
  <a href="https://github.com/astral-sh/uv"><img src="https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/uv/main/assets/badge/v0.json" alt="uv" height="20"></a>
  <a href="https://github.com/psf/black"><img src="https://img.shields.io/badge/code%20style-black-000000.svg" alt="Code style: black" height="20"></a>
  <a href="https://pycqa.github.io/isort/"><img src="https://img.shields.io/badge/imports-isort-ef8336.svg" alt="Imports: isort" height="20"></a>
</p>

> [!TIP]
> See also the [Documentation](https://xai-liacs.github.io/BLADE/).

## Table of Contents
- [News](#-news)
- [Introduction](#introduction)
- [Leaderboard](#-leaderboard)
- [Installation](#-installation)
- [Quick Start](#-quick-start)
  - [Using BLADE with a coding agent](#using-blade-with-a-coding-agent)
- [Webapp](#-webapp)
- [AlphaEvolve Benchmarks](#alphaevolve-benchmarks)
- [Contributing](#-contributing)
- [License](#-license)
- [Citation](#-citation)

## 🔥 News

- 2026.12 ✨ **New method: [ATLAS](https://arxiv.org/abs/2608.15546)** (`type: atlas`), a port of the authors' code: quality-diversity search over complete algorithms, guided by embeddings. Try [`examples/configs/atlas.yml`](./examples/configs/atlas.yml).
- 2026.12 ✨ New built-in method **HiFo-Prompt** (`type: hifo_prompt`), ported from the authors' code: EoH-style search with reusable design insights and a search regime in every prompt.
- 2026.12 🏆 **BLADE leaderboard with reasoning LLMs**: Qwen3.8-27B with thinking and Inkling 2 Mini; both score higher than the non-reasoning LLMs with all methods but ReEvo, at 2.4 to 7.1 times the tokens.
- 2026.12 ✨ **BLADE v1.3.0**: the BLADE leaderboard, LLaMEA variants (HPO, BO, SAGE, multi-objective), EoH, ReEvo, MCTS-AHD and LHNS aligned with their reference implementations, and fixed evaluators for the auto-correlation and hexagon packing problems.
- 2026.12 🏆 **BLADE leaderboard with a second LLM**: Mistral Small 4 next to Qwen3.8-27B, with a tab that compares the LLMs method by method.
- 2026.12 🏆 **[BLADE leaderboard](https://xai-liacs.github.io/BLADE/leaderboard.html)**: all built-in methods on the 28 problems of the `default` suite with Qwen3.8-27B, budget 200, 5 seeds; rankings, convergence curves and the best algorithms found.
- 2026.11 ✨✨ **BLADE v1.2.0**: define experiments in YAML, use your own problems and methods without writing an experiment script, and check an experiment before spending LLM time (`iohblade init / validate / check / run`). New built-in methods **FunSearch** and **ShinkaEvolve**, reimplemented to run with any supported LLM.
- 2025.03 ✨✨ **BLADE v0.0.1 released**!


## Introduction
**BLADE** (Benchmark suite for LLM-driven Automated Design and Evolution) provides a standardized benchmark suite for evaluating automatic algorithm design algorithms, particularly those generating metaheuristics by large language models (LLMs). It focuses on **continuous black-box optimization** and integrates a diverse set of **problems** and **methods**, facilitating fair and comprehensive benchmarking.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/media/blade-platform-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="docs/media/blade-platform.png">
  <img alt="The BLADE platform: define an experiment, choose problems, methods and LLMs, run it with isolated evaluation, record everything, and analyse the results." src="docs/media/blade-platform.png" width="100%">
</picture>

**The recommended way to use BLADE is a YAML experiment file and the `iohblade` command.** You describe which LLMs, methods and problems to use (built-in ones by name, your own as a Python file), and BLADE validates the file, smoke-tests it without LLM calls, and runs it:

```bash
uv run iohblade init my-exp                       # starter experiment.yml
uv run iohblade validate my-exp/experiment.yml    # every mistake, with its line number
uv run iohblade check my-exp/experiment.yml       # smoke test, no LLM calls
uv run iohblade run my-exp/experiment.yml         # run (rerun to resume)
```

The Python API remains available for scripting and for building new methods and problems.


### Features

- **Experiments as configuration:** a YAML file and the `iohblade` command (`init`, `validate`, `check`, `run`) replace experiment scripts, including for your own problems and methods.
- **Agent-ready:** a bundled skill (`iohblade skill`) lets coding agents such as Claude Code set up and run experiments for you.
- **Comprehensive Benchmark Suite:** Covers various classes of black-box optimization problems.
- **LLM-Driven Evaluation:** Supports algorithm evolution and design using large language models.
- **Built-In Baselines:** Includes state-of-the-art metaheuristics for comparison.
- **Automatic Logging & Visualization:** Integrated with **IOHprofiler** for performance tracking.

#### Feature Coverage Map

To make feature discovery easier, this table maps the main BLADE features
to the implementation location and corresponding documentation entry.

| Feature | Implementation | Documentation |
|---|---|---|
| Experiments from YAML, `iohblade` command | `iohblade/config/`, `iohblade/cli.py` | `docs/yaml_experiments.rst` |
| Experiment orchestration | `iohblade/experiment.py` | `docs/experiment.rst` |
| Problems and benchmark wrapping | `iohblade/problem.py`, `iohblade/benchmarks/` | `docs/problem.rst`, `docs/benchmarks.rst` |
| Search methods (LLaMEA, LHNS, MCTS-AHD, EoH, ReEvo, Random Search, FunSearch, ShinkaEvolve, HiFo-Prompt, ATLAS) | `iohblade/methods/` | `docs/method.rst`, `docs/methods.rst` |
| LLM provider integration | `iohblade/llm.py` | `docs/llm.rst` |
| Loggers (local, MLflow, Trackio) | `iohblade/loggers/` | `docs/loggers.rst` |
| Baselines | `iohblade/baselines/` | `docs/baselines.rst` |
| Plotting and analysis helpers | `iohblade/plots.py`, `iohblade/behaviour_metrics.py` | `docs/plots.rst`, `docs/behaviour_metrics.rst` |
| Streamlit result browser | `iohblade/webapp.py` | `docs/webapp.rst` |
| Component registry (names of built-in problems, methods, LLMs, loggers) | `iohblade/registry.py` | `docs/registry.rst` |
| Cached evaluation environments | `iohblade/envs.py` | `docs/yaml_experiments.rst` |
| Utility helpers and exceptions | `iohblade/utils.py` | `docs/utils.rst` |

#### Included Benchmark Function Sets

BLADE incorporates several benchmark function sets to provide a comprehensive evaluation environment:

| Name                               | Short Description                                                                                                                         | Number of Functions | Multiple Instances |
|------------------------------------|-------------------------------------------------------------------------------------------------------------------------------------------|---------------------|--------------------|
| **BBOB** (Black-Box Optimization Benchmarking) | A suite of 24 noiseless functions designed for benchmarking continuous optimization algorithms. [Reference](https://arxiv.org/pdf/1903.06396) | 24                  | Yes                |
| **SBOX-COST**                      | A set of 24 boundary-constrained functions focusing on strict box-constraint optimization scenarios. [Reference](https://inria.hal.science/hal-04403658/file/sboxcost-cmacomparison-authorversion.pdf) | 24                  | Yes                |
| **MA-BBOB** (Many-Affine BBOB)     | An extension of the BBOB suite, generating functions through affine combinations and shifts. [Reference](https://dl.acm.org/doi/10.1145/3673908) | Generator-Based     | Yes                |
| **GECCO MA-BBOB Competition Instances** | A collection of 1,000 pre-defined instances from the GECCO MA-BBOB competition, evaluating algorithm performance on diverse affine-combined functions. [Reference](https://iohprofiler.github.io/competitions) | 1,000               | Yes                |
| **HLP** (High-Level Properties)   | Generated benchmarks guided by high-level property combinations (e.g., separable, multimodality). | Generator-Based     | Yes                |

In addition, several real-world applications are included.

**Default suites.** Named sets of problems with fixed settings, for YAML
experiments (`- suite: <name>`): `bbob_groups` (one problem per BBOB function
group, 10-D, instances 1-5 for training and 6-15 for testing), `bbob` (one
problem per BBOB function f1-f24, instances 1-10 for training and 11-30 for
testing), `ma_bbob`, `continuous_bbo`, `alphaevolve_math`, `combinatorial`,
`default` (BBOB groups, AlphaEvolve maths and combinatorial), `quick` and
`full`.
`dim` and `budget_factor` apply to a whole suite. See the
[Default Suites](https://xai-liacs.github.io/BLADE/benchmarks.html#default-suites)
documentation and `examples/configs/default_suites.yml`.

### Real World Benchmarks

| Name | Description |
|------|-------------|
| **Analysis** | |
| Auto-Correlation 1 | Minimise $\max(g) / I^2$ for non-negative signals under fixed discretisation of $[-1/4, 1/4]$. |
| Auto-Correlation 2 | Maximise $L_2^2 / (L_1 · L_\infty)$ for non-negative signals using discrete auto-convolution. |
| Auto-Correlation 3 | Minimise $\max(\|g\|) / I^2$ for real-valued signals with non-zero integral. |
| **AutoML** | |
| AutoML Pipelines | Generate and evaluate machine learning pipelines using scikit-learn. |
| **Combinatorics** | |
| Erdős Minimum-Overlap Problem | Minimise the suprenum overlap integral between complementary measurable functions. |
| Euclidean Steiner Tree Problem | Minimise MST(points + Steiner points) / MST(points) ratio by adding optimal Steiner nodes. |
| Graph Colouring Problem | Minimise the number of colours needed for a colouring nodes of a graph, s.t. no adjacent nodes share same colour. |
| **Fourier** | |
| Fourier Uncertainty Inequality | Minimise uncertainty bound for functions of form $P(x)e^{-πx²}$ under Hermite constraints. |
| **Geometry** | |
| Heilbronn (Unit Triangle) | Maximise the area of smallest triangle formed by 11 points in a unit-area triangle. |
| Heilbronn (Unit Convex Region) | Maximise the area of smallest triangle formed by 13–14 points in a unit-area convex region. |
| Kissing Number (11D) | Maximise number of integer vectors satisfying high-dimensional kissing constraints. |
| Min/Max Distance Ratio | Minimise squared ratio of maximum to minimum pairwise distances (2D/3D variants). |
| Spherical Code | Maximise the minimum pairwise angle among 30 points on a unit sphere. |
| **Kernel Tuner** | |
| Kernel Tuning Benchmark | Evaluate metaheuristics for hardware kernel optimisation under constraints. |
| **Logistics** | |
| Travelling Salesman Problem | Minimise total tour distance visiting each 2D point exactly once. |
| Vehicle Routing Problem | Minimise total travel distance for capacitated vehicles serving weighted customers. |
| **Matrix Multiplication via Tensor Decomposition** | |
| Tensor CP Factorisation | Find smallest CP rank enabling exact matrix multiplication under quantised factors. |
| **Number Theory** | |
| Sums vs Differences | Maximise c(U) measuring imbalance between sumsets and difference sets. |
| **Packing** | |
| Circle Packing | Maximise total packed circle area inside a circular container without overlap. |
| Hexagonal Packing | Minimise area of smallest enclosing hexagon containing disjoint regular hexagons. |
| Rectangle Packing | Pack disjoint circles inside a fixed-perimeter rectangle under containment constraints. |
| Unit Square Packing | Pack disjoint circles inside a unit square while satisfying non-overlap constraints. |


These benchmarks are provided with ready to run instances in
[`run_benchmarks/`](./run_benchmarks), while the reusable benchmark
definitions are organized under [`iohblade/benchmarks`](./iohblade/benchmarks)
by domain (analysis, combinatorics, geometry, matrix multiplication, number
theory, packing, and Fourier). Each domain folder includes a short README that
summarizes the task and instances.

### Included Search Methods

The suite contains the state-of-the-art LLM-assisted search algorithms:

| Algorithm           | Description                                        | Link
|--------------------------|-------------------------------------------------|--------------|
| **LLaMEA** | Large Langugage Model Evolutionary Algorithm                 | [code](https://github.com/nikivanstein/LLaMEA) [paper](https://arxiv.org/abs/2405.20132) |
| **EoH** | Evolution of Heuristics         | [code](https://github.com/FeiLiu36/EoH) [paper](https://arxiv.org/abs/2401.02051) |
| **FunSearch**   | Island-based evolution with best-shot prompts (reimplemented in BLADE, after the LLM4AD port) | [code](https://github.com/google-deepmind/funsearch) [paper](https://www.nature.com/articles/s41586-023-06924-6) |
| **ReEvo**    | Large Language Models as Hyper-Heuristics with Reflective Evolution | [code](https://github.com/ai4co/LLM-as-HH) [paper](https://arxiv.org/abs/2402.01145) |
| **LLM-Driven Heuristics Neighbourhood Search** | LLM-Driven Neighborhood Search for Efficient Heuristic Design | [code](https://github.com/Acquent0/LHNS) [paper](https://ieeexplore.ieee.org/abstract/document/11043025) |
| **Monte Carlo Tree Search** | Monte Carlo Tree Search for Comprehensive Exploration in LLM-Based Automatic Heuristic Design | [code](https://github.com/zz1358m/MCTS-AHD-master/) [paper](https://arxiv.org/abs/2501.08603) |
| **ShinkaEvolve** | Sample-efficient program evolution: islands, weighted parent selection, diff/full/crossover patches, novelty rejection, LLM bandit (reimplemented in BLADE) | [code](https://github.com/SakanaAI/ShinkaEvolve) [paper](https://arxiv.org/abs/2509.19349) |
| **HiFo-Prompt** | EoH-style search with an insight pool (hindsight) and a navigator (foresight) in the prompts (ported to BLADE) | [code](https://github.com/Challenger-XJTU/HiFo-Prompt) [paper](https://arxiv.org/abs/2508.13333) |
| **ATLAS** | Embedding-guided quality-diversity search over complete algorithms in three layers (ported from the authors' code; needs `uv sync --group atlas`) | [code](https://github.com/Danial-Yazdani/ATLAS) [paper](https://arxiv.org/abs/2608.15546) |

### Supported LLM APIs

BLADE supports integration with various LLM APIs to facilitate automated design of algorithms:

| LLM Provider | Description                                                                                                         | Integration Notes                                                                                             |
|--------------|---------------------------------------------------------------------------------------------------------------------|---------------------------------------------------------------------------------------------------------------|
| **Gemini**   | Google's multimodal LLM designed to process text, images, audio, and more. [Reference](https://en.wikipedia.org/wiki/Gemini_%28language_model%29) | Accessible via the Gemini API, compatible with OpenAI libraries. [Reference](https://ai.google.dev/gemini-api/docs/openai) |
| **OpenAI**   | Developer of GPT series models, including GPT-4, widely used for natural language understanding and generation. [Reference](https://openai.com/) | Integration through OpenAI's REST API and client libraries.                                                    |
| **Ollama**   | A platform offering access to various LLMs, enabling local and cloud-based model deployment. [Reference](https://www.ollama.ai/) | Integration details can be found in their official documentation.                                             |
| **Claude**   | Anthropic's Claude models for safe and capable language generation. [Reference](https://www.anthropic.com/) | `Claude_LLM`, via the official `anthropic` Python SDK (2.x). Supports `effort` and server-side refusal `fallbacks`; see [docs/llm.rst](docs/llm.rst). |
| **DeepSeek** | Developer of the DeepSeek family of models for code and chat. [Reference](https://www.deepseek.com/) | Access via OpenAI compatible API at `https://api.deepseek.com`. |
| **LMStudio** | A hardware specialised platform for Apple Silicon, helping you run massive LLMs locally on M1 or better Macs. [Reference](https://lmstudio.ai) | Provides a local OpenAI-compatible server, allowing integration via standard OpenAI client libraries pointed at a localhost endpoint. |
| **MLX_LM** (`Beta`) | A hardware specialised python package for Apple Silicon, helping you run massive LLMs locally on M1 or better Macs. [Reference](https://github.com/ml-explore/mlx-lm) | Used via Python APIs and CLI tools, often integrated into local inference workflows and Apple MLX pipelines. |


### Evaluating against Human Designed baselines

An important part of BLADE is the final evaluation of generated algorithms against state-of-the-art human designed algorithms.
In the `iohblade.baselines` part of the package, several well known SOTA black-box optimizers are imolemented to compare against.
Including but not limited to CMA-ES and DE variants.

For the final validation **BLADE** uses [**IOHprofiler**](https://iohprofiler.github.io/), providing detailed tracking and visualization of performance metrics.


## 🏆 Leaderboard

The [BLADE leaderboard](https://xai-liacs.github.io/BLADE/leaderboard.html) compares the built-in methods on the 28 problems of the `default` suite (BBOB, AlphaEvolve mathematics, combinatorial optimisation) with the same budget (200 evaluated algorithms) and seeds (5), once with each LLM (Qwen3.8-27B, Mistral Small 4, and the reasoning LLMs Qwen3.8-27B with thinking and Inkling 2 Mini). Scores are normalized per problem with fixed anchors (0 = the example in the prompt, 1 = the reference value), so new methods and LLMs can be added without changing earlier results.

AUC@200 over all 28 problems per LLM (– = not run), and in brackets the mean rank among the methods of the same LLM:

| Method | Qwen3.8-27B | Mistral Small 4 | Qwen3.8-27B thinking | Inkling 2 Mini |
|---|---|---|---|---|
| LLaMEA | 0.660 (2.89) | 0.467 (3.27) | 0.726 (1.64) | 0.759 (2.75) |
| EoH | 0.632 (3.25) | 0.477 (2.91) | 0.707 (1.96) | 0.734 (3.57) |
| MCTS-AHD | 0.630 (3.54) | 0.418 (4.45) | – | 0.737 (3.50) |
| FunSearch | 0.602 (4.39) | 0.388 (5.39) | – | 0.709 (4.11) |
| ShinkaEvolve | 0.593 (4.71) | 0.394 (5.36) | – | 0.653 (4.89) |
| ReEvo | 0.532 (5.43) | 0.417 (4.52) | – | 0.114 (8.00) |
| RandomSearch | 0.554 (5.71) | 0.423 (4.43) | 0.693 (2.39) | 0.737 (4.00) |
| LHNS-VNS | 0.500 (6.07) | 0.366 (5.68) | – | 0.675 (5.18) |

Every method scores lower with Mistral Small 4 than with Qwen3.8-27B, and higher with the two reasoning LLMs, which also narrow the gap between the search methods and random search. The exception is ReEvo with Inkling 2 Mini: 125 of its 140 runs end early, because most replies for its initial population spend all output tokens on reasoning and contain no code.

The [interactive leaderboard](https://xai-liacs.github.io/BLADE/leaderboard/index.html) has a page per problem with convergence curves, failed runs and the best algorithm found, and the full configuration of every method. The experiment configurations, anchors and build script are in [`leaderboard/`](leaderboard/); the raw data (all runs, including every generated algorithm and LLM conversation) is on [Zenodo](https://doi.org/10.5281/zenodo.25082696).

## 🎁 Installation

It is the easiest to use BLADE from the pypi package (`iohblade`).

```bash
  pip install iohblade
```
> [!Important]
> The Python version **must** be larger or equal to Python 3.11.5.
> You need an OpenAI/Gemini/Ollama/Claude/DeepSeek API key for using LLM models.

You can also install the package from source using <a href="https://docs.astral.sh/uv/" target="_blank">uv</a> (0.7.19).
make sure you have `uv` installed.

1. Clone the repository:
   ```bash
   git clone https://github.com/XAI-liacs/BLADE.git
   cd BLADE
   ```

2. Install the required dependencies via uv:
   ```bash
   uv sync
   ```

3. *(Optional)* Install additional packages:
   ```bash
   uv sync --group kerneltuner --group dev --group docs
   ```
   This will install additional dependencies for development and building documentation.
   The `docs` group needs Python 3.13 or newer; leave it out with an older Python.
   The (experimental) auto-kernel application is also under a separate group for now.
4. *(Optional)* Intall Support for MLX optimised LLMs:
    ```bash
    uv sync --group dev --group apple-silicon --prerelease=allow
    ```
    Select all the groups required, and append it with `--group apple-silicon --prerelease=allow`, to install
    libraries that enable MLX Optimised LLMs support through `mlx-lm` and `LMStudio`.

## 💻 Quick Start

1. Choose an LLM:
   - **Local, no API key:** install [Ollama](https://ollama.com/) and pull a model,
     e.g. `ollama pull qwen2.5-coder:14b` (the examples below use this one).
   - **Hosted:** obtain an API key from [OpenAI](https://openai.com/), Claude,
     Gemini, or another provider and set it in your environment:
     ```bash
     export OPENAI_API_KEY='your_api_key_here'
     ```

2. Define and run an experiment in YAML (recommended)

    ```bash
    uv run iohblade init my-exp            # starter experiment.yml (+ --template custom-problem / custom-method)
    uv run iohblade validate my-exp/experiment.yml   # checks the configuration, runs nothing
    uv run iohblade check my-exp/experiment.yml      # smoke test without LLM calls
    uv run iohblade run my-exp/experiment.yml        # run (rerun to resume)
    ```

    A configuration names the LLMs, methods and problems. This one uses the
    local Ollama model from step 1; to use OpenAI instead, uncomment the `gpt`
    entry and set `llm: gpt` in the methods:

    ```yaml
    experiment: {output_dir: results/SBOX, runs: 5, budget: 50}
    llms:
      qwen: {provider: ollama, model: "qwen2.5-coder:14b"}
      # gpt: {provider: openai, model: gpt-4o, api_key: "${env:OPENAI_API_KEY}"}
    methods:
      - {type: random_search, name: "RS-{llm}", llm: qwen}
      - {type: llamea, name: "LLaMEA-{llm}", llm: qwen, params: {n_parents: 4, n_offspring: 12, elitism: false}}
    problems:
      - type: bbob_sbox
        name: SBOX_COST
        params: {dims: [5], budget_factor: 2000, specific_group: 1}
    ```

    Your own problems and methods are linked with `type: custom`, `source:` and
    `class:`. See the [YAML guide](https://xai-liacs.github.io/BLADE/yaml_experiments.html),
    the tutorials, and `examples/configs/`.

3. Or use the Python API (for scripting)

    The same experiment written in Python:

    ```python
    import os

    from iohblade.experiment import Experiment
    from iohblade.llm import Ollama_LLM
    from iohblade.methods import LLaMEA, RandomSearch
    from iohblade.benchmarks import BBOB_SBOX
    from iohblade.loggers import ExperimentLogger

    llm = Ollama_LLM("qwen2.5-coder:14b") #qwen2.5-coder:14b, deepseek-coder-v2:16b
    budget = 50 #short budget for testing

    RS = RandomSearch(llm, budget=budget) #Random Search baseline
    LLaMEA_method = LLaMEA(llm, budget=budget, name="LLaMEA", n_parents=4, n_offspring=12, elitism=False) #LLamEA with 4,12 strategy
    methods = [RS, LLaMEA_method]

    problems = []
    # include all SBOX_COST functions with 5 instances for training and 10 for final validation as the benchmark problem.
    training_instances = [(f, i) for f in range(1,25) for i in range(1, 6)]
    test_instances = [(f, i) for f in range(1,25) for i in range(6, 16)]
    problems.append(BBOB_SBOX(training_instances=training_instances, test_instances=test_instances, dims=[5], budget_factor=2000, name=f"SBOX_COST"))
    # Set up the experiment object with 5 independent runs per method/problem. (in this case 1 problem)
    logger = ExperimentLogger("results/SBOX")
    experiment = Experiment(methods=methods, problems=problems, runs=5, show_stdout=True, exp_logger=logger) #normal run
    experiment() #run the experiment, all data is logged in the folder results/SBOX/
    ```

    The same experiment can also be loaded from YAML in Python:
    `Experiment.from_yaml("experiment.yml")`.

### Using BLADE with a coding agent

BLADE ships a skill that teaches coding agents (Claude Code and other agents
that read `SKILL.md` skills) to set up, check and run experiments. Install it
into your project and ask, for example, *"Set up a BLADE experiment that
compares LLaMEA and random search on my problem in `my_problem.py`"*:

```bash
uv run iohblade skill                    # writes .claude/skills/blade/
uv run iohblade skill .agents/skills     # or the skills folder of another agent
```

In a clone of this repository the skill is already available in
`.claude/skills/blade/`.

### Trackio logging

To mirror results to a [Trackio](https://github.com/gradio-app/trackio) dashboard,
install the optional dependency and use ``TrackioExperimentLogger``:

```bash
uv sync --group trackio
```

```python
from iohblade.loggers import TrackioExperimentLogger

logger = TrackioExperimentLogger("my-project")
experiment = Experiment(methods=methods, problems=problems, runs=5, exp_logger=logger)
```

## 🌐 Webapp

After running experiments you can browse them using the built-in Streamlit app:

```bash
uv run iohblade-webapp
```

The app lists available experiments from the `results` directory and shows,
per experiment, the status of every run (best fitness, failed evaluations),
the resolved configuration, the experiment log and convergence plots.

---

## 💻 Examples


Start with `examples/configs/`: YAML experiments on built-in benchmarks and with a custom
problem (`uv run iohblade validate examples/configs/custom_problem.yml`). The `examples`
folder also has Python scripts and notebooks for experiments and visualisations.

---

## 🤖 Contributing

Contributions to BLADE are welcome! Here are a few ways you can help:

- **Report Bugs**: Use [GitHub Issues](https://github.com/XAI-Liacs/BLADE/issues) to report bugs.
- **Feature Requests**: Suggest new features or improvements.
- **Pull Requests**: Submit PRs for bug fixes or feature additions.

Please refer to CONTRIBUTING.md for more details on contributing guidelines.

## 🪪 License

Distributed under the [MIT](https://choosealicense.com/licenses/mit/) License. See `LICENSE` for more information.


## ✨ Citation
If you use BLADE in your research, please cite the following work:

```bibtex
@inproceedings{vanstein2025blade,
  author    = {Niki van Stein and Anna V. Kononova and Haoran Yin and Thomas B{\"a}ck},
  title     = {BLADE: Benchmark suite for LLM-driven Automated Design and Evolution of iterative optimisation heuristics},
  booktitle = {Proceedings of the Genetic and Evolutionary Computation Conference Companion},
  series    = {GECCO '25 Companion'},
  year      = {2025},
  pages     = {2336--2344},
  publisher = {Association for Computing Machinery},
  address   = {New York, NY, USA},
  doi       = {10.1145/3712255.3734347},
  url       = {https://doi.org/10.1145/3712255.3734347}
}
```

The repository also provides a [`CITATION.cff`](./CITATION.cff) file for use with GitHub's citation feature.

-----
Happy Benchmarking with IOH-BLADE! 🚀
