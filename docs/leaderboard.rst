Leaderboard
===========

The BLADE leaderboard compares the built-in LLM-driven design methods on
the ``default`` suite: 28 problems, the same budget and the same seeds for
every method, with each LLM. The full, interactive leaderboard ranks the
methods per LLM (or all LLM and method pairs together), compares the LLMs
method by method, and has a page per problem (scores, convergence curves,
failed runs and the best algorithm found, with its lineage) and the complete
configuration of every method.

.. button-link:: leaderboard/index.html
   :color: primary
   :expand:

   :octicon:`trophy` Open the interactive leaderboard

Current results
---------------

Two LLMs: Qwen3.8-27B (``Qwen/Qwen3.8-27B-FP8``) and Mistral Small 4
(``mistralai/Mistral-Small-4-119B-2603-NVFP4``). Budget 200 evaluated
algorithms per run, 5 seeds. AUC@200 is the mean best-so-far normalized
score over the 200 evaluations (1 = the reference value, 0 = the example in
the prompt), averaged over the 28 problems, with a bootstrap 95% confidence
interval. Mean rank: the methods of one LLM ranked per problem on AUC@200,
then averaged.

.. list-table:: Qwen3.8-27B, all 28 problems
   :header-rows: 1
   :widths: 22 14 26 14 14 10

   * - Method
     - Mean rank
     - AUC@200 [95% CI]
     - Valid code
     - Tokens / run
     - Failed runs
   * - LLaMEA-5+5
     - 2.89
     - 0.660 [0.649, 0.670]
     - 67%
     - 1.36M
     - 0
   * - EoH
     - 3.25
     - 0.632 [0.617, 0.648]
     - 75%
     - 1.26M
     - 0
   * - MCTS-AHD
     - 3.54
     - 0.630 [0.610, 0.649]
     - 75%
     - 2.15M
     - 0
   * - FunSearch
     - 4.39
     - 0.602 [0.585, 0.620]
     - 69%
     - 1.50M
     - 0
   * - ShinkaEvolve
     - 4.71
     - 0.593 [0.571, 0.612]
     - 85%
     - 2.46M
     - 0
   * - ReEvo
     - 5.43
     - 0.532 [0.506, 0.558]
     - 79%
     - 1.54M
     - 29
   * - RandomSearch
     - 5.71
     - 0.554 [0.539, 0.571]
     - 59%
     - 0.56M
     - 0
   * - LHNS-VNS
     - 6.07
     - 0.500 [0.479, 0.523]
     - 78%
     - 0.75M
     - 0

.. list-table:: Mistral Small 4, all 28 problems
   :header-rows: 1
   :widths: 22 14 26 14 14 10

   * - Method
     - Mean rank
     - AUC@200 [95% CI]
     - Valid code
     - Tokens / run
     - Failed runs
   * - EoH
     - 2.91
     - 0.477 [0.460, 0.495]
     - 60%
     - 0.50M
     - 0
   * - LLaMEA-5+5
     - 3.27
     - 0.467 [0.449, 0.486]
     - 50%
     - 0.76M
     - 0
   * - RandomSearch
     - 4.43
     - 0.423 [0.404, 0.444]
     - 52%
     - 0.25M
     - 0
   * - MCTS-AHD
     - 4.45
     - 0.418 [0.395, 0.442]
     - 45%
     - 1.59M
     - 0
   * - ReEvo
     - 4.52
     - 0.417 [0.396, 0.439]
     - 69%
     - 1.21M
     - 8
   * - ShinkaEvolve
     - 5.36
     - 0.394 [0.371, 0.419]
     - 63%
     - 3.01M
     - 0
   * - FunSearch
     - 5.39
     - 0.388 [0.364, 0.409]
     - 39%
     - 1.00M
     - 0
   * - LHNS-VNS
     - 5.68
     - 0.366 [0.341, 0.391]
     - 60%
     - 0.65M
     - 0

For both LLMs the differences in mean rank are significant (Friedman test,
p < 10⁻⁶ for Qwen3.8-27B, p = 3.2 × 10⁻⁵ for Mistral Small 4); methods
whose mean ranks differ by less than 1.98 do not differ significantly
(Nemenyi, α = 0.05).

**Comparing the LLMs.** Every method scores lower with Mistral Small 4 than
with Qwen3.8-27B: the mean AUC@200 over the eight methods is 0.419 against
0.588, and the difference per method runs from −0.11 (ReEvo) to −0.22
(FunSearch), significant for each method (Wilcoxon signed-rank over the 28
problems, p < 0.01). Mistral Small 4 also writes less valid code (39-69%
against 59-85%). The order of the methods changes too: EoH leads with
Mistral Small 4, LLaMEA-5+5 with Qwen3.8-27B.

Per problem type (mean rank on AUC@200, best three):

- **BBOB** (5 function groups, 10-D): Qwen3.8-27B: LLaMEA-HPO 1.8,
  ShinkaEvolve 3.0, EoH 4.0. Mistral Small 4: EoH 2.8, LLaMEA-HPO 3.0,
  RandomSearch 3.4. LLaMEA-HPO (LLaMEA with in-the-loop hyper-parameter
  tuning by SMAC) runs only on these problems.
- **AlphaEvolve mathematics** (17 problems): Qwen3.8-27B: LLaMEA-5+5 2.65,
  EoH 3.35, MCTS-AHD 3.71. Mistral Small 4: EoH 2.79, LLaMEA-5+5 3.68,
  ReEvo 4.26.
- **Combinatorial optimisation** (6 problems): Qwen3.8-27B: LLaMEA-5+5
  1.83, MCTS-AHD 2.00, EoH 3.00. Mistral Small 4: LLaMEA-5+5 2.50,
  FunSearch 3.00, EoH 3.83.

Set-up
------

- **LLMs**, both on a local vLLM server with at most 16,384 output tokens:

  - Qwen3.8-27B (``Qwen/Qwen3.8-27B-FP8``): thinking off, temperature 1.0,
    top-k 20, top-p 0.95.
  - Mistral Small 4 (``mistralai/Mistral-Small-4-119B-2603-NVFP4``):
    reasoning off (``reasoning_effort: none``), temperature 0.7, the top of
    Mistral's recommended range without reasoning.

- **Problems:** the ``default`` suite (see :doc:`benchmarks`): 5 BBOB
  function groups in 10-D, 17 AlphaEvolve mathematics problems and 6
  combinatorial problems (Steiner trees, graph colouring, TSP, CVRP).
- **Methods:** the built-in methods (see :doc:`methods_overview`) with their
  default settings. Exceptions: LLaMEA runs as an elitist (5+5) strategy
  with its three default mutation prompts (refine, new, simplify), shown as
  LLaMEA-5+5, and LHNS uses its VNS variant. The leaderboard's *Methods* tab
  lists every parameter as it ran.
- **Budget:** 200 evaluated algorithms per run, 5 seeds (0-4) per method and
  problem.
- **Code:** for Qwen3.8-27B, BLADE with the evaluator fixes of `#261
  <https://github.com/XAI-liacs/BLADE/pull/261>`_ and the method fixes of
  `#263 <https://github.com/XAI-liacs/BLADE/pull/263>`_ (v1.3.0); for
  Mistral Small 4, BLADE main at 8c5b837, where generated code also runs as
  one module (`#273 <https://github.com/XAI-liacs/BLADE/pull/273>`_). The
  problem prompts are the same.
- **LLaMEA (4+12).** Both experiments first ran LLaMEA as a (4+12) strategy
  with a single refine prompt (AUC@200 0.679 with Qwen3.8-27B, 0.434 with
  Mistral Small 4). The leaderboard shows the (5+5) configuration instead;
  the (4+12) runs are in the raw data.

The experiment is an ordinary YAML experiment (:doc:`yaml_experiments`):

.. code-block:: yaml

   experiment: {name: blade-leaderboard-qwen3.8-27b, runs: 5, budget: 200}
   llms:
     qwen3.8-27b:
       provider: openai
       model: qwen3.8-27b
       params:
         base_url: "http://localhost:8435/v1"   # vLLM server
         temperature: 1.0
         extra_body:
           max_tokens: 16384
           chat_template_kwargs: {enable_thinking: false}
   methods:
     - type: llamea
       name: LLaMEA-5+5
       llm: qwen3.8-27b
       params:
         n_parents: 5
         n_offspring: 5
         elitism: true
         operators:
           - {name: refine, weight: 1.0,
              prompt: "Refine the strategy of the selected solution to improve it."}
           - {name: new, weight: 1.0,
              prompt: "Generate a new algorithm that is different from the algorithms you have tried before."}
           - {name: simplify, weight: 1.0,
              prompt: "Refine and simplify the selected solution to improve it."}
     - {type: random_search, name: RandomSearch, llm: qwen3.8-27b}
     - {type: eoh, name: EoH, llm: qwen3.8-27b}
     - {type: reevo, name: ReEvo, llm: qwen3.8-27b}
     - {type: funsearch, name: FunSearch, llm: qwen3.8-27b}
     - {type: lhns, name: LHNS-VNS, llm: qwen3.8-27b, params: {method: vns}}
     - {type: mcts_ahd, name: MCTS-AHD, llm: qwen3.8-27b}
     - {type: shinka_evolve, name: ShinkaEvolve, llm: qwen3.8-27b}
   problems:
     - suite: default
       params: {dim: 10, budget_factor: 2000}

The configurations of both LLMs are in the repository's
``leaderboard/configs/`` folder.

Scoring
-------

**Normalized score.** Each problem's raw score *f* is mapped to
(*f* − example) / (reference − example), clipped below at 0. The example
is the score of the example solution in the problem's prompt; the reference
is AlphaEvolve's 2025 result for the AlphaEvolve problems, otherwise a
proven optimum or the best known value. The anchors are fixed, so adding
methods or LLMs never changes earlier scores. Scores above 1 (better than
the reference) are kept.

**AUC@B.** The mean of a run's best-so-far normalized score over
evaluations 1 to B. Failed evaluations never improve it, and it is 0 before
the first valid algorithm. It rewards finding good algorithms early, not
only the final result.

**Failed runs.** Some ReEvo runs (29 with Qwen3.8-27B, 8 with Mistral
Small 4) stop early because ReEvo finds no two
valid individuals with different scores (``Selection failed``) or no valid
individual at all. These runs are kept as they ended, with their best score
so far, and are marked on the problem pages; they are not rerun.

Reproduce
---------

The experiment configurations, the fixed anchors and the script that builds
the leaderboard from the raw results are in the repository's
`leaderboard/ <https://github.com/XAI-liacs/BLADE/tree/main/leaderboard>`_
folder; its README gives the build command.

Downloads
---------

- `Raw data of the Qwen3.8-27B experiments on Zenodo <https://doi.org/10.5281/zenodo.24820191>`_ (doi:10.5281/zenodo.24820191, 2.4 GB):
  every run's generated algorithms, scores, feedback and full LLM
  conversations, the experiment configurations and logs, and everything
  needed to rebuild the leaderboard.

- `metrics.csv <leaderboard/metrics.csv>`_: every metric
  per LLM, method and problem (AUC, best scores, confidence intervals, valid
  code, tokens, failed runs).
