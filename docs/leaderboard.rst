Leaderboard
===========

The BLADE leaderboard compares the built-in LLM-driven design methods on
the ``default`` suite: 28 problems, the same LLM, the same budget and the
same seeds for every method. The full, interactive leaderboard has a page per
problem (scores, convergence curves, failed runs and the best algorithm
found, with its lineage) and the complete configuration of every method.

.. button-link:: leaderboard/index.html
   :color: primary
   :expand:

   :octicon:`trophy` Open the interactive leaderboard

Current results
---------------

Qwen3.8-27B (``Qwen/Qwen3.8-27B-FP8``), budget 200 evaluated algorithms per
run, 5 seeds. AUC@200 is the mean best-so-far normalized score over the
200 evaluations (1 = the reference value, 0 = the example in the prompt),
averaged over the 28 problems, with a bootstrap 95% confidence interval.
Mean rank: methods ranked per problem on AUC@200, then averaged.

.. list-table:: All 28 problems
   :header-rows: 1
   :widths: 22 14 26 14 14 10

   * - Method
     - Mean rank
     - AUC@200 [95% CI]
     - Valid code
     - Tokens / run
     - Failed runs
   * - LLaMEA
     - 2.50
     - 0.679 [0.664, 0.694]
     - 68%
     - 1.37M
     - 0
   * - EoH
     - 3.36
     - 0.632 [0.617, 0.647]
     - 75%
     - 1.26M
     - 0
   * - MCTS-AHD
     - 3.54
     - 0.630 [0.610, 0.648]
     - 75%
     - 2.15M
     - 0
   * - FunSearch
     - 4.43
     - 0.602 [0.586, 0.621]
     - 69%
     - 1.50M
     - 0
   * - ShinkaEvolve
     - 4.79
     - 0.593 [0.571, 0.613]
     - 85%
     - 2.46M
     - 0
   * - ReEvo
     - 5.46
     - 0.532 [0.505, 0.559]
     - 79%
     - 1.54M
     - 29
   * - RandomSearch
     - 5.79
     - 0.554 [0.538, 0.569]
     - 59%
     - 0.56M
     - 0
   * - LHNS-VNS
     - 6.14
     - 0.500 [0.479, 0.523]
     - 78%
     - 0.75M
     - 0

The differences in mean rank are significant (Friedman test, p < 10⁻⁶);
methods whose mean ranks differ by less than 1.98 do not differ
significantly (Nemenyi, α = 0.05).

Per problem type (mean rank on AUC@200, best three):

- **BBOB** (5 function groups, 10-D): LLaMEA-HPO 1.6, ShinkaEvolve 3.0,
  EoH 4.0. LLaMEA-HPO (LLaMEA with in-the-loop hyper-parameter tuning by
  SMAC) runs only on these problems.
- **AlphaEvolve mathematics** (17 problems): LLaMEA 1.94, EoH 3.59,
  MCTS-AHD 3.76.
- **Combinatorial optimisation** (6 problems): MCTS-AHD 2.00, LLaMEA 2.17,
  EoH 2.83.

Set-up
------

- **LLM:** Qwen/Qwen3.8-27B-FP8 on vLLM, thinking off, temperature 1.0,
  top-k 20, top-p 0.95, at most 16,384 output tokens.
- **Problems:** the ``default`` suite (see :doc:`benchmarks`): 5 BBOB
  function groups in 10-D, 17 AlphaEvolve mathematics problems and 6
  combinatorial problems (Steiner trees, graph colouring, TSP, CVRP).
- **Methods:** the built-in methods (see :doc:`methods_overview`) with their
  default settings. Exceptions: LLaMEA runs as a (4+12) strategy and
  LHNS uses its VNS variant. The leaderboard's *Methods* tab lists every
  parameter as it ran.
- **Budget:** 200 evaluated algorithms per run, 5 seeds (0-4) per method and
  problem.
- **Code:** BLADE with the evaluator fixes of `#261
  <https://github.com/XAI-liacs/BLADE/pull/261>`_ and the method fixes of
  `#263 <https://github.com/XAI-liacs/BLADE/pull/263>`_.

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
     - {type: llamea, name: LLaMEA, llm: qwen3.8-27b,
        params: {n_parents: 4, n_offspring: 12, elitism: true}}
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

**Failed runs.** Some ReEvo runs stop early because ReEvo finds no two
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

- `Raw data on Zenodo <https://doi.org/10.5281/zenodo.24820191>`_ (doi:10.5281/zenodo.24820191, 2.4 GB):
  every run's generated algorithms, scores, feedback and full LLM
  conversations, the experiment configurations and logs, and everything
  needed to rebuild the leaderboard.

- `metrics.csv <leaderboard/metrics.csv>`_: every metric
  per method and problem (AUC, best scores, confidence intervals, valid
  code, tokens, failed runs).
