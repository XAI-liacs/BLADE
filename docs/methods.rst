Methods (API)
=============

This page documents the method implementations exposed in
``iohblade.methods``.

.. automodule:: iohblade.methods
   :members:
   :undoc-members:
   :show-inheritance:

FunSearch
---------

:class:`iohblade.methods.FunSearch` implements FunSearch
(Romera-Paredes et al., *Nature* 625, 2024). Its programs database follows
the `reference code <https://github.com/google-deepmind/funsearch>`__ and the
`LLM4AD port <https://github.com/Optima-CityU/llm4ad>`_:

* **Islands and clusters.** ``num_islands`` independent islands; on each
  island programs with the same score form a cluster.
* **Best-shot prompts.** A prompt shows ``programs_per_prompt`` programs of
  one island as versions, worst first. They are drawn by a softmax over the
  cluster scores, with a temperature that starts at ``temperature_init`` and
  decays linearly over ``temperature_period`` programs; within a cluster,
  shorter programs are preferred. The LLM is asked for the next, improved
  version, and ``samples_per_prompt`` programs are sampled per prompt.
* **Island resets.** Every ``reset_period`` evaluations (default
  ``budget // 5``; ``0`` disables resets) the weaker half of the islands is
  restarted from the best program of a stronger island.

Differences with the reference implementation: a program is a complete
solution (for example a class) rather than one function in a skeleton; the
first program is sampled from the problem prompt; resets are counted in
evaluations, not wall-clock time, so runs are reproducible; and samples are
evaluated one at a time. Exactly ``budget`` solutions are evaluated. Failed
evaluations are not added to the database. Only single-objective problems
are supported.

.. code-block:: yaml

   methods:
     - type: funsearch
       llm: gpt
       budget: 200
       params: {num_islands: 10, programs_per_prompt: 2, samples_per_prompt: 4}

ShinkaEvolve
------------

:class:`iohblade.methods.ShinkaEvolve` implements ShinkaEvolve (Lange et
al., `arXiv:2509.19349 <https://arxiv.org/abs/2509.19349>`_), reimplemented
after the `reference code <https://github.com/SakanaAI/ShinkaEvolve>`__
(version 0.0.8). The ``shinka`` package itself cannot be installed next to
BLADE (it requires ``openai>=2`` and ``google-genai>=2``), and its budget
counts generations rather than evaluations. Each generation:

* **chooses an LLM** with an asymmetric UCB bandit when the LLM is a
  ``provider: multi`` LLM (the reward is a child's improvement over its
  parent and the initial program);
* **samples a parent** from an island's archive programs
  (``parent_selection``: ``weighted`` by default, ``power_law`` or
  ``beam_search``) and **inspirations**
  (``num_archive_inspirations`` + ``num_top_k_inspirations``), shown worst
  first;
* **patches** the parent with a SEARCH/REPLACE diff, a full rewrite (one of
  five prompt variants) or a crossover (``patch_type_probs``, default
  0.6/0.3/0.1); islands without a correct program fix a failed program;
* optionally **rejects candidates that are not novel**
  (``novelty_rejection``): a code embedding more similar than
  ``novelty_threshold`` to a program on the island is rejected, unless the
  LLM judges it meaningfully different;
* optionally adds one of the **meta recommendations** that the LLM writes
  every ``meta_interval`` evaluations from summaries of the new programs.

Differences with the reference implementation:

* **Budget.** Exactly ``budget`` solutions are evaluated, one per
  generation. When no reply can be applied, the code of the last reply is
  evaluated; when every candidate is rejected as not novel, the last one
  is evaluated. Rejected candidates are not evaluated, but their LLM calls
  are logged.
* **Embeddings** use a local character n-gram embedding by default (no
  embedding API, no extra cost); pass ``embedding=`` a function from code
  to a vector in Python to use another.
* **Programs** are complete solutions without EVOLVE-BLOCK markers. Fitness
  is shown with the problem's optimisation direction.
* **Bandit:** the linear reward variant without API-cost awareness, and no
  random temperature per query.
* **No asynchronous jobs:** proposals and evaluations run one at a time.
* **No files written:** nothing is written to disk (ShinkaEvolve writes a
  SQLite database and a folder per generation).

Novelty rejection and meta recommendations are off by default, as in
ShinkaEvolve's packaged defaults; turning them on costs extra LLM calls
(a judge call per similar candidate, and ``meta_interval`` + 2 calls per
update). Only single-objective problems are supported.

.. code-block:: yaml

   llms:
     mix:
       provider: multi
       llms: [gpt, gemini]
   methods:
     - type: shinka_evolve
       llm: mix
       budget: 100
       params:
         num_islands: 2
         novelty_rejection: true
         meta_interval: 10

HiFo-Prompt
-----------

:class:`iohblade.methods.HiFoPrompt` is a port of HiFo-Prompt (Chen et al.,
ICLR 2026, `arXiv:2508.13333 <https://arxiv.org/abs/2508.13333>`_) from the
`authors' code <https://github.com/Challenger-XJTU/HiFo-Prompt>`__ (commit
``e64ce9e``, MIT). It evolves a population with EoH's operators: ``e1`` and
``e2`` create algorithms from several parents, ``m1`` modifies one, ``m2``
changes its parameters and ``m3`` simplifies it. Every prompt also gets:

* **Hindsight:** the ``insights_per_prompt`` design principles with the
  highest utility from a pool of at most ``pool_size``. The LLM distils new
  ones from the best 30% of the population. An insight is credited by how
  good the offspring of its prompts are, and loses utility with every use.
* **Foresight:** a regime (explore, exploit or balance) and a matching
  design directive, chosen from stagnation, progress and the diversity of
  the descriptions.

A run makes ``2 * pop_size`` initial evaluations and then
``len(operators) * pop_size`` per generation, and stops after exactly
``budget``. Extracting insights and replacing missing or duplicate code are
extra LLM calls without an evaluation; they are logged with their tokens. The
``metadata`` of each solution records its insights, directive, regime and the
rule that chose the regime (``regime_rule``). Only single-objective problems
are supported.

**The authors' code differs from the paper**; the port follows the code:

* Insights are extracted with probability 0.8 after each *operator*, not
  after each generation. The recency window (2) and the decay of the pool
  count operators too.
* The similarity of insights divides by the larger word set, not by the
  union (Jaccard), and refuses above 0.7.
* The progress and stagnation counters are updated for every *offspring*,
  while the best fitness only changes between operators. With a population
  larger than one, the progress rule (exploit) therefore never fires, and
  the stagnation rule (explore) applies from the fourth offspring of an
  operator at the latest. With the default population and a budget of 200,
  it chose 65% to 80% of the regimes in runs with simulated scores.
* When no rule applies, the regime is random (25% explore, 25% exploit, 50%
  balance) rather than always balance.
* The diversity rule needs over 70% of the pairs in the population to have
  *identical* descriptions. It never fired in the populations published with
  the authors' code, where the lowest diversity is 0.5. ``regime_rule`` is
  ``low_diversity`` when it does.
* Failed offspring give no credit: the code's penalty for them is never
  reached.
* The authors' example scripts mostly use four processes
  (``exp_n_proc=4``). Each process then works on its own copy of the pool
  and the navigator, so insights are never credited and the counters stay at
  zero. The port does what their code does with one process, its default,
  which is closest to the paper.

**Deviations from the authors' code:**

* The budget counts evaluations instead of generations. The last batch can
  be partial, and nothing is extracted after the last evaluation.
* Maximisation problems are negated; a non-finite fitness is a failed
  evaluation.
* Random choices follow BLADE's run seed, or ``seed``, instead of a fixed
  seed.
* The interface in the prompts and the extraction of code are those of
  BLADE's EoH.
* When five replies in a row have no code, the last reply is evaluated (and
  fails), so it uses budget. LLM errors stop the run.
* When all evaluations failed, a new initial population is generated.
* An operator skipped by ``operator_weights`` adds nothing; the original
  adds the previous operator's offspring again.
* The seed insights and the extraction prompt are problem-neutral. The
  authors' are written for combinatorial optimisation; use ``original`` to
  get them, or pass your own.
* Offspring are generated one at a time. Numba decoration, starting from
  given algorithms, continuing a saved population and other selection
  schemes are not ported.

Fitness is rounded to 5 decimals and only algorithms with distinct fitness
stay in the population, as in the original; the returned solution is chosen
on the exact fitness.

.. code-block:: yaml

   methods:
     - type: hifo_prompt
       llm: gpt
       budget: 200
       params:
         pop_size: 8
         seed_insights: original      # or neutral, or a list
         extraction_prompt: original  # or neutral, or a text with {algorithms}

ATLAS
-----

:class:`iohblade.methods.ATLAS` is a port of the authors'
`code <https://github.com/Danial-Yazdani/ATLAS>`__ (commit ``453da01``, MIT
License) of ATLAS (Yazdani et al., IEEE Transactions on Evolutionary
Computation, 2026, `arXiv:2608.15546 <https://arxiv.org/abs/2608.15546>`_).
Its prompts, operators, selection logic and default hyperparameters are the
original's. ATLAS keeps an archive of at most ``max_archive_size`` valid
algorithms, compared by the cosine similarity of an embedding of their name,
description and code:

* **Initialisation:** 20 algorithms from CREATE (from scratch), then 30 from
  DIVERGE (unlike 3 random earlier ones).
* **Layer 1** refines the elite region, the best algorithm and its 4 nearest
  neighbours: IMPROVE, TUNE and SIMPLIFY 3 times each on the best, with
  probability 0.5, 0.5 and 0.2 on the others, and 5 COMBINEs of the best with
  a neighbour.
* **Layer 2** does the same, with these probabilities and one COMBINE, for
  the best algorithm of each other k-medoids cluster. The number of clusters
  (3 to 10) is the one with the highest silhouette score.
* **Layer 3** works across clusters: for each cluster a COMBINE of 2 cluster
  representatives, a COMBINE of the best with one, and a DIVERGE from the
  best and 2 representatives.
* **Archive update:** of two algorithms with similarity 0.95 or more the
  worse is removed, from 0.90 only if their fitness differs by at most
  ``deduplication_obj_val_threshold`` (0.01). A full archive loses the worse
  of its most similar pairs, but never a member of the elite region.
* **REPAIR:** a failed algorithm is repaired once, with guidance for its kind
  of failure (memory, time-out, constraint violation, runtime error or
  other), and discarded if that fails.

.. code-block:: yaml

   methods:
     - type: atlas              # the paper's setting
       llm: gpt
       budget: 500
     - type: atlas              # scaled for small budgets
       name: ATLAS-small
       llm: gpt
       budget: 200
       params: {initial_archive_size: 20}   # 8 CREATE, 12 DIVERGE

**Small budgets.** The paper uses 500 evaluations. With 200, the default
initialisation takes a quarter of them. ``initial_archive_size: 20`` leaves
more for the search; report such results as a scaled variant, not as ATLAS
with the paper's settings.

**Fitness scale.** The tolerance of 0.01 is absolute and was used for
combinatorial costs. Many BLADE problems have scores between 0 and 1, where
0.01 is a real difference: set ``deduplication_obj_val_threshold`` to what
counts as equal on your problem.

**Problem types.** The paper evaluates combinatorial problems only (FSS,
CVRP, CVRPTW and QAP); on continuous black-box problems ATLAS is untested.
The original's system message also speaks of combinatorial optimization; set
``system_message`` to change it.

**Embedding.** The default is the authors' model,
``Alibaba-NLP/gte-large-en-v1.5``. It needs the ``atlas`` group
(``uv sync --group atlas``), runs locally on a GPU if there is one and is
downloaded (1.7 GB) on first use; on a CPU, a long algorithm takes seconds.
``embedding`` also takes another sentence-transformers model,
``text-embedding-3-small`` or ``text-embedding-3-large`` (with
``OPENAI_API_KEY``), a function from text to a vector (in Python), or
``ngram``: hashed character 3-grams, without a model.

**Similarity thresholds.** 0.95 and 0.90 are the paper's values for the
default model. Another embedding has another scale: with ``ngram`` the defaults
are 0.83 and 0.70, chosen so that as many pairs of algorithms count as similar
as with the default model. They were calibrated on 1545 pairs of algorithms
of the same run, from 15 BLADE leaderboard runs (Qwen3.8 27B, 8 methods,
AlphaEvolve math problems; no BBOB or combinatorial runs). The two embeddings
agree only in part: 47% of the pairs above 0.95 with the default model are also
above the strict ``ngram`` threshold, and 76% for the moderate one. For any
other embedding, set ``deduplication_similarity_threshold_strict`` and
``deduplication_similarity_threshold_moderate`` yourself. In these runs 11% of
the pairs were above 0.95 and 43% above 0.90 with the default model, so on
problems with small fitness differences the tolerance above matters.

Differences with the original:

* **Prompts.** The problem's own prompt is the problem description, and the
  interface comes from its example, which only CREATE shows. The code must
  import its libraries.
* **LLM.** One text message instead of a system message and structured
  output. The prompts still ask for JSON; a reply in BLADE's usual format is
  accepted too. The LLM's own temperature is used (the original sets 1.0).
* **Budget.** Exactly ``budget`` algorithms are evaluated, REPAIR included;
  the original can exceed it during initialisation and by one REPAIR. As in
  the original, a reply without a usable algorithm costs no evaluation. After
  ``max_failed_generations`` (20) such replies or failed LLM calls in a row
  the run stops with an error.
* **Failures.** There is no "partial failure" class, since BLADE reports one
  result per evaluation. Harness errors are not repaired.
* **No valid algorithm** after initialisation: CREATE goes on until there is
  one (the original stops with an error). With 3 algorithms or fewer the
  archive cannot be clustered and only layer 1 runs (idem).
* **Left out:** the token budget, checkpoints, log files, and the validation
  and test evaluation after the search.

Where the authors' code and paper differ, the port follows the code:

* exact fitness ties are resolved by a hash of the code (deduplication) or
  the order in the archive (pruning), not at random;
* pruning skips a pair whose worse algorithm is in the elite region, while
  the paper removes the other algorithm of the pair;
* up to max(4, sqrt(archive size)) clusters are tried, not max(3, ...).

``tests/unit/test_atlas_parity.py`` checks the port against the original: with
the same scripted replies, results, embeddings and seed (3 seeds, 170
evaluations each) both make the same calls with the same references and keep
the same archive. It does not cover the prompts, the embedding model or real
evaluations.

Only single-objective problems are supported.
