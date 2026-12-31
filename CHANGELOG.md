# Changelog

## Unreleased

### What can change results

Results can differ from v1.3.0 for these reasons; the entries below have the
details.

- **Generated code runs as a module** ([#273](https://github.com/XAI-liacs/BLADE/pull/273)):
  algorithms that failed with a `NameError` on their own functions, classes
  or imports now get a score.
- **Prompts** ([#273](https://github.com/XAI-liacs/BLADE/pull/273),
  [#271](https://github.com/XAI-liacs/BLADE/pull/271)): LLaMEA, EoH and
  ReEvo now see the context a problem adds to its task prompt (the photonics
  problems), and the photonics prompt itself changed.
- **Names and packages for generated code** ([#273](https://github.com/XAI-liacs/BLADE/pull/273)):
  MA-BBOB and photonics provide `ioh`, and MA-BBOB `math`, as their prompts
  say, and every benchmark's evaluation environment has scipy. These
  environments are built again once.
- **LLaMEA's static check** ([#278](https://github.com/XAI-liacs/BLADE/pull/278)):
  code is checked with ruff before it is evaluated and repaired by the LLM;
  the repair calls do not count against the budget. `static_check: null`
  restores the old behaviour.
- **LLaMEA's default operators** (llamea 1.8): without `operators`, LLaMEA
  picks between a *refine*, a *new* and a *simplify* prompt with equal
  probability; before, it only used *refine*. To restore the old behaviour,
  also to extend older runs, set `operators: [{name: refine, prompt: "Refine
  the strategy of the selected solution to improve it."}]`. The `hpo` and
  `bo` variants keep their own operators.
- **Fourier uncertainty** ([#288](https://github.com/XAI-liacs/BLADE/pull/288)): the
  score of a function with a multiple root was sometimes too good.

**Custom problems:** `evaluate()` now runs in an empty temporary working
folder and with a minimal environment
([#273](https://github.com/XAI-liacs/BLADE/pull/273)). A problem that opens
files by a relative path needs an absolute path, and other environment
variables it reads must be listed in `eval_env_passthrough`.

### New

- **ATLAS** ([#291](https://github.com/XAI-liacs/BLADE/issues/291)):
  `iohblade.methods.ATLAS` (`type: atlas`), a port of the authors' code
  (Yazdani et al., IEEE TEVC 2026) with its prompts, operators, selection
  logic and default hyperparameters. An embedding-based archive guides
  CREATE, IMPROVE, TUNE, SIMPLIFY, COMBINE, DIVERGE and REPAIR in three
  layers. `docs/methods.rst` lists every difference with the original and
  the setting for small budgets.
  - New dependency group `atlas` for the default embedding model
    (gte-large-en-v1.5, run locally); `embedding: ngram` needs no model.
    The `methods` group now includes `kmedoids` and `scikit-learn`.
  - Example: `examples/configs/atlas.yml`.

- **HiFo-Prompt** ([#290](https://github.com/XAI-liacs/BLADE/issues/290)):
  `iohblade.methods.HiFoPrompt` (`type: hifo_prompt`), a port of the
  authors' code (Chen et al., ICLR 2026; MIT). An EoH-style search whose
  prompts also contain credited design principles from an insight pool and a
  search regime chosen by a navigator. A test replays a recorded run of the
  original code and compares every prompt. It evaluates exactly `budget`
  solutions, in both optimisation directions. The seed insights and the
  extraction prompt are problem-neutral by default; `seed_insights:
  original` and `extraction_prompt: original` give the authors'. The
  differences between their code and the paper, and those with BLADE, are in
  `docs/methods.rst`. Example: `examples/configs/hifo_prompt.yml`.

- **Multi-objective benchmarks** ([#257](https://github.com/XAI-liacs/BLADE/issues/257),
  [#258](https://github.com/XAI-liacs/BLADE/pull/258)). New problem
  `multiobjective` and suites `mo_quick`, `mo_zdt`, `mo_dtlz` and `mo_wfg`:
  the LLM designs a multi-objective optimiser (BBOB-style interface; `func`
  returns the objective vector, also for a batch of points) for ZDT, DTLZ
  and WFG functions from pymoo, with `budget_factor` × dimension
  evaluations per run (2000, as for BBOB). BLADE records every evaluation and scores
  the area under the normalised hypervolume curve over the budget (moocore;
  reference point 1.1 after normalising with the known front's ideal and
  nadir points; a COCO-style negative distance while no point reaches the
  reference box). Feedback also reports the final hypervolume and IGD+.
- **Multi-objective analysis** ([#257](https://github.com/XAI-liacs/BLADE/issues/257),
  [#259](https://github.com/XAI-liacs/BLADE/pull/259)). Each evaluation run of the
  multi-objective benchmarks now stores its hypervolume and IGD+ curves
  over the budget and its final non-dominated front (normalised, at most
  100 points). New module `iohblade.mo_analysis`: per-run data, a summary
  table (mean ± std, best method, Mann-Whitney U), hypervolume / IGD+ over
  the budget, Pareto fronts against the reference front (2D, 3D or parallel
  coordinates), and attainment surfaces and EAF differences (moocore, 2
  objectives). The web app shows them in a *Multi-objective analysis*
  section.
- **COCO bbob-biobj and iohinspector export** ([#257](https://github.com/XAI-liacs/BLADE/issues/257),
  [#260](https://github.com/XAI-liacs/BLADE/pull/260)). The
  `multiobjective` problem also takes COCO's bi-objective BBOB functions
  (`bbob-biobj_f01_i01_d05`, functions 1-55, instances 1-10), normalised
  with COCO's ideal and nadir points and scored on COCO's log scale: the
  area under `-log10(gap) / 5`, for the gap to COCO's reference
  hypervolume (1 at a gap of 1e-5); new suite `mo_bbob_biobj`: one problem per function (55),
  each designing on instances 1-5 and testing on instances 6-10. `coco-experiment` is added to the evaluation environment
  only when COCO functions are used. `mo_analysis.export_iohinspector`
  re-runs the best solutions with every improving evaluation recorded
  (`record_trajectory`) and writes an iohinspector dataset (format v1, one
  column per objective). New optional dependency group `multiobjective`
  (`coco-experiment`, `iohinspector`).

- **Leaderboard: four LLMs, ten methods**
  ([#276](https://github.com/XAI-liacs/BLADE/pull/276),
  [#287](https://github.com/XAI-liacs/BLADE/pull/287),
  [#296](https://github.com/XAI-liacs/BLADE/pull/296),
  [#298](https://github.com/XAI-liacs/BLADE/pull/298)). Mistral Small 4,
  Inkling 2 Mini and Qwen3.8-27B with thinking (three methods so far) join
  Qwen3.8-27B, and ATLAS and HiFo-Prompt join the methods. LLaMEA is shown
  as a (5+5) strategy with the refine, new and simplify prompts. The page
  opens on an overview with an overall ranking of the methods, and *Compare
  LLMs* compares all LLMs with each other.

### Changes

- **Dependencies updated** ([#286](https://github.com/XAI-liacs/BLADE/pull/286) and
  this release's update of `uv.lock`).
  - llamea 1.8 is now the minimum: three default mutation operators (see
    above), and the variant `sage` is now called `guide`. `variant: sage`
    still works, but without a `name` the method is now called
    `LLaMEA-GUIDE`; set `name: LLaMEA-SAGE` to continue older runs.
  - pandas 3, sentence-transformers 6 and iohinspector 0.4 are now allowed.
    The code evolution graphs failed with pandas 3 when only some candidates
    had a text such as an error; this is fixed. MA-BBOB and AutoML no longer
    depend on BLADE and the evaluation environment having the same pandas
    version (AutoML's environment is built again once). ATLAS's embeddings
    are the same with sentence-transformers 5 and 6.
  - The multi-objective benchmarks need pymoo 0.6.2.1, which corrects the
    Pareto front of WFG2. Its reference hypervolume was about 2% too small
    and varied between runs. Their evaluation environments are built again
    once.
  - Building the documentation (the `docs` group) now needs Python 3.13, for
    Sphinx 9.2 and a docutils without known security issues. BLADE itself
    still supports Python 3.11.

- **New style for code evolution graphs**, in `plot_code_evolution_graphs`,
  `plot_experiment_CEG`, `plotly_code_evolution` and the web app: curved links
  to parents, hollow dots for failed evaluations, the best solution ringed
  with its ancestry highlighted, and a colour bar with the actual fitness
  (violet worst, mint best, also when minimising). The x-axis is the
  evaluation number; the single-run plots used the solution ids.
  `plot_code_evolution_graphs` has new `fitness_limits` and `colorbar`
  arguments; `plot_experiment_CEG` shares one colour scale per problem.
  The previous graph is still available: pass `style="classic"`, set
  `iohblade.plots.CEG_STYLE = "classic"`, or choose it in the web app.

- **Multi-objective benchmark:** the download of a DTLZ Pareto front by pymoo
  is repeated when the server is overloaded, instead of failing the run (by
  pymoo itself since 0.6.2.1).

- **LLaMEA checks generated code before evaluating it, by default**
  (llamea 1.7). BLADE's `llamea` method now sets LLaMEA's new
  `static_check: ruff`: each candidate is checked with ruff's fatal pyflakes
  rules (syntax errors, undefined names, ...), and code that fails is sent
  back to the LLM with the error report, at most `static_check_repairs`
  times (default 2). A candidate that still fails is not evaluated and gets
  the worst fitness.
  - Names a problem defines for generated code are not reported as
    undefined: those bound by its `imports` (`np` by default) and the new
    `Problem.predefined_names` (set by `kerneltuner` for `OptAlg` and the
    other names its evaluation provides). Every built-in problem's example
    passes the check.
  - Repair queries are LLM calls that do not count against `budget`; they
    appear in the run's LLM log and cost. `static_check: null` turns the
    check off, e.g. to compare with or extend runs made before this change;
    `static_check: basic` only compiles the code.
  - The check needs `llamea[lint]>=1.7.1` (which installs ruff; 1.7.1
    passes the code to ruff as UTF-8, which 1.7.0 did not on Windows).

- **Extend runs to a larger budget, and continue unfinished runs**
  ([#272](https://github.com/XAI-liacs/BLADE/issues/272)). `iohblade run
  --extend` (or `Experiment(extend=True)`) continues recorded runs in their
  own folders: finished runs with a smaller recorded budget are extended,
  and unfinished runs continue where they stopped. It works for every
  method: the method starts again with the same seed, and its logged LLM
  calls and evaluations are replayed from the run's logs (new module
  `iohblade.replay`), so nothing is paid twice, and then the run continues
  live. Methods with adaptive parameters can behave slightly differently
  than in the logged run; a warning says so, and what was replayed is
  recorded in `progress.json`. Without `--extend`, a changed budget is
  still refused.

- **Online documentation only for v1.2.0 and later.** The site builds the
  docs of `main` and of releases from v1.2.0 on. Older tags produced
  hundreds of warnings and partly empty API pages (their modules need
  packages that are no longer installed); their docs are no longer
  published.

- **Generated code no longer sees BLADE's environment variables or working
  folder.** The evaluation subprocess got a copy of all environment
  variables, so generated code could read the API keys of the LLMs. It now
  gets only what Python, the numeric libraries, compilers and GPUs need
  (`iohblade.problem.EVAL_ENV_KEEP` and the prefixes in
  `EVAL_ENV_KEEP_PREFIXES`, such as `CUDA`, `OMP_` and `LC_`); a problem
  can pass more with `eval_env_passthrough`. It also runs in a fresh,
  empty temporary working folder, removed afterwards, so files the code
  writes with relative paths no longer end up in the run folder or the
  repository. A custom problem whose `evaluate()` opens files by a path
  relative to the working directory, or reads other environment variables,
  must make the path absolute or list the variable.
- **scipy in every benchmark's evaluation environment.** MA-BBOB,
  BBOB-SBOX, photonics, kernel tuner, TSP, VRP, circle packing, graph
  colouring, Steiner tree, matrix multiplication and sums vs differences did
  not install scipy, so generated code that used it (often
  `from scipy.stats import qmc`) failed with an `ImportError`. They now
  list `scipy>=1.10`. Their evaluation environments are built again once.
- **One way to build the namespace of generated code.** All benchmarks now
  start the generated code from `code_namespace` (in
  `iohblade.misc.prepare_namespace`): the names of the problem's `imports`
  block, which the prompt tells the LLM it may use, and the modules the code
  imports. MA-BBOB and photonics so also provide `ioh` and (MA-BBOB) `math`,
  as their prompts say. Kernel tuner no longer runs generated code in its
  own module globals. The allow-list of `prepare_namespace` is documented as
  what it is, a convenience and not a restriction.

- **Photonics: clearer prompt, and bounds that work both ways**
  ([#271](https://github.com/XAI-liacs/BLADE/pull/271)). Generated algorithms
  often failed on the interface of `func` rather than on the optimisation.
  `func.bounds` now also works as a sequence of `(lower, upper)` pairs, so
  it can be passed to `scipy.optimize.minimize`, and the prompt describes
  the interface of `func`. The Bragg hint names L-BFGS-B instead of BFGS.

### Fixes

- **Fourier uncertainty: sign changes at a multiple root are found**
  ([#288](https://github.com/XAI-liacs/BLADE/pull/288)). Rounding splits a
  multiple root into several close ones, and the evaluator then missed the
  sign change there and returned a smaller root. One candidate scored
  0.1955, below the proven lower bound of about 0.2025; its true score is
  1.529.
- **An LLM reply without text no longer ends the run**
  ([#277](https://github.com/XAI-liacs/BLADE/pull/277)). Reasoning models can
  spend all their output tokens on reasoning and return no content.
  `OpenAI_LLM` now returns an empty reply, which counts as a candidate
  without code, and the run continues.
- **Run properties are logged before the run starts**
  ([#284](https://github.com/XAI-liacs/BLADE/pull/284)), so a run that fails
  also has its configuration files.

- **Code evolution graphs no longer hang on LaTeX in docstrings.**
  `iohblade.misc.ast.analyse_complexity` (used by
  `plot_code_evolution_graphs` and the complexity features) could take hours
  on a candidate with an unclosed triple-quoted string full of backslashes,
  such as truncated LLM output with LaTeX (`\int f(\tau) d\tau`) in its
  docstring: lizard's string pattern backtracks exponentially there. Backslash
  escapes are now neutralised before lizard sees the code; on valid Python
  the features are unchanged (checked on 38,952 generated candidates).

- **Generated code runs as a module.** The evaluators of MA-BBOB,
  BBOB-SBOX, photonics and 16 other benchmarks executed the code with
  separate globals and locals (`exec(code, globals, locals)`), so
  functions, classes and imports defined at the top of the code were
  invisible inside its methods (`NameError`), although such code is valid
  Python. The code now runs in one namespace
  (`iohblade.misc.prepare_namespace.run_as_module`), starting from the
  same names as before. This does not change what the code may do: with
  either form it has the builtins and can import any installed module;
  isolation comes from the evaluation subprocess. Algorithms that failed
  this way now get a score, so failure rates and results can differ from
  earlier versions.
- **LLaMEA, EoH and ReEvo see the whole problem prompt.** They used
  `problem.task_prompt` only and dropped the context a problem adds in
  `get_prompt()`: the description and algorithmic insights of the
  photonics problems. They now use the task prompt with that context
  (`prompt_utils.task_prompt_with_context`), as the other methods already
  did. Prompts of problems that add no context are unchanged.

## v1.3.0 (2026-12-04)

Changes since [v1.2.2](https://github.com/XAI-liacs/BLADE/releases/tag/v1.2.2).
The BLADE leaderboard is now part of the documentation. LLaMEA's
ready-made variants (HPO, BO, SAGE, multi-objective) run in BLADE. EoH,
ReEvo, MCTS-AHD and LHNS were aligned with their reference
implementations, and the auto-correlation and hexagon packing evaluators
can no longer be fooled. Results of these methods and problems can
therefore differ from earlier versions.

### Changes

- **Leaderboard in the documentation.** A new *Leaderboard* page
  (`docs/leaderboard.rst`) summarises the results of the built-in methods
  on the `default` suite with Qwen3.8-27B (budget 200, 5 seeds) and links
  to the interactive leaderboard (`docs/_extra/leaderboard/`, published at
  `leaderboard/index.html`) and its per-problem metrics (`metrics.csv`).
  Linked from the documentation's start page and the README. The
  experiment configurations, anchors, method descriptions and the build
  script (`build_leaderboard.py`) are in `leaderboard/`; the raw data is on
  Zenodo (doi:10.5281/zenodo.24820191).

- **LLM price table checked on 2026-12-03.** Claude Mythos 5.2, 5.1 and 5
  added; Claude Fable 5.1 cache reads, GPT-5.6 Sol and Gemini 4 Carbon/Argon
  repriced; retired `claude-sonnet-4-5`, `gemini-2.5-pro` and
  `gemini-2.5-flash` removed (their calls now cost 0).
- **LLaMEA variants** (#255). The `llamea` method takes `variant`, one of
  LLaMEA 1.6's ready-made configurations: `hpo` (LLaMEA-HPO, `HPO: true`,
  (5+5)), `bo` (LLaMEA-BO, (4+16), crossover 0.6) or `sage` (LLaMEA-SAGE,
  feature-guided mutation). Other `params` override the preset; BLADE still
  sets the prompts, budget and direction. Without a `name` the method is
  called `LLaMEA-<VARIANT>`. `iohblade validate` reports an unknown variant
  with its line, and operator checks use the preset's `n_parents`.
  BLADE now needs `llamea>=1.6.1`.
- **`variant: bo` only runs on black-box optimisation problems** (tagged
  `PrimaryCategories.BBO`, except the auto-correlation construction
  problems); `iohblade validate` and `Experiment` refuse others. Its BO
  requirement (initial design, surrogate model, acquisition function) is
  appended to the problem's task prompt, and `scipy` and `scikit-learn` are
  added to the problem's evaluation environment, for every method compared
  on it.
- **LLaMEA's multi-objective mode works in BLADE** (`variant: mo`, or
  `multi_objective: true`). Before llamea 1.6.1 it replaced BLADE's
  multi-objective scores by the worst value, so such runs silently produced
  no results. It runs on multi-objective problems (tagged
  `ObjectiveType.MULTI_OBJECTIVE`, e.g. `toy_multiobjective`), with the
  objective names from `multi_objective_keys` or the problem's
  `get_config()["config"]["keys"]`; `iohblade validate` and `Experiment`
  refuse other problems. The whole Pareto front is kept in
  `method.pareto_front`; the run's result is the front member with the best
  mean objective.

- **Best-known values updated to current records** (December 2026). The
  AlphaEvolve maths problems still had AlphaEvolve's 2025 values; several
  have since been improved. Only records for exactly the quantity BLADE
  evaluates (same bins, limits and definition), and that BLADE's own
  evaluator reproduces, are used:
  auto-correlation 1 1.5053 -> 1.503953 (600 bins), auto-correlation 2
  0.8962 -> 0.961021, auto-correlation 3 1.4557 -> 1.454038 (400 bins),
  Erdős minimum overlap 0.380924 -> 0.3808586, hexagon packing n=11
  3.930092 -> 3.930075 (AlphaEvolve's packing scored exactly) and n=12
  3.941912 -> 3.9416420663, rectangle packing 2.3658 -> 2.3658323759,
  unit-square packing n=26 2.635 -> 2.6359830849 and n=32 2.937 ->
  2.9395727266, Heilbronn convex region n=14 0.0278 -> 0.0278355805,
  kissing number 11D 593 -> 604, min/max distance ratio 2D 12.889266112 ->
  12.8892299077; Heilbronn triangle n=11 and convex region n=13 get full
  precision (0.0365298899, 0.0309368890), so the seeds no longer look
  better than the best known value. Unchanged: the uncertainty inequality
  (the best value in BLADE's three-term Hermite family), sums vs
  differences (better sets are far outside BLADE's size limits), hexagon
  n=11 records whose coordinates overlap under BLADE's check, and
  min/max distance 3D. The seeds (`use_best`) are still AlphaEvolve's
  configurations.

### Bug fixes

- **Testing BBOB, MA-BBOB and photonics solutions without an `ioh_dir`
  crashed** (`cannot create directories`): the test runs always wrote IOH
  analyzer logs, to an empty folder name by default. They are now only
  written when an `ioh_dir` is given; `BBOB_SBOX(full_ioh_log=True)` needs
  one and says so. Photonics also crashed on `test()` with an `ioh_dir`
  (`Analyzer.reset()` takes no problem in ioh 0.4); its analyzer now logs
  one run per seed.
- **LLaMEA-HPO never tuned anything.** LLaMEA asks for the configuration
  space only when it gets no output format prompt, and BLADE always passes
  the problem's. So with `variant: hpo` or `HPO: true` the LLM was never
  asked for a space, no solution had one, and SMAC never ran. The request
  (`HPO_FORMAT_PROMPT`, in the format BLADE parses) is now added to the
  problem's format prompt when the method uses HPO.
- **Auto-correlation inequalities 1-3: tiny functions no longer score too
  well.** A function with values around 1e-162 made `f * f` underflow, and
  auto-correlation 1 scored 1.0 (best known 1.5053). The evaluators now
  divide `f` by `max|f|` first; the ratios are scale invariant, so normal
  inputs score as before. A function that is zero everywhere is rejected.
- **Hexagon packing: huge angles or coordinates no longer pass
  overlapping hexagons.** At angles or coordinates around 1e17 and above,
  all six vertices of a hexagon rounded to one point, so overlapping
  hexagons passed (a packing of 11 scored 3.36, best known 3.93). The
  evaluator now moves the centres around the origin, reduces the angles
  modulo 60 degrees (the score is invariant to both), and rejects a
  hexagon whose computed sides are not 1.
- **EoH follows the run seed.** EoH calls `random.seed(2024)` on Python's
  global `random` when it starts, so its parent selection was the same for
  every run seed, and with parallel runs it also reset the random state of
  the other methods. BLADE now gives each EoH run its own random generator,
  seeded from the run seed, and ignores EoH's reseed. The new `seed` option
  fixes EoH's choices (`seed: 2024` reproduces EoH's own behaviour).
- **ReEvo's initial population gets its higher temperature.** ReEvo asks
  for the LLM's temperature + 0.3 for its initial population, but BLADE's
  adapter ignored per-call temperatures. It now passes them on, and uses
  the LLM's own temperature as ReEvo's base.
- **Per-call temperatures:** `LLM.query_at_temperature(session,
  temperature)` passes a temperature to providers that accept one
  (OpenAI-compatible, DeepSeek, Gemini, Ollama; see
  `LLM.accepts_temperature`); other providers use their own setting, with
  a warning.
- **MCTS-AHD: progressive widening never happened.** It was decided by a
  helper (dead code in the reference implementation) that treated the root
  and every expanded node as "fully expanded", so the root kept its
  initial children for the whole run and `alpha` had no effect. Every node
  on the selection path now gets a new child when `int(N ** alpha)` exceeds
  its number of children (paper Eq. 4): by e1 at the root, by e2
  elsewhere. The root starts with 0 visits, as in the reference.
  `max_children` now defaults to no cap (it is an optional extra limit).
- **MCTS-AHD: `max_depth` was not used.** The selection now stops at depth
  10 (`max_depth`), and a node there is expanded again even if it has
  children, as in the reference. This also bounds the s1 prompt, which
  holds the whole path, to 10 algorithms.
- **MCTS-AHD: wrong exploration term.** The exploration constant was
  `lambda_0 * evaluations left` (about 20 at the start of a 200-evaluation
  run, against an exploitation term in [0, 1]), and the bonus divided by
  `N` instead of `sqrt(N)`. It is now `lambda_0 * (1 - t / budget)`
  (paper Eq. 7), decaying from 0.1 to 0, with the bonus
  `sqrt(ln(N_parent + 1) / N)`.
- **MCTS-AHD: one LLM failure ended the run.** An LLM error while
  generating a node (for example an empty answer to a too-long s1 prompt)
  left the method and the run stopped early (two runs ended at 99 of 200
  evaluations). Such a failure now uses one evaluation, is logged as a
  failed candidate, and the search continues. Failed candidates are no
  longer added to the tree: as in the reference, they are discarded and
  the operator is tried again (at most 3 tries, each one evaluation).
  Before, an all-failing run grew one ever-deeper chain of failed nodes.
  Each node is now evaluated and back-propagated as soon as it is
  generated, and expansion uses the reference's order (e2, m1 x k,
  m2 x k, s1; s1 is skipped at depth 1).
- **MCTS-AHD starts with 4 nodes** (one i1, three e1), as in the paper and
  the reference, instead of 3 (`initial_node_count`).
- **MCTS-AHD: e1 and e2 prompts use the reference's algorithms.** e2 showed
  up to 5 nodes sampled from depth 1-2 and the best solution, without the
  parent; it now shows one node of the elite set (the `elite_size` = 10
  best nodes with distinct fitness, rank-weighted) followed by the parent,
  as its prompt text already assumed. e1 during progressive widening
  showed all root children; it now draws one random node from each root
  child's subtree, then 2 to `e1_max_parents` (5) of those.
- **LHNS never moved away from its first solution.** It compared the
  candidate object it had sent to the evaluation, not the evaluated one
  that came back, so every candidate looked unevaluated and was rejected;
  all destroy-repair steps started from the initial code. It now uses the
  evaluated candidate.
- **LHNS: one LLM failure ended the run.** After 5 failed tries the
  error left the method. Such a step now uses one evaluation, is logged as
  a failed candidate and is rejected (a non-improving step), and the
  search continues, as in the reference. A failed initial generation is
  tried again within the budget.
- **LHNS: the temperature rose instead of cooling.** It was
  `cooling_rate * t / budget`; it is now `cooling_rate * (1 - (t - 1) /
  budget)`, as in the reference. A worse candidate is accepted with
  probability `exp(-delta / T)` with the relative worsening
  `delta = |f_new - f_cur| / (|f_cur| + 1e-10)`, so acceptance no longer
  depends on the scale of the fitness.
- **LHNS: destruction did not follow the reference.** The VNS ratio cycled
  with the iteration number (every 10th step deleted all code); it now
  starts at `ini_ratio` (0.1), is reset on acceptance and grows by 0.1 per
  rejection up to 1.0, then starts again. Lines are deleted by index, so
  lines with trailing whitespace are deleted too (they never were).
  `ceil(r * n)` lines are drawn with replacement, `def`, `class` and import
  lines are kept and comment lines are always removed. ILS and TS destroy
  with `ini_ratio` and perturb after 10 iterations in a row without
  improvement (ILS asks to modify the best solution so far, TS merges in a
  tabu-table entry), instead of every 10th iteration.
- **MoEH: code similarity compared characters, not programs.** The
  code was passed to codebleu's syntax match as a bare string, where a list
  of references is expected, so single characters were compared and the
  similarity of real programs was about 0. Programs are now compared as a
  whole, which changes MoEH's parent selection. The syntax match also uses
  the installed `tree-sitter-python` grammar instead of downloading one at
  first use (that failed without network access).

## v1.2.2 (2026-11-26)

Changes since [v1.2.1](https://github.com/XAI-liacs/BLADE/releases/tag/v1.2.1).

### Changes

- **LLaMEA 1.5.1; xgboost is no longer installed by default.** BLADE needs
  `llamea>=1.5.1`, which makes xgboost optional: it is only used by
  LLaMEA's `feature_guided_mutation`. Install it with the new dependency
  group, `uv sync --group feature-guidance` (or
  `pip install 'llamea[feature-guidance]'`). With
  `feature_guided_mutation: true` and no xgboost, `iohblade validate` now
  reports the missing package instead of every run failing when it starts.

### Bug fixes

- **EoH evaluated broken code.** EoH's code parser cut every LLM response
  at its last `return` and appended `return f_opt, x_opt`, so classes that
  return anything else (or keep the best in `self.f_opt`) failed with a
  `NameError`; code without a leading `import` also lost its `class` line.
  EoH now evaluates the fenced code block as the LLM wrote it, and takes the
  description from the first `{...}` (or a `# Description:` line). In a
  local trial on 31 problems, 93% of EoH's evaluations failed, against
  about 30% for the other methods.
- **EoH prompts stated the BBOB interface for every problem**
  (`__init__(self, budget, dim)`, `__call__(self, func)` returning
  `f_opt, x_opt`, the `Problem` defaults). When the interface a problem
  declares does not match the class in its example code, EoH's prompts now
  state the example's interface instead (BBOB prompts are unchanged).
- **ReEvo prompts stated the BBOB interface for every problem** too
  ("constructor signature should be `__init__(self, budget, dim)`", "main
  inference signature `__call__(self, func)`"), for 23 of the 28 problems
  of the `default` suite. ReEvo now uses the same check as EoH
  (`prompt_utils.declared_interface_matches`) and states the example's
  interface when the declared one does not match.
- EoH runs in parallel threads (`n_jobs > 1`) each use their own LLM (the
  last run started used to win), and EoH's `EoHrun.jsonl` is written to the
  run's `eoh` folder instead of the shared working directory.

## v1.2.1 (2026-11-26)

Changes since [v1.2.0](https://github.com/XAI-liacs/BLADE/releases/tag/v1.2.0).

### Breaking changes

- **The suite `bbob` is now one problem per BBOB function.** The suite with
  one problem per function group is renamed to `bbob_groups` (5 problems,
  instances 1-5 for training and 6-15 for testing, as before). Experiments
  that used `suite: bbob` for the groups should use `suite: bbob_groups`;
  `suites.bbob()` in Python is now `suites.bbob_groups()`.

### Major changes

- **New suite `bbob`:** one problem per BBOB function f1-f24
  (`BBOB-f<fid>-<dim>d`), instances 1-10 for training and 11-30 for
  testing, 10-D with budget factor 2000; `dim`, `budget_factor`,
  `functions`, `n_train` and `n_test` can be set.
- **New suite `default`:** a cross-domain collection of `bbob_groups`,
  `alphaevolve_math` and `combinatorial` (28 problems).
- `continuous_bbo` now holds `bbob_groups`, `bbob` and `ma_bbob` (30
  problems), and so `full` holds the 24 BBOB functions too (55 problems).
- Registry keys accept hyphens for underscores (`bbob-groups`,
  `continuous-bbo`).

## v1.2.0 (2026-11-26)

Changes since [v1.1.1](https://github.com/XAI-liacs/BLADE/releases/tag/v1.1.1).
Experiments can now be defined in YAML and run with the new `iohblade`
command, including your own problems and methods, with checks and error
reports that point at the cause. Python scripts written for 1.1 keep working;
see "Breaking changes" for the two exceptions.

### Breaking changes

- Python >= 3.11.5 is required (was 3.11), because `llamea>=1.4.3` requires it.
- A run now stops with `HarnessError` after 3 consecutive evaluations that
  fail before the generated code is used (a broken problem or environment),
  instead of spending its whole budget. `problem.max_harness_errors = None`
  restores the old behaviour.
- **No task leakage to the LLM.** BBOB, MA-BBOB and photonics give the
  generated algorithm a `BlackBoxFunction` instead of the IOH problem, so
  `func.optimum` (the optimum itself), the function's name and id and
  `func.reset()` are no longer available; `func(x)`, `func.bounds`,
  `func.meta_data.n_variables` and `func.state` still are. Evaluation
  feedback no longer mentions the best known score (set
  `problem.show_best_known = True` to include it). The prompts no longer name
  the benchmark: MA-BBOB, the BBOB function group titles, the sums vs
  differences "C6" constant and reference, a CVRP mention in the TSP example,
  and the kernel tuner applications are gone; the photonics descriptions now
  describe the instances that are built (they named benchmark instances and
  gave the optimal Bragg structure) and the matrix multiplication prompt
  defines its score.

### Major changes

- **Skill for coding agents:** `iohblade skill [folder]` installs a skill
  (`SKILL.md` and `reference.md`, default `.claude/skills/blade/`) that
  teaches coding agents such as Claude Code to set up, validate, check and
  run BLADE experiments. The repository has a copy in `.claude/skills/blade/`.
- **Documentation** (#194): tutorials for a custom problem and a custom
  method, the YAML guide, and the JSON schema published at
  `https://xai-liacs.github.io/BLADE/experiment.schema.json` for editor
  completion. The README quick start shows the YAML and the Python route.
- **Error reporting and logs** (#193):
  - Importing `iohblade` sets `MLFLOW_DISABLE_AGENT_HINT=1` (unless it is
    already set), so MLflow no longer prints its agent hint on every
    `iohblade` command.
  - Experiments no longer call `logging.disable(logging.CRITICAL)`. All log
    messages, including library output and Python warnings, go to
    `<experiment>/experiment.log`, and each run's messages also go to its
    own `run.log`. Terminal handlers are detached only while the experiment
    runs (`show_stdout=False`). The level is set with
    `Experiment(log_level=...)` or `experiment.log_level` in YAML.
  - The run overview shows the LLM, evaluations used out of budget, the best
    fitness and the failed evaluations by kind: in the generated code, in
    the harness, or by timeout.
  - After the runs, a summary groups failed runs by exception type, gives
    the paths to their tracebacks and error totals, and says what to do
    next.
  - Evaluation environments of all problems are built before any run.
    Failures are reported together (`EnvironmentSetupError`, full output in
    `<experiment>/env-errors/`), and `iohblade run` exits with code 3.
  - `progress.json` entries record `best_fitness`, `error_counts` and
    `last_error`. The web app shows them in a run table, together with the
    resolved configuration, the custom code and `experiment.log`.
- **Smoke tests, starter projects and cached evaluation environments**
  (#192):
  - `iohblade check experiment.yml` builds each problem's evaluation
    environment and evaluates a reference solution through the real
    pipeline (the new `smoke_test_solution` of a problem, or the code in
    its example prompt). It then runs every method briefly with an offline
    LLM replaying that solution. With `--llm`, it also sends one prompt to
    each LLM. The exit code is 1 when a check fails.
  - `iohblade init [dir] --template builtin|custom-problem|custom-method`
    writes a starter experiment that passes `check`.
  - `iohblade run --dry-run` reports how many runs an existing output
    directory has finished, and whether resuming is possible.
  - Evaluation environments are cached and shared between problems with
    the same dependencies (`~/.cache/iohblade/envs`, or
    `IOHBLADE_CACHE_DIR`). Packages are installed with `uv` when available,
    falling back to `pip`; `iohblade cache list|clear` manages the cache.
    Opt out with `experiment.env_cache: false`, `IOHBLADE_ENV_CACHE=0` or
    `problem.env_cache = False`; `Problem.cleanup()` only deletes
    non-cached environments.
  - `experiment.isolated_pythonpath` / `Problem.isolated_pythonpath` expose
    only `iohblade` (not the rest of BLADE's environment) to the
    evaluation.
- **Custom code in YAML experiments** (#191): problems, methods and LLMs
  can be loaded from your own `.py` file or package with `type: custom`
  (`provider: custom`), `source` and `class`. The module is imported under
  its real name, its folder is added to the evaluation environment's
  `PYTHONPATH`, and dependencies come from `dependencies`, a
  `requirements.txt` or a package's `pyproject.toml`. `validate` reports
  missing files, name clashes with installed modules, missing third-party
  imports (with the install command), syntax errors, wrong base classes and
  unimplemented abstract methods. Runs record the resolved configuration
  (secrets redacted) and a copy of the custom code in
  `<output_dir>/blade_config/`, and the source hash in each run's
  `problem.json` / `method.json` / `llm.json`.
- **Experiments from YAML** (#190): an experiment can be defined in a YAML
  file and checked or run with the new `iohblade` command
  (`iohblade validate|run|list|schema`) or `Experiment.from_yaml()` /
  `iohblade.config.load_experiment()`. Components are named by registry key,
  `params` are checked against their constructors, LLMs are defined once and
  methods can be expanded per LLM, problem suites expand into their problems,
  `${env:NAME}` reads secrets from the environment or a `.env` file, and
  `--set key=value` overrides any value. All configuration errors are
  reported together with file, line and column and "did you mean"
  suggestions. See `docs/yaml_experiments.rst` and `examples/configs/`.
  Existing Python scripts are unaffected. `pydantic` and `pyyaml` are now
  explicit dependencies (they were already installed through other
  packages). LLaMEA `operators` can be given as mappings with the fields
  of `llamea.Operator` (`prompt`, `name`, `weight`, `number_of_parents`).
- **FunSearch (#216):** `iohblade.methods.FunSearch` (`type: funsearch`)
  replaces the stub that raised `NotImplementedError`. It reimplements the
  FunSearch programs database (Romera-Paredes et al., Nature 2024), after
  the reference code and the LLM4AD port:
  - islands of programs clustered by score;
  - best-shot prompts with versions ordered worst to best;
  - temperature-scheduled cluster sampling that prefers shorter programs;
  - resets of the weaker half of the islands.

  Resets are counted in evaluations rather than wall-clock time, so runs
  are reproducible. It evaluates exactly `budget` solutions, respects
  `problem.minimisation`, never keeps failed evaluations, and rejects
  multi-objective fitness. Parameters: `num_islands`,
  `programs_per_prompt`, `samples_per_prompt`, `reset_period`,
  `temperature_init`, `temperature_period`. The old class name
  `funsearch` still works.
- **ShinkaEvolve (#217):** `iohblade.methods.ShinkaEvolve`
  (`type: shinka_evolve`), a reimplementation of ShinkaEvolve (Lange et al.,
  2025) after its reference code (version 0.0.8). It includes:
  - islands with a global archive, and weighted, power-law or beam-search
    parent selection;
  - archive and top-k inspirations;
  - diff (SEARCH/REPLACE), full-rewrite (five prompt variants) and
    crossover patches, with a fix mode for islands without a correct
    program;
  - optional migration;
  - optional novelty rejection with a local n-gram embedding and an LLM
    judge;
  - optional meta recommendations;
  - an asymmetric UCB bandit over the LLMs of a `provider: multi` LLM.

  The `shinka` package itself is not used: it conflicts with BLADE's
  `openai` and `google-genai` pins, and its budget counts generations.
  Every generation here ends in exactly one evaluation, so a run evaluates
  exactly `budget` solutions; novelty-rejected candidates use LLM calls but
  no evaluations. Nothing is written to disk.
  Example: `examples/configs/shinka_evolve.yml`.
- FunSearch and ShinkaEvolve prompts include the context a problem adds
  in `get_prompt()` (such as the photonics descriptions and insights), not
  only its `task_prompt` (`iohblade.methods.prompt_utils.task_context`).
  The same applies to MCTS-AHD (all prompts), LHNS (its variation prompts)
  and MoEH, whose mutation and crossover prompts now also start with the
  task description, as in EoH.

- **Default benchmark suites:** new suites in `iohblade.benchmarks.suites`,
  registered for YAML (`- suite: <name>`):
  - `bbob`: one BBOB problem per function group (5 problems). Instances 1-5
    of each function are for training and 6-15 for testing.
  - `ma_bbob`: MA-BBOB, with instances 0-24 for training and 25-74 for
    testing.
  - `continuous_bbo`: `bbob` and `ma_bbob` together.
  - `alphaevolve_math`: the 17 AlphaEvolve mathematical problems.
  - `combinatorial`: Steiner trees, graph colouring, TSP and CVRP.
  - `quick`: a small cross-domain set.
  - `full`: all of the above, plus circle packing and spherical codes;
    optionally also matrix multiplication.

  `dim` (default 10) and `budget_factor` (default 2000) apply to all
  continuous problems of a suite. Example:
  `examples/configs/default_suites.yml`.
- **Evaluation timeouts:** every built-in problem and suite takes
  `eval_timeout`, with a default of at least 120 s. The AlphaEvolve problems
  default to 600 s (previously a fixed 6000 s), and the combinatorial
  problems to 300 s. MA-BBOB now defaults to 120 s instead of 60 s. In the
  default suites, BBOB and MA-BBOB get 1 ms per function evaluation (at
  least 120 s).
- **Quieter suites:** the AlphaEvolve problems no longer print a banner
  when they are created. The message is logged at DEBUG level on the
  `iohblade.benchmarks` logger.
- **Suite flags:** every AlphaEvolve suite takes `use_best`, which is now
  optional and defaults to `false`. The packing suites used `get_best`;
  that name still works as an alias.
- **`use_best` examples:** with `use_best: true`, the example of every
  AlphaEvolve problem now returns the best known configuration unchanged,
  so the search starts from the best known score. Previously 10 of the 17
  problems (auto-correlation, Erdős, the uncertainty inequality, packing,
  sums versus differences) passed the configuration to the class, but their
  example ignored it and built a naive baseline. The rectangle packing
  example also returns its rectangle (0.977 × 1.023), because the best known
  packing is not in a square.
- **Local models through OpenAI-compatible servers:** `OpenAI_LLM` (`provider:
  openai`) takes `base_url`, so it works with vLLM, SGLang or llama.cpp
  servers. Without an `api_key` it sends `"EMPTY"`. It also takes
  `extra_body`, extra request fields such as vLLM's
  `{"chat_template_kwargs": {"enable_thinking": false}}` for Qwen3, and
  `timeout`. `docs/llm.rst` shows how to run one vLLM server per GPU,
  combined with `provider: multi`.
- **Exact token counts and costs (#187):** the tokens logged per LLM call
  are the ones the provider's API reports (thinking/reasoning and prompt
  cache tokens included) instead of a `tokencost` estimate, which logged 0
  for all current Claude models, many OpenAI and DeepSeek models and every
  local model. Costs come from a dated price table in `iohblade.llm_costs`
  (current Anthropic, OpenAI, Gemini and DeepSeek models; 0 for local and
  unknown models). The `tokencost` dependency (and with it `tiktoken`) is
  removed. Custom `LLM` subclasses can set `self.last_usage` in `_query`;
  otherwise their tokens are estimated at four characters per token.

### Bug fixes

- **A plain `pip install iohblade` could not run any experiment.**
  `iohblade.llm` imports `psutil`, which only came with optional packages
  (smac, distributed); it is now a dependency. And `iohblade.methods`
  imported MoEH, which needs `codebleu` from the optional `methods` group,
  so no method could be imported without that group; MoEH is now optional
  like EoH and ReEvo.
- `sum_vs_difference`: the problem was named `"Problem"`, because its name
  was passed as the `logger` argument, and its reference value was stored as
  `best_score` instead of `best_known`. It is now named
  `sums_vs_differences`, takes `best_known` (`best_score` still works) and
  sets both attributes.
- Graph colouring problems were named after their bare id (for example
  `"1"`); they are now named `graph_coloring-gcol<id>`.
- `SphericalCode` used the fixed name `spherical-code-n30` for any
  `n_points`; it now uses its `n_points`.
- **Optimisation direction (#201).** On minimisation problems (TSP, VRP,
  graph colouring, hexagon packing, ...) a failed evaluation could become
  the best solution:
  - A timeout, crash or exhausted budget scored `-inf` regardless of the
    direction; it now scores the worst value (`Problem.failure_fitness()`:
    `inf` when minimising).
  - RandomSearch, LHNS, EoH, ReEvo and MCTS-AHD never select a failed
    (non-finite) solution as their best. They use the new helper
    `iohblade.fitness.is_better`.
  - EoH and ReEvo returned the fitness with the wrong sign (EoH when
    minimising, ReEvo for negative fitness). ReEvo also crashed on a
    response without code.
  - MCTS-AHD backpropagated the maximum child Q, and ran its UCT selection
    backwards, when minimising. It also treated a score of 0.0 as missing.
  - The MCTS-AHD and MoEH prompts always asked for a "lower" objective
    value; they now state which direction is better.
- **Hyperparameter tuning on BBOB-SBOX, MA-BBOB and Kerneltuner (#221).**
  With `HPO=True` (LLaMEA), these benchmarks generated configuration spaces
  but never used them.
  - **Tuning before scoring:** they now tune each algorithm's
    hyperparameters with SMAC before scoring it, on a fixed subset of the
    training instances, minimising 1 − AOCC (or 1 − score). The incumbent
    is scored like a normal evaluation, recorded in the solution's metadata
    and reused by `test()`.
  - **New options:** `hpo`, `hpo_trials` (BBOB-SBOX 100, MA-BBOB and
    Kerneltuner 50) and `hpo_instances` (12). Tuning makes evaluations
    longer, so raise `eval_timeout` accordingly.
  - **Lighter environments:** their evaluation environments no longer
    install smac, swig and ConfigSpace by default, so they no longer build
    pyrfr.
  - **Also fixed:** MA-BBOB `test()` crashed (`Analyzer.reset()`), and an
    ioh logger could be garbage-collected while still attached.
- **AutoML benchmark and optional hyperparameter tuning (#220).**
  - **AutoML could not be loaded:** it imported smac at module level, and
    smac 2.4.0 fails to import with scikit-learn 1.9. smac is now imported
    only when tuning runs (`iohblade.hpo`), and tuning uses `smac>=2.4.1`,
    which works with scikit-learn 1.9. smac is no longer a required
    dependency of BLADE (optional group `hpo`, for calling
    `iohblade.hpo.run_smac` directly).
  - **Tuning dependencies are optional:** a problem's evaluation
    environment installs `smac>=2.4.1,<2.5` and `ConfigSpace` only when HPO
    is enabled (`Problem.enable_hpo()`, AutoML `hpo=True`).
  - **Automatic enabling:** HPO is turned on for supported problems when a
    method samples configuration spaces (LLaMEA `HPO: true`).
    `iohblade validate` notes this and warns for problems that cannot tune.
  - **Failures are reported clearly:** tuning without smac is a clear
    harness error (`HPOUnavailableError`). A configuration space evaluated
    without HPO uses default hyperparameters, and its feedback says so.
  - **`openml`** is in the `extraproblems` dependency group.
- **Best-known seeds and reference values (#204).** All values were
  checked against the AlphaEvolve paper (Table 3) and its results
  notebook. Results of earlier versions on these benchmarks are not
  directly comparable.
  - **Auto-correlation:**
    - `use_best=True` passed the best-known score instead of the seed, so
      every seeded candidate failed;
    - **auto-correlation 3** now measures C3 = |max f*f| / (∫f)² as in the
      paper (it measured max|f*f|, the different constant C3′); the seed
      scores 1.455643 (best known 1.4557).
  - **Hexagon packing:** the seeds were in degrees and in the notebook's
    outer-hexagon orientation; they are converted (3.930075 and 3.941896).
    The best-known values are now 3.930092 and 3.941912.
  - **Sums vs differences:**
    - the limits are raised to 2048 elements and values up to 2²¹, so the
      AlphaEvolve seed is valid (1.147989, now the best-known value; 1.1584
      belongs to a construction with 54,265 elements);
    - invalid sets gave "cannot access local variable 'e'" as feedback.
  - **Erdős minimum overlap:** step functions of any length are accepted
    (up to 100,000 values). The seed is the full 95-step construction and
    scores 0.3809230.
  - **Fourier uncertainty:** as in AlphaEvolve, the evaluator adds the H12
    coefficient that makes P(0) = 0. The seed scores 0.3520991, and the
    best-known value is 0.3521 (0.3216 came from a different construction).
  - **Min/max distance ratio:** a seed of the wrong length was not dropped.
  - **Matrix multiplication:** 8 rank-table entries were wrong (e.g.
    (2,4,4) was 46, Table 3 gives 26; four targets were below any known
    rank), and (4,4,6) was missing.
- **Smaller fixes (#209).**
  - **`Solution.set_scores`:** `solution.error` stayed empty for exceptions
    raised outside the candidate code (numpy, the benchmark's own checks),
    and kept a stale value when a solution was scored again; the error
    counts in the run overview missed these. It now always records
    `Type: message`.
  - **Error feedback to the LLM** pointed at the wrong line of the
    candidate's code for errors raised in other files.
  - **`aoc_logger(scale_log=False)`** returned a function instead of a
    number.
  - **`wrap_problem`** passed the problem as the solution to functions such
    as `evaluate(solution, logger=None)`. Its `eval_timeout` defaults are
    now consistent (6000 s).
  - **`Solution`:** the default `parent_ids` list was shared between
    solutions, and `from_dict` dropped `task_prompt`.
  - **`MCTS_Node`:** pickling and copying kept the search-tree fields, and
    `parent_ids` is a list. MCTS-AHD evaluates a node without its tree
    links, so the tree is not sent to the evaluation subprocess.
  - **Kerneltuner:**
    - `test()` always crashed;
    - the cache path was hard-coded to a lab path; it now uses `cache_dir`.
  - **`imports` argument:** ignored by BBOB-SBOX, MA-BBOB, Kerneltuner and
    Photonics; it is now used.
  - **AutoML:** `get_config()` crashed without an OpenML task.
  - **TSP:** the feedback always said the best known distance was `inf`.
  - **Euclidean Steiner tree:** the problem name was hard-coded
    (`EucildianSteinerTree-n20`); it is now `EuclidianSteinerTree-n<id>`.
  - **Graph colouring:** the prompt printed the whole node list instead of
    the number of nodes.
  - **`misc.ast`:** `print_results` and `process_file_paths` always raised
    `KeyError`.
  - **`prepare_namespace`:** it crashed on `from x import *`, on relative
    imports and on version-pinned requirements; its docstring no longer
    claims to isolate code (the subprocess does).
- **YAML configuration and CLI (#208).**
  - **Resuming with other settings:**
    - running an existing `output_dir` with fewer or other runs, e.g.
      `--set experiment.runs=1`, printed a traceback after it had already
      archived and overwritten the recorded configuration. It is now a
      configuration error (exit 2) raised before anything is written, with
      what differs and how to proceed;
    - adding runs (more `runs`, seeds, methods or problems) resumes the
      finished runs and starts only the new ones.
  - **Misspelled `params`** for `random_search`, `eoh` and `reevo` are now
    reported; they were silently accepted.
  - **`${env:NAME}` values:** an unquoted value that is exactly one
    `${env:NAME}` now gets its YAML type (number, boolean, list). Quoted
    values and credentials stay strings. `--set` values get the same
    substitution.
  - **`.env` files:** inline comments and quotes ended up in the values;
    they are now read like python-dotenv.
  - **Custom code** edited and loaded again in the same process (notebooks,
    the Python API) is reloaded; the old class was used before.
  - **Encoding:** all configuration files are read and written as UTF-8;
    a non-UTF-8 file is a configuration error.
  - **`resolved.yml`** no longer redacts settings such as `max_tokens` or
    `tokenizer`.
  - **`sources.json`** stores paths relative to the configuration, so a
    moved experiment folder no longer reports changed code.
- **Methods respect their evaluation budget (#206).** Unequal budgets made
  method comparisons unfair.
  - **LHNS:**
    - evaluated `budget + 1` solutions;
    - made 5 LLM calls at initialisation (keeping only the last);
    - in tabu-search mode it never sent the tabu prompt, re-evaluating the
      unchanged solution instead.
  - **EoH:** the generation count assumed one evaluation per individual,
    but EoH evaluates `2·pop_size` at the start and
    `n_operators·pop_size` per generation, about 4x the budget. It now runs
    as many whole generations as fit; the adapter also stops at the budget.
    With a budget smaller than the initial population, `pop_size` is
    reduced with a warning.
  - **MCTS-AHD:** whole expansion rounds were evaluated without checking
    the remaining budget (budget 10 gave 15 evaluations). It now stops
    generating nodes at the budget. `alpha` is documented as currently
    unused.
  - **MoEH:** two budget counters (budget 10 gave 16 evaluations) are
    replaced by one, and the last generation is capped.
- **Experiment runner and loggers (#207).**
  - **MLflow:** any experiment with more than one run crashed ("Run ... is
    already active"), and per-step logs from worker threads went to
    auto-created runs. Every run now gets its own MLflow run through an
    `MlflowClient` and is marked FINISHED or FAILED. The docstring
    recommends a `sqlite:///` tracking URI, since mlflow 3.17 refuses
    `file:` stores.
  - **Parallel runs (`n_jobs > 1`):**
    - one thread-safe stdout/stderr router replaces the per-run
      `redirect_stdout`, which could mix runs' output and leave
      `sys.stdout` replaced afterwards;
    - a warning says that individual seeds are not exactly reproducible
      with thread-parallel runs. `random` is now seeded too.
  - **Captured output** (`log_stdout`) is saved when a run fails; it was
    lost exactly then.
  - **`progress.json`** is written atomically, so an interrupted write no
    longer prevents resuming; an unreadable file gives a clear error.
  - **Trackio:**
    - runs were all named `""`;
    - logging from a method's helper threads failed; each run logger now
      logs through its own run object.
  - **ReEvo** no longer writes its reflection files into the current
    directory. They go to the run folder (`reevo/`), to `output_path`, or
    to a temporary folder.
  - **Resuming with another budget** is refused like resuming with fewer
    runs: finished runs kept their old budget while new runs used the new
    one, so one comparison mixed budgets without a warning. `iohblade run`
    now stops with exit code 2 and lists the runs whose budget changed.
    The budget of a run is the method's own `budget` (falling back to
    `experiment.budget`): it is what `progress.json` records, what the run
    logger enforces (before, a method budget above the experiment budget
    was capped at the experiment budget) and what resuming compares.
  - **Box plots** (`plot_boxplot_fitness`, `plot_boxplot_fitness_hue`)
    raised a `ValueError` when no run of a problem had a valid final
    fitness; such a problem now gets an empty axis marked "No successful
    runs".
  - **`iohblade init` templates** wrote to `output_dir: results`, which
    `iohblade-webapp` does not list (it lists subfolders of `./results`).
    They now use `results/circle-packing`, `results/my-problem` and
    `results/my-method`.
  - **`circle_packing`** was described as "Pack circles in a unit square";
    it packs circles of given radii into a circle.
  - **EoH** no longer writes its populations to `./results` by default.
    Parallel EoH runs shared that folder: they could fail with
    `FileExistsError` and could read another run's best algorithm. Each
    run now uses the run folder (`eoh/`), `output_path`, or a temporary
    folder.
  - **Evaluation-environment shim:** creating the `isolated_pythonpath`
    shim from parallel threads could fail; Windows copies of it are
    refreshed after an upgrade.
  - **`log_configspace`** creates its folder.
- **Plots, web app and analysis (#202).**
  - **Best-so-far direction:** curves, "best" selections and "Top
    Solutions" always maximised. On minimisation problems they showed the
    worst solutions. They now follow the problem's logged direction
    (`ExperimentLogger.get_minimisation`), with an optional `minimisation=`
    override.
  - **Failed evaluations** were replaced by 0 before taking the
    best-so-far, which looked like a perfect score on negative or minimised
    fitness. They are now treated as missing.
  - **Run identity:** runs of one method with several LLMs were merged
    into one curve. Runs are now identified by their folder, and labels
    read `method (llm)` when needed.
  - **Mean curves** of runs with unequal length could go down; each run's
    last best value is now carried forward.
  - **`compare_auc`** follows the direction and treats failures the same
    way.
  - **Web app crashes fixed:**
    - the convergence plot on multi-objective problems;
    - Top Solutions, box plots and `fitness_table` when a run's best
      solution failed;
    - while an experiment is still writing its logs (a half-written last
      line of a `.jsonl` file is now skipped).
  - **Web app auto-refresh** now actually refreshes every 60 s (Streamlit
    >= 1.37).
  - **Plot crashes fixed:**
    - `plot_code_evolution_graphs()` with its default features;
    - the t-SNE fallback.
  - **Other plot fixes:** figures are closed after saving, and the x axis
    of `plot_convergence(separate_lines=True)` starts at 1.
  - **Behaviour metrics:**
    - `compute_behavior_metrics` now uses `bounds` for the exploration
      percentage;
    - `average_distance_to_best_so_far` measures against the best before
      each step, as documented;
    - one-row runs no longer divide by zero.
- **LLM layer (#205).**
  - **Code extraction:** a block in another language before the python
    block (e.g. `bash`) made the prose between them the "code". It now
    takes the first python-tagged block (`python`, `py`, `python3`, also
    with CRLF line endings or a trailing space), else the first untagged
    one.
  - **Class name:** the class name was the first `class` in the code,
    often a helper such as `Particle`. It is now the top-level class that
    no other class uses; a comment like `# helper subclass:` no longer
    matches.
  - **Custom patterns:** `code_pattern`, `name_pattern`, `desc_pattern`
    and `cs_pattern` are now used; they were ignored before.
  - **Gemini:** conversations with more than one message failed, because
    the history used a format google-genai rejects. The error was then
    retried for 150 s.
  - **Retries:** OpenAI/DeepSeek and Gemini no longer retry errors that
    cannot succeed (bad request, authentication, unknown model). OpenAI
    retries keep the requested `temperature`, and a fractional
    `Retry-After` header no longer crashes.
  - **Roles:** RandomSearch and LHNS sent the role `"client"`, which OpenAI
    and Anthropic reject; it is now `"user"`.
  - `sample_solution(..., **kwargs)` passes settings such as `temperature`
    to the provider; it raised `TypeError` before.
  - Prompt tokens are counted in the conversation log; they were always 0.
  - `diff_mode=True` (LLaMEA) now warns, because responses are always
    treated as complete code.
  - Pickling an `MLX_LM_LLM` no longer removes the model from the live
    object, and unpickling an `LMStudio_LLM` works without lmstudio
    installed.
- **Benchmark scores that could be gamed or were wrong (#203).**
  - **Steiner tree:** the fitness is now `steiner_mst / normal_mst`
    (minimised). The old ratio and check were inverted, so real
    improvements were rejected and far-away points scored best.
  - **NaN/inf inputs:** they passed the validity checks of Erdős, graph
    colouring, unit square and rectangle packing, auto-correlation 1–3 and
    matrix multiplication (e.g. a NaN colouring used "1 colour"). They are
    now invalid.
  - **Graph colouring:** colours must also be ints >= 1 for every node.
  - **Toy multi-objective:** the score was whatever the candidate reported.
    The harness now provides the objective (`run(objective, budget)`),
    enforces the budget and scores the values it observed.
  - **Hexagon packing:** the outer side was a lower bound (e.g. 2.02
    instead of 2.31 for 3 hexagons). It is now exact, and the prompt
    states the outer hexagon's orientation.
  - **Min/max distance ratio:** distances are computed without
    cancellation error far from the origin.
  - **Auto-correlation 2:** the integral of (f*f)^2 is exact; an indicator
    function scores 2/3, not 1.
  - **Auto-correlation 3:** the length of f is checked.
  - **Heilbronn triangle:** the points are rescaled with the triangle.
  - **Matrix multiplication:**
    - the rank targets looked up the table with swapped dimensions (27 of
      54 problems had wrong targets); targets are now capped at the naive
      rank;
    - the class named by the solution is used, not the first class.
  - **BBOB-SBOX:** the default test instances are iids 6–15; iid 5 was in
    both training and test.
  - **MA-BBOB and photonics:** going over budget no longer skips the
    remaining instances.
  - **Photonics:**
    - the ellipsometry target is seeded (`reference_seed`, default 42); it
      was random on every evaluation, so ellipsometry scores differ from
      earlier versions;
    - the per-problem AOCC bounds are used, and runs are seeded.
  - **AutoML:**
    - a failed fold counts as the metric's worst value instead of being
      dropped;
    - binary AUC with `predict_proba` no longer fails.
- Every run appeared twice in `progress.json`, and in the run overview and
  web app: the planned entries had no `llm_name`, so the entry a run used
  was added separately. Planned entries now carry `llm_name`, and progress
  files from older versions are cleaned up when an experiment is resumed.
- LLaMEA operators with more than one parent (crossover) crashed with
  llamea 1.4.2 under the default `parent_selection="random"`. BLADE now
  requires `llamea>=1.4.3`, which fixes this, and therefore Python >= 3.11.5
  (llamea 1.4.3's minimum).
- **Built-in example solutions work again** (#192). The example code that
  the built-in problems show the LLM was broken or a skeleton for 17 of 26
  problems: wrong indentation, hyphens in class names, wrong output lengths,
  degenerate points or typos. ToyMultiObjective showed no example at all,
  because the placeholder prompts set by `Problem.__init__` hid its
  class-level prompts. All examples are now simple, valid baselines that
  evaluate to a finite fitness. A test (`test_benchmark_examples.py`) keeps
  it that way, and `iohblade check` can use them as reference solutions.
- `UncertaintyInequality` called `float()` on one-element arrays, which
  NumPy >= 2.5 (installed in the evaluation environment) rejects, so no
  solution could be scored. It now evaluates the polynomial at scalars.
- Evaluation environments of the smac-based benchmarks (BBOB-SBOX, MA-BBOB,
  Kerneltuner, AutoML) could not be built without a system `swig`, needed
  to build `pyrfr`. `swig` is now installed from PyPI first, and the
  environment's scripts folder is on `PATH` while installing.
- The example scripts `run-sbox.py`, `run-mabbob.py`, `run-bbob-logging.py`,
  `run-kerneltuner.py`, `run-kerneltuner-info.py`, `minimal_example.py` and
  `minimal_example_trackio.py` passed `mutation_prompts` to LLaMEA, which
  `llamea>=1.4` no longer accepts, so they failed when a run started. They now
  pass `llamea.Operator` objects as `operators`.

### Minor changes

- **Component registry** (`iohblade.registry`): built-in problems, problem
  suites, methods, LLM providers and loggers can be looked up by a short key
  (`registry.resolve("method", "llamea")`), with `StrEnum`s such as
  `BuiltinProblem` and `LLMProvider`. Targets are imported lazily; a missing
  optional dependency raises `ComponentUnavailableError` with the install
  command, and an unknown key raises `ComponentNotFoundError` with "did you
  mean" suggestions. Custom components can be added with `register_problem`,
  `register_method`, etc. Existing imports are unchanged (#189).
- `Problem.extra_pythonpath`: directories added to `PYTHONPATH` of the
  evaluation subprocess, so problems defined outside the `iohblade` package
  can be unpickled in the evaluation environment (#189).
- **Harness errors** (#189): an evaluation that fails before the problem has
  read `solution.code` (failing `imports` block, a problem class that cannot
  be unpickled, a missing dependency, a bug in `evaluate` before the code is
  used, an environment setup failure inside `Problem.__call__`) is no
  longer reported to the LLM as an
  error in its code. Its feedback starts with "Evaluation harness error", and
  after `Problem.max_harness_errors` (default 3) consecutive harness errors
  the run is stopped with `HarnessError` and recorded as failed, instead of
  spending the remaining budget. Set `problem.max_harness_errors = None` to
  restore the previous behaviour. Errors raised after the code was read are
  handled as before. (`Experiment` still builds each problem's environment
  before starting any run and stops right away if that fails.)

## v1.1.1 (2026-10-22)

Changes since [v1.1.0](https://github.com/XAI-liacs/BLADE/releases/tag/v1.1.0).

### Major changes

- **LLaMEA 1.4.1**. BLADE now depends on `llamea>=1.4.1`.

### Minor changes

- Run names include the LLM model name
  (`{method}-{llm}-{problem}-{seed}`), so runs of the same method and problem
  with different LLMs no longer share a name (#175). `/` and `:` in model
  names are replaced by `-`.
- GPU detection for the LLM hardware info ignores "VGA compatible controller"
  devices, which are often integrated graphics rather than the GPU running the
  LLM (#175).
- `Solution` has a new `operator_id` field, kept through `copy()`,
  `to_dict()`/`from_dict()` and pickling (#174).
- Dependency updates: aiohttp 3.14.4 (#173).

### Bug fixes

- Every LLaMEA (>= 1.4) offspring was scored as an error: the `Operator`
  object stored on the solution could not be unpickled in the evaluation
  subprocess, where LLaMEA is not installed. The operator is now stored as
  text plus `operator_id` (#174).
- Parallel runs (`n_jobs > 1`) that share an evaluation environment could read
  each other's half-written problem pickle or run each other's evaluation
  script, so a solution could be scored with the wrong code. Each evaluation
  now uses unique file names and removes them afterwards (#174).

## v1.1.0 (2026-10-08)

Changes since [v1.0.0](https://github.com/XAI-liacs/BLADE/releases/tag/v1.0.0).

### Major changes

- **Multi-objective optimisation support** (#120). New `iohblade.Fitness` class
  with Pareto-dominance comparisons, dict serialisation and a scalar summary.
  `Solution`, the loggers and the plots handle multi-objective fitness, with a
  new `plot_pareto_front` plot. Adds the `ToyMultiObjective` bi-sphere benchmark
  and a documentation page (`docs/fitness.rst`).
- **New method: MoEH** (Multi-objective Evolution of Heuristics, #157), available
  as `iohblade.methods.MoEH_Method`, with E2/M1/M2 operators and its own
  population management.
- **Database-ready experiment exports** (#146, #166, #167). Every run now writes
  `method.json`, `problem.json` and `llm.json` next to `log.jsonl` and
  `conversationlog.jsonl`. Methods, problems and LLMs expose `get_config()`; LLM
  configs include hardware information. Exports carry SHA-256 hashes so
  configurations can be deduplicated, and new `iohblade.tags` enums (`PrimaryCategories`, `Benchmark`)
  give consistent problem tagging.
- **Automatic optimisation direction** (#160). LLaMEA, EoH, ReEvo, LHNS,
  MCTS-AHD and Random Search read the problem's `minimisation` flag, so
  minimisation problems no longer need method-specific configuration.
- **AutoML benchmark overhaul** (#169).
  - Candidates are scored on an inner validation split of the OpenML train fold
    (`search_eval_mode="inner_val"`, the default). The official test folds are
    used once, for the final score of the returned pipeline. The old behaviour is
    available with `search_eval_mode="official_test"`.
  - Generated code that runs its own CV/HPO search (e.g. `GridSearchCV`) is
    rejected: tuning is done by SMAC and the budget counts evaluations.
  - Optional TabPFN modes (`passive`, `explicit`; off by default).
  - Per-split scores are stored as `search_scores` and `final_scores` (replacing
    `fold_scores`).
  - Error feedback shows the error and the failing line.
- **Core: final evaluation and site packages** (#169). `Experiment` calls
  `problem.final_evaluation(result)` after the search when a problem defines it.
  New `Problem.use_system_site_packages` option (off by default) lets
  evaluations use the packages installed in the host environment.
- **LLaMEA 1.4.0**. BLADE now depends on `llamea>=1.4.0` from PyPI, replacing the
  pinned GitHub commit. This brings the `llamea.operator.Operator` API used by
  the AutoML example runner.

### Minor changes

- Documented the LMStudio and MLX_LM (beta) Apple Silicon backends in the
  README and docs (#152).
- `examples/run-automl.py` uses the LLaMEA operators and adds `--tasks`,
  `--eval-timeout` and `--eval-cpus`, plus DeepSeek, Gemini and OpenAI models
  next to Ollama.
- All benchmark prompts are wrapped in `textwrap.dedent()` (#133).
- `py-cpu-info` moved to the `dev` dependency group; Apple-Silicon-only tests
  are skipped on other platforms.
- Added `CLAUDE.md` with contributor guidance for AI assistants (#124).
- Many dependency updates (Dependabot), including mlflow 3.11, pyarrow 23,
  pillow 12, starlette 1.0, pytest 9 and black 26.

### Bug fixes

- AutoML benchmark prompts were sent to the LLM with 8 spaces of leading
  indentation (#133).
- Evaluation subprocess (#168):
  - The problem pickle was only written once per environment, so later changes
    to the problem were not seen during evaluation.
  - Results larger than the pipe buffer blocked the worker and were reported as
    timeouts; the result is now read before joining the worker.
  - The pip output is shown when installing problem dependencies fails.
- The ConfigSpace was lost after the second pickle, so HPO never ran inside the
  evaluation (#168).
- Exporting the method config failed when LLaMEA `Operator` objects were
  passed (#168).
- Class names were not extracted for classes with several base classes (#168).
- ReEvo seeding failed when the example prompt had text around the code (#168).
- Tags now subclass `str` so they serialise to JSON without conversion.
- Documentation version selector redirected to the wrong path (#121).
