Algorithms in C++, Rust and Go
==============================

By default the LLM writes algorithms in Python. For the BBOB and SBOX-COST
benchmarks (:class:`~iohblade.benchmarks.BBOB_SBOX`) it can write them in
**C++**, **Rust** or **Go** instead. They are compiled and run natively, and
scored with exactly the same AOCC as Python algorithms, so results can be
compared across languages.

.. note::

   Native languages need **Linux** with the compilers installed: ``g++``
   for C++, ``rustc`` and ``cargo`` for Rust (plus ``g++``), ``go`` for Go
   (plus ``g++``). Only :class:`~iohblade.methods.LLaMEA` and
   :class:`~iohblade.methods.RandomSearch` can generate them; combining
   another method with a native problem is reported by
   ``iohblade validate``.

Quick start
-----------

.. code-block:: bash

    uv run iohblade native status    # compilers and what is built
    uv run iohblade native setup     # build IOH and the libraries once (~1 min)

Then set ``language`` on the problem:

.. code-block:: yaml

    problems:
      - type: bbob_sbox
        name: SBOX-rust
        params:
          dims: [5]
          budget_factor: 2000
          language: rust          # python (default), cpp, rust or go

or, with the Python API, ``BBOB_SBOX(language="rust", dims=[5])``.
``examples/configs/multilang_bbob.yml`` is a complete study: LLaMEA and
random search on BBOB and SBOX-COST in all four languages.

What the LLM writes
-------------------

The prompt describes the interface of the language and shows a working
example (a seeded random search). The LLM writes only the algorithm; BLADE
adds a small prelude with the black box:

.. list-table::
   :header-rows: 1
   :widths: 12 44 44

   * - Language
     - The algorithm
     - The black box ``f``
   * - C++17
     - A class with ``MyAlgorithm(int budget, int dim)`` and
       ``void operator()(blade::BlackBox& f)``, registered with
       ``BLADE_REGISTER(MyAlgorithm)``
     - ``f(x)``, ``f.dim()``, ``f.budget()``, ``f.lower()``, ``f.upper()``,
       ``f.best_y()``, ``f.best_x()``, ``f.seed()``
   * - Rust 2021
     - A struct implementing ``Optimizer`` (``new(budget, dim)``,
       ``optimize(&mut self, f: &mut BlackBox)``), registered with
       ``crate::blade_register!(MyAlgorithm);``
     - ``f.call(&x)``, ``f.dim()``, ..., ``f.seed()``
   * - Go
     - A type with ``Optimize(f *BlackBox)`` and
       ``func NewAlgorithm(budget, dim int) Optimizer``
     - ``f.Call(x)``, ``f.Dim()``, ..., ``f.Seed()``

The libraries are a small fixed set, as for Python:

* C++: the standard library and Eigen 3.4.
* Rust: the standard library, ``rand`` 0.8, ``rand_distr`` 0.4 and
  ``nalgebra`` 0.33.
* Go: the standard library and gonum.

They are downloaded once into the native cache (pinned versions); after that
compiling works offline. Each candidate is compiled once and cached by its
code.

Budget, seeds and timing
------------------------

* **Budget:** the number of evaluations, ``budget_factor * dim``, as in
  Python. The evaluation that exceeds it ends the run (a C++ exception, a
  Rust or Go panic); an algorithm that keeps evaluating anyway is stopped
  and told so.
* **Seeds:** each run gets its own seed (``f.seed()``), derived from the
  problem's ``seed`` (default 0) and the function, instance and dimension
  (:func:`iohblade.native.run_seed`). The prompt asks the LLM to seed its
  random number generator with it, so evaluating the same code again gives
  the same fitness. Python algorithms are not seeded.
* **Timing:** only evaluations are a budget. The CPU and wall-clock time of
  every run, its seed and the compile time are recorded for analysis, in
  each solution's metadata in ``log.jsonl``: ``performance_data`` (per run:
  ``auc``, ``cpu_s``, ``wall_s``, ``seed``) and ``build`` (``build_cpu_s``,
  ``build_wall_s``, ``build_cached``). Python solutions also record
  ``cpu_s`` and ``wall_s`` per run. Timings are only comparable on one
  machine; keep ``n_jobs`` fixed and the machine otherwise idle.
  Go candidates run with ``GOMAXPROCS=1``, so the garbage collector does
  not add CPU time on extra threads.
  ``eval_timeout`` only guards against code that hangs.

Feedback for the LLM
--------------------

Compile errors (shortened), exceptions and panics, crashes (for example a
segmentation fault, with the end of the error output), timeouts and budget
violations are returned to the LLM as feedback, like Python tracebacks.

Analysing a study
-----------------

:mod:`iohblade.analysis` reads an experiment folder into one table with a
row per candidate: its language, fitness, failure category (valid, no code,
compile error, runtime error or panic, timeout, budget misuse), code
metrics (lizard, the same for all four languages), LLM tokens, compile time
and the CPU and wall-clock time of its runs.

.. code-block:: python

    from iohblade.analysis import (
        load_candidates, run_summary, category_table, repair_table,
        search_curves, search_auc, compare_groups,
    )

    candidates = load_candidates("results/multilang_bbob")
    category_table(candidates)            # share of each failure per language
    repair_table(candidates)              # valid children after a compile error
    runs = run_summary(candidates)        # best AOCC, tokens and time per run
    auc = search_auc(search_curves(candidates))
    compare_groups(auc, "search_auc", by=["method_name"], reference="python")

Runs in different languages do not share their LLM samples, so
:func:`~iohblade.analysis.compare_groups` compares them unpaired
(Mann-Whitney U, Cliff's delta, a bootstrap confidence interval).
:mod:`iohblade.analysis.families` asks an LLM which algorithm families a
candidate uses. The labels are multi-label (an algorithm that combines
differential evolution with a local search gets both), so
:func:`~iohblade.analysis.label_table` compares how often each family occurs
per language; :func:`~iohblade.analysis.review_sample` and
:func:`~iohblade.analysis.label_agreement` check the labels by hand. See
:doc:`analysis` for the API.

Not supported yet
-----------------

* Hyperparameter tuning (``hpo``, LLaMEA's ``HPO`` and ``variant: hpo``),
  LLaMEA-BO and feature-guided mutation, which rely on Python code.
* IOH Analyzer logs (``ioh_dir``, ``full_ioh_log``).
* Other benchmarks than BBOB / SBOX-COST, and Windows or macOS.

Each of these gives a clear error instead of running.

Setting up a server
-------------------

Native languages need Linux with a C++17 compiler, git, Rust (``cargo``,
``rustc``) and Go 1.24 or newer. BLADE was tested on Ubuntu 24.04 with g++
13.3, Rust 1.97 and Go 1.24, and on Rocky Linux 10.3 with g++ 14.4, Rust
1.101 and the distribution's Go 1.27 (``iohblade check`` and the native
tests pass); the driver also builds with g++ 11.5 on Rocky Linux 9.
Distribution packages of Go and Rust are often too old, so check their
versions and otherwise install them from their own installers.

On Ubuntu:

.. code-block:: bash

    sudo apt-get install -y g++ git curl

On Rocky Linux 9:

.. code-block:: bash

    sudo dnf install -y gcc-c++ git curl

Then, on either, Rust and Go (replace ``amd64`` by ``arm64`` on ARM):

.. code-block:: bash

    curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal
    curl -sSfL https://go.dev/dl/go1.24.7.linux-amd64.tar.gz \
        | sudo tar -C /usr/local -xz
    export PATH="$HOME/.cargo/bin:/usr/local/go/bin:$PATH"

and BLADE's native cache (IOH, the driver and the library sets, fetched
once; evaluations then work offline), followed by a check of the
experiment, which compiles and scores the example of every problem and
prints the compiler versions:

.. code-block:: bash

    uv sync
    uv run iohblade native setup
    uv run iohblade check examples/configs/multilang_bbob.yml

The example study uses Qwen3.8-27B served by vLLM (see :doc:`llm` for one
server per GPU). Start the server before ``iohblade run``:

.. code-block:: bash

    vllm serve Qwen/Qwen3.8-27B-FP8 --served-model-name qwen3.8-27b \
        --port 8435

The native cache lies next to BLADE's environment cache
(``~/.cache/iohblade/native``); set ``IOHBLADE_NATIVE_CACHE`` to put it
elsewhere, and ``IOHBLADE_CXX`` to use another C++ compiler.
``iohblade native clear`` deletes it.
