Analysing results
=================

An experiment's output folder holds everything a run produced: every
generated algorithm with its code, score, feedback and parent, the
conversation with the LLM, logs and the exact configuration. You can browse
it in the web app, or load it in Python for plots and tables.

What is in the output folder
----------------------------

``<output_dir>/`` holds ``experiment.log``, ``progress.json`` (the status of
every run), ``blade_config/`` (the resolved configuration with secrets
redacted, and copies of custom sources) and one folder per run with:

- ``log.jsonl``: every evaluated algorithm (code, fitness, feedback, parent
  ids);
- ``conversationlog.jsonl``: every prompt and answer;
- ``run.log``, and ``error.txt`` if the run failed;
- ``problem.json``, ``method.json``, ``llm.json``: the configuration of
  each component.

The web app
-----------

.. code-block:: bash

   uv run iohblade-webapp      # or: python -m iohblade.webapp

The app lists the experiments in the subfolders of ``./results`` (relative
to the directory it is started in) that contain a ``progress.json`` file, so
use an ``output_dir`` such as ``results/my-experiment``. It works while an
experiment runs and after it has finished.

.. grid:: 1 1 2 2
   :gutter: 3

   .. grid-item::

      **Monitor** a running experiment: overall progress, and per run the
      evaluations, best score so far and failed evaluations. Under
      *Configuration*, the exact setup including custom code, and the
      experiment log.

      .. image:: blade-working.png
         :alt: The web app showing the progress of a running experiment.
         :width: 100%

   .. grid-item::

      **Compare** finished runs: convergence per method (filter methods
      and problems; *Aggregate runs* shows the mean and spread over seeds),
      the code evolution graph of a run, the best algorithms to download,
      and links to the LLM conversation of every run.

      .. image:: blade-analyze.png
         :alt: The web app comparing methods with convergence plots.
         :width: 100%

**Code evolution graph.** Every dot is a generated algorithm, placed in the
order it was written; curves connect it to its parents, the colour is its
score (violet is worst, mint is best) and the height a property of its code
(token count, complexity or number of parameters). Bigger dots had more
children, hollow dots failed to evaluate, and the best algorithm is ringed
with its ancestry highlighted. It shows *how* a method searched, not only how
well. The *Style* box switches to the ``classic`` graph of earlier versions;
in Python, pass ``style="classic"`` to a plot function, or set it once for all
of them:

.. code-block:: python

   import iohblade.plots

   iohblade.plots.CEG_STYLE = "classic"

In Python
---------

The same results open in Python with :class:`~iohblade.loggers.ExperimentLogger`
in read mode, and :mod:`iohblade.plots` makes the plots and tables:

.. code-block:: python

   from iohblade.loggers import ExperimentLogger
   from iohblade.plots import (
       fitness_table,
       plot_boxplot_fitness,
       plot_convergence,
       plot_experiment_CEG,
       plot_token_usage,
   )

   logger = ExperimentLogger("results/my-experiment", read=True)

   plot_convergence(logger)       # best-so-far per method, mean over seeds
   plot_boxplot_fitness(logger)   # final scores per method and problem
   plot_experiment_CEG(logger)    # code evolution graphs
   plot_token_usage(logger)       # tokens used per method and problem
   fitness_table(logger)          # mean ± std, best in bold (with p-values)

``logger.get_data()`` returns one row per run as a pandas ``DataFrame``, and
``logger.get_problem_data(name)`` every evaluated algorithm of a problem,
for your own analysis. The :doc:`notebooks/visualization_options` notebook
shows the options of each plot.

For continuous problems, :mod:`iohblade.behaviour_metrics` describes how a
generated optimiser searches, for example its exploration and exploitation,
convergence rate and improvement statistics.

Multi-objective problems have a Pareto front plot; see :doc:`fitness`.

Multi-objective optimiser design
--------------------------------

For the multi-objective benchmarks (problem ``multiobjective`` and the
``mo_*`` suites, see :doc:`benchmarks`) each evaluation run stores its
hypervolume and IGD+ curves over the budget and its final non-dominated
front. :mod:`iohblade.mo_analysis` analyses them for the best solution of
every run; the web app shows the same in a *Multi-objective analysis*
section (summary, over the budget, Pareto fronts, attainment).

.. code-block:: python

   from iohblade import mo_analysis as mo

   mo.mo_summary_table(logger, "MO-ZDT", metric="area")   # also final_hv, igd_plus
   mo.plot_mo_anytime(logger, "MO-ZDT", indicator="hv")   # or "igd_plus"
   mo.plot_mo_fronts(logger, "MO-ZDT")                    # 2D, 3D or parallel coordinates
   mo.plot_mo_attainment(logger, "MO-ZDT", "zdt1")        # median attainment surface
   mo.plot_mo_eaf_difference(logger, "MO-ZDT", "zdt1", "LLaMEA", "RandomSearch")

- The summary table gives mean ± std over the runs (each run's value is the
  mean over its evaluation runs), marks the best method with ``*`` and the
  methods that are not significantly worse with ``(=)`` (two-sided
  Mann-Whitney U test). :func:`~iohblade.mo_analysis.mo_runs` returns the
  underlying data.
- All plots use the normalised objective space: 0 is the ideal and 1 the
  nadir point of the reference front, and the hypervolume reference point
  is 1.1.
- Attainment surfaces and EAF differences (computed with `moocore
  <https://multi-objective.github.io/moocore/python/>`_) need 2 objectives.
- COCO's bbob-biobj functions are normalised with COCO's ideal and nadir
  points (reference point 1); they have no reference front, so there is no
  IGD+ for them and the front plots show no reference front.

Export to iohinspector
^^^^^^^^^^^^^^^^^^^^^^

The log keeps a summary of each evaluation run, not every evaluation.
:func:`~iohblade.mo_analysis.export_iohinspector` re-runs the best solution
of every run, with the same seeds and every improving evaluation recorded,
and writes an `iohinspector <https://github.com/IOHprofiler/IOHinspector>`_
dataset (format v1, one column per objective) for its anytime-indicator,
Pareto-front and EAF analyses. It needs ``uv sync --group multiobjective``.

.. code-block:: python

   import numpy as np
   import iohinspector as ih
   from iohinspector.indicators import HyperVolume
   from iohinspector.metrics.multi_objective import get_indicator_over_time_data

   mo.export_iohinspector(logger, "results/mo-zdt-test", "MO-ZDT", instances="test", runs=5)

   manager = ih.DataManager()
   manager.add_dataset("results/mo-zdt-test")
   data = manager.load(monotonic=False, include_columns=["function_name", "algorithm_name"])
   hv = get_indicator_over_time_data(
       data, HyperVolume(np.array([1.1, 1.1])), obj_vars=["raw_y", "y1"], eval_max=60_000
   )

- ``instances="test"`` runs the designed algorithms on the test functions
  (``"training"``, the default, reproduces the experiment's runs);
  ``runs`` sets the number of runs per function.
- The objective values are normalised as BLADE scores them (``normalise=False``
  writes the raw values). Each run's ``reference_point`` and
  ``reference_hypervolume`` descriptors turn iohinspector's hypervolume into
  BLADE's normalised one.
- Only evaluations that are not dominated by an earlier one are written;
  the others change no Pareto-compliant indicator.
- The solutions are evaluated in the problem's isolated environment, as in
  the experiment (``isolated=False`` runs them in this process).
