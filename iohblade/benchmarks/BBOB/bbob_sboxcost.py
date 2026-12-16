import inspect
import math
import os
import random
import textwrap
import time
import traceback
from typing import TYPE_CHECKING, Any

import ioh
import numpy as np
import pandas as pd
from ioh import get_problem
from ioh import logger as ioh_logger

from iohblade.benchmarks.blackbox import BlackBoxFunction
from iohblade.hpo import (
    evaluation_config,
    hpo_instance_subset,
    import_smac,
    plain_config,
    run_smac,
    smac_output_dir,
)
from iohblade.languages import get_language
from iohblade.misc.prepare_namespace import code_namespace, run_as_module
from iohblade.problem import BASE_DEPENDENCIES, Problem
from iohblade.solution import Solution
from iohblade.utils import OverBudgetException, aoc_logger, correct_aoc

if TYPE_CHECKING:  # ConfigSpace is only installed for HPO (iohblade.hpo)
    from ConfigSpace import Configuration


_NATIVE_HPO_ERROR = (
    "Hyperparameter tuning (HPO) is only supported for Python algorithms, "
    "not for language '{language}'."
)


class BBOB_SBOX(Problem):
    """
    Problem class for evaluating optimization algorithms on the SBOX-COST or BBOB benchmark. See also https://github.com/sbox-cost/Examples

    Black-Box Optimization Benchmarking (BBOB) problem set, which contains 24 noiseless real-valued test functions supported on [-5, 5]^n, where n is the dimensionality.

    These problems were orginally proposed by Hansen et. al. in [FinckHRA10] and was implemented as the core component of the COmparing Continous Optimizer (COCO) platform [HansenARMTB20].
    We took the implementation of those 24 functions in https://github.com/numbbo/coco/tree/master/code-experiments/src (v2.2) and adopted those to our framework.


    [HansenARMTB20] Nikolaus Hansen, Anne Auger, Raymond Ros, Olaf Mersmann, Tea Tusar, and Dimo Brockhoff. “COCO: A platform for comparing continuous optimizers in a black-box setting.” Optimization Methods and Software (2020): 1-31.

    [FinckHRA10] Steffen Finck, Nikolaus Hansen, Raymond Ros, and Anne Auger. “Real-parameter black-box optimization benchmarking 2009: Presentation of the noiseless functions.” Technical Report 2009/20, Research Center PPE, 2009. Updated February, 2010.

    Supports hyperparameter tuning (HPO) of solutions with a configuration
    space, see ``hpo`` and :mod:`iohblade.hpo`.

    With ``language`` set to ``"cpp"``, ``"rust"`` or ``"go"`` the LLM writes
    the algorithm in that language, and it is compiled and run natively
    (Linux only, see :mod:`iohblade.native`), scored with the same AOCC.
    """

    supports_hpo = True

    def __init__(
        self,
        logger=None,
        training_instances=None,
        test_instances=None,
        name="SBOX_COST",
        eval_timeout=120,
        dims=[2, 5],
        budget_factor=2000,
        specific_fid=None,
        specific_group=None,
        problem_type=ioh.ProblemClass.SBOX,
        full_ioh_log=False,
        ioh_dir="",
        dependencies=None,
        imports=None,
        hpo: bool = False,
        hpo_trials: int = 100,
        hpo_instances: int | None = 12,
        language: str = "python",
        seed: int = 0,
    ):
        """
        Initializes the BBOB / SBOX-COST problem instance.
        Args:
            logger (RunLogger): The logger to use for logging.
            training_instances (list): A list of tuples with (fid=function id, iid=instance id) for training instances to use.
            test_instances (list): The indices of test instances to use. A list of tuples with (fid=function id, iid=instance id).
            name (str): The name of the problem.
            eval_timeout (int): The evaluation timeout in seconds.
            dims (list): The dimensionalities of the problem instances to run on.
            budget_factor (int): The factor to multiply the dimensionality with to get the budget.
            specific_fid (int): The specific function id to use. If not None, additional information is added to the prompt about the function.
            specific_group (int): The specific function group (1,2,3,4,5) to use. If not None, additional information is added to the prompt about the function group.
            problem_type (ioh.ProblemClass): The type of problem to use. Can be SBOX or BBOB.
            full_ioh_log (bool): If set to True, additional IOH logs are being kept for each run and each algorithm (in ``ioh_dir``, which is then required).
            ioh_dir (str): Folder for IOH analyzer logs of the test runs (and of all runs with ``full_ioh_log``). Without it (the default) no analyzer logs are written.
            dependencies (list, optional): a list of pypi packages to install before evaluation.
            imports (string, optional): the python string to manage imports in the evaluation file.
            hpo (bool): Tune the hyperparameters of solutions that come with
                a configuration space (``Solution.configspace``) with SMAC
                before scoring them; also adds
                :data:`iohblade.hpo.HPO_DEPENDENCIES` to the evaluation
                environment. Enabled automatically (see
                :meth:`~iohblade.problem.Problem.enable_hpo`) when a method
                samples with HPO, e.g. LLaMEA with ``HPO=True``.
            hpo_trials (int): SMAC's budget: the number of target runs per
                tuned solution, each one run of the algorithm on one
                (function, instance, dimension) of the tuning instances with
                the usual budget (``budget_factor * dim``). The default
                (100) is the trial count AutoML uses; with the default 24 x
                5 training instances in 2 dimensions (240 runs per
                evaluation) tuning adds about 0.4 of a training evaluation
                plus SMAC's own overhead (typically tens of seconds), so a
                tuned evaluation costs roughly 1.5 untuned ones. Consider
                raising ``eval_timeout`` (default 120 s) with HPO.
            hpo_instances (int | None): Tune on a fixed, seeded subset of
                this many (function, instance, dimension) combinations of
                the training instances (default 12, as AutoML; ``None``: all
                of them). With 100 trials, SMAC's intensification only
                compares configurations on a few instances each, so a small
                fixed set gives more comparable costs.
            language (str): The language the algorithm is written in:
                ``"python"`` (default), or ``"cpp"``, ``"rust"`` or ``"go"``
                for native evaluation (Linux only; needs the compiler, see
                ``iohblade native status``). Native languages do not support
                HPO or IOH Analyzer logs (``ioh_dir``) yet.
            seed (int): Native languages only: the evaluation seed. Each run
                passes its own seed derived from it to the algorithm
                (``seed()`` of the black box,
                :func:`iohblade.native.run_seed`), so evaluations are
                reproducible. Python algorithms are not seeded.
        """
        self.language = get_language(language).name
        self.seed = int(seed)
        if self.native:
            if ioh_dir or full_ioh_log:
                raise ValueError(
                    "IOH Analyzer logs (ioh_dir, full_ioh_log) are not "
                    f"supported for language '{self.language}' yet."
                )
            if hpo:
                raise ValueError(_NATIVE_HPO_ERROR.format(language=self.language))
            from iohblade.native import ENV_PASSTHROUGH

            self.eval_env_passthrough = ENV_PASSTHROUGH
        if dependencies is None:
            dependencies = [
                "pandas==2.2.3",
                "ioh==0.4.2",
                "scipy>=1.10",
                # smac and ConfigSpace are only installed with HPO, see
                # enable_hpo and iohblade.hpo.HPO_DEPENDENCIES.
            ]
        if imports is None:
            imports = (
                "import numpy as np\nimport ioh\nimport pandas as pd\nimport math\n"
            )

        if training_instances is None:
            training_instances = [(f, i) for f in range(1, 25) for i in range(1, 6)]
        if test_instances is None:
            # 10 test instances (iids 6-15), disjoint from the training iids
            test_instances = [(f, i) for f in range(1, 25) for i in range(6, 16)]
        super().__init__(
            logger,
            training_instances,
            test_instances,
            name,
            eval_timeout,
            dependencies,
            imports,
        )
        self.dims = dims  # The dimensionalities of the problem instances to run on
        self.budget_factor = budget_factor  # The factor to multiply the dimensionality with to get the budget
        self.specific_fid = specific_fid
        self.specific_group = specific_group
        if full_ioh_log and not ioh_dir:
            raise ValueError("full_ioh_log=True needs an ioh_dir for the IOH logs.")
        self.full_ioh_log = full_ioh_log
        self.ioh_dir = ioh_dir
        self.hpo_trials = int(hpo_trials)
        self.hpo_instances = hpo_instances
        if hpo:
            self.enable_hpo(True)

        self.func_name = "__call__"
        self.init_inputs = ["budget", "dim"]
        self.func_inputs = ["func"]
        self.func_outputs = ["f_opt", "x_opt"]

        # Properties of each function group, described in our own words (not
        # the group titles of the BBOB documentation, which would tell the
        # LLM which benchmark it is evaluated on).
        function_groups = [
            "functions whose variables can be optimised independently of each other",
            "unimodal functions with low to moderate ill-conditioning",
            "unimodal functions with strong ill-conditioning",
            "multi-modal functions with a clear global structure",
            "multi-modal functions with little global structure",
        ]

        # Names of the 24 functions (by function id). Only used with
        # specific_fid, which deliberately tells the LLM the function; the
        # function id itself is not shown.
        functions = [
            "Sphere function",
            "Separable Ellipsoidal function",
            "Separable Rastrigin function",
            "Büche-Rastrigin function",
            "Linear Slope function",
            "Attractive Sector function",
            "Step Ellipsoidal function",
            "Rosenbrock function",
            "Rotated Rosenbrock function",
            "Ellipsoidal function",
            "Discus function",
            "Bent Cigar function",
            "Sharp Ridge function",
            "Different Powers function",
            "Rastrigin function",
            "Weierstrass function",
            "Schaffer's F7 function",
            "moderately ill-conditioned Schaffer's F7 function",
            "Composite Griewank-Rosenbrock function",
            "Schwefel function",
            "Gallagher's Gaussian 101-me Peaks function",
            "Gallagher's Gaussian 21-hi Peaks function",
            "Katsuura function",
            "Lunacek bi-Rastrigin function",
        ]
        self.problem_type = problem_type
        self.benchmark_name = (
            "test suite of noiseless box-constrained functions."
            if problem_type == ioh.ProblemClass.SBOX
            else "test suite of noiseless functions."
        )
        box_constrained = (
            "box-constrained"
            if problem_type == ioh.ProblemClass.SBOX
            else "unconstrained"
        )
        extra_prompt = f"The optimization algorithm should handle a wide range of tasks, which is evaluated on a {self.benchmark_name}"
        if (
            self.specific_fid is not None
            and self.specific_fid < 25
            and self.specific_fid > 0
        ):
            extra_prompt = f"The optimization algorithm should work on different instances of noiseless {box_constrained} functions. Specifically it should work well for the {functions[self.specific_fid-1]}."
        elif (
            self.specific_group is not None
            and self.specific_group < 6
            and self.specific_group > 0
        ):
            extra_prompt = f"The optimization algorithm should work on different instances of noiseless {box_constrained} functions. Specifically it should work well for {function_groups[self.specific_group-1]}."
        else:
            extra_prompt = f"The optimization algorithm should work on different instances of noiseless {box_constrained} functions."

        if self.native:
            self._native_prompts(extra_prompt)
            return

        self.task_prompt = textwrap.dedent(f"""
You are a Python expert working on a new optimization algorithm. You can use numpy v2 and some other standard libraries.
Your task is to develop a novel heuristic optimization algorithm for continuous optimization problems.
{extra_prompt} Your task is to write the optimization algorithm in Python code.
Each of the optimization functions has a search space between -5.0 (lower bound) and 5.0 (upper bound). The dimensionality can be varied.
The code should contain an `__init__(self, budget, dim)` function with optional additional arguments and the function `def __call__(self, func)`, which should optimize the black box function `func` using `self.budget` function evaluations.
The func() can only be called as many times as the budget allows, not more.
""")
        self.example_prompt = textwrap.dedent("""
An example of such code (a simple random search), is as follows:
```python
import numpy as np
import math

class RandomSearch:
    def __init__(self, budget=10000, dim=10):
        self.budget = budget
        self.dim = dim

    def __call__(self, func):
        self.f_opt = np.inf
        self.x_opt = None
        for i in range(self.budget):
            x = np.random.uniform(func.bounds.lb, func.bounds.ub)

            f = func(x)
            if f < self.f_opt:
                self.f_opt = f
                self.x_opt = x

        return self.f_opt, self.x_opt
```
""")
        self.format_prompt = textwrap.dedent("""
Give an excellent and novel heuristic algorithm to solve this task and also give it a one-line description, describing the main idea. Give the response in the format:
# Description: <short-description>
# Code:
```python
<code>
```
""")

    @property
    def native(self) -> bool:
        """Whether algorithms are written in a native language (not Python)."""
        return getattr(self, "language", "python") != "python"

    def _native_prompts(self, extra_prompt: str) -> None:
        from iohblade.native import api_description, example_solution

        spec = get_language(self.language)
        self.task_prompt = f"""
You are a {spec.display_name} expert working on a new optimization algorithm.
Your task is to develop a novel heuristic optimization algorithm for continuous optimization problems.
{extra_prompt} Your task is to write the optimization algorithm in {spec.display_name} code.
Each of the optimization functions has a search space between -5.0 (lower bound) and 5.0 (upper bound). The dimensionality can be varied.
{api_description(self.language)}
"""
        self.example_prompt = f"""
An example of such code (a simple random search), is as follows:
```{spec.fence_tag}
{example_solution(self.language)}```
"""
        self.format_prompt = f"""
Give an excellent and novel heuristic algorithm to solve this task and also give it a one-line description, describing the main idea. Give the response in the format:
# Description: <short-description>
# Code:
```{spec.fence_tag}
<code>
```
"""

    def enable_hpo(self, enabled: bool = True) -> None:
        if enabled and self.native:
            raise ValueError(_NATIVE_HPO_ERROR.format(language=self.language))
        super().enable_hpo(enabled)

    def _ensure_env(self):
        """The evaluation environment and, for a native language, the
        compiler, IOH and library set (built once; a failure is a harness
        error, before the generated code is used)."""
        super()._ensure_env()
        if self.native:
            from iohblade.native import ensure_language, ioh_version_from

            ensure_language(self.language, ioh_version_from(self.dependencies))

    def get_prompt(self):
        """
        Returns the problem description and answer format.
        """
        return self.task_prompt + self.example_prompt + self.format_prompt

    def _run_once(self, alg_cls, fid, iid, dim, config, analyzer_id=None, timing=None):
        """Run the algorithm once on one function instance.

        Args:
            alg_cls: The class of the generated algorithm.
            fid (int): The function id.
            iid (int): The instance id.
            dim (int): The dimensionality.
            config (dict): Hyperparameters, passed to the constructor as
                keyword arguments.
            analyzer_id (str, optional): If given, also log the run with an
                IOH Analyzer logger under this name.
            timing (dict, optional): Receives the CPU time (``cpu_s``) and
                wall-clock time (``wall_s``) of the algorithm's run, in
                seconds (measurement only).

        Returns:
            float: The normalised AOCC of the run (higher is better).
        """
        budget = self.budget_factor * dim
        f_new = get_problem(
            fid, instance=iid, dimension=dim, problem_class=self.problem_type
        )
        l2 = aoc_logger(budget, upper=1e2, triggers=[ioh_logger.trigger.ALWAYS])
        if analyzer_id is not None:
            l1 = ioh.logger.Analyzer(
                root=self.ioh_dir,
                folder_name=analyzer_id,
                algorithm_name=analyzer_id,
                store_positions=True,
                triggers=[ioh_logger.trigger.ALWAYS],
            )
            # Keep a reference: ioh does not keep the Combine alive, and
            # the run crashes (segfault) once it is garbage collected.
            combined_logger = ioh.logger.Combine([l1, l2])
            f_new.attach_logger(combined_logger)
        else:
            f_new.attach_logger(l2)

        cpu, wall = time.process_time(), time.perf_counter()
        try:
            algorithm = alg_cls(budget=budget, dim=dim, **config)
            algorithm(BlackBoxFunction(f_new))
        except OverBudgetException:
            pass
        finally:
            if timing is not None:
                timing["cpu_s"] = time.process_time() - cpu
                timing["wall_s"] = time.perf_counter() - wall

        corrected_aoc = correct_aoc(f_new, l2, budget)
        l2.reset(f_new)
        f_new.reset()
        return corrected_aoc

    def _tune(self, alg_cls, solution: Solution) -> dict[str, Any]:
        """Tune the solution's configuration space with SMAC.

        The cost of a configuration on one (function, instance, dimension)
        is ``1 - AOCC`` of one run (SMAC minimises; the fitness, mean AOCC,
        is maximised).

        Returns:
            dict: The incumbent configuration.
        """
        combos = [(f, i, d) for d in self.dims for (f, i) in self.training_instances]
        combos = hpo_instance_subset(combos, self.hpo_instances)
        instance_ids = [f"f{f}_i{i}_d{d}" for (f, i, d) in combos]
        features = {
            iid: [float(f), float(i), float(d)]
            for iid, (f, i, d) in zip(instance_ids, combos)
        }

        def target(cfg: "Configuration", instance: str, seed: int = 0) -> float:
            fid, iid, dim = (int(part[1:]) for part in instance.split("_"))
            np.random.seed(seed)  # deterministic=True: one run per instance
            random.seed(seed)
            try:
                aocc = self._run_once(alg_cls, fid, iid, dim, plain_config(cfg))
            except Exception:
                return 1.0  # the worst cost: a failing configuration
            return float(min(1.0, max(0.0, 1.0 - aocc)))

        incumbent = run_smac(
            solution.configspace,
            target,
            instances=instance_ids,
            instance_features=features,
            n_trials=self.hpo_trials,
            output_dir=smac_output_dir(self),
            deterministic=True,
            name=f"{self.name}-{solution.id}",
        )
        return plain_config(incumbent)

    def evaluate(self, solution: Solution, test=False):
        """
        Evaluates a solution on the SBOX or BBOB benchmark using AOCC.

        With HPO enabled (``hpo``) and a solution with a configuration
        space, the hyperparameters are first tuned with SMAC on a subset of
        the training instances; the incumbent is then scored like any
        solution (mean AOCC on all training instances) and stored in the
        metadata (``incumbent``). On the test instances (``test=True``) the
        solution is not tuned again: the incumbent recorded during the
        search is used (default hyperparameters if there is none).
        """
        if self.native:
            return self._evaluate_native(solution, test)
        cs = getattr(solution, "configspace", None)
        tune = cs is not None and self.hpo and not test
        if tune:
            # Before the generated code is used: a missing smac is a problem
            # of the evaluation environment (a harness error), not of the code.
            import_smac()

        code = solution.code
        algorithm_name = solution.name
        algorithm_id = solution.id
        namespace = code_namespace(code, self.dependencies, self.imports)
        local_env = run_as_module(code, namespace)
        alg_cls = local_env[algorithm_name]

        # Small test run to catch code errors
        try:
            l2_temp = aoc_logger(100, upper=1e2, triggers=[ioh_logger.trigger.ALWAYS])
            problem = get_problem(
                1, instance=1, dimension=2, problem_class=self.problem_type
            )
            problem.attach_logger(l2_temp)
            algorithm = alg_cls(budget=100, dim=2)
            algorithm(BlackBoxFunction(problem))
        except OverBudgetException:
            pass

        incumbent = None
        if tune:
            incumbent = self._tune(alg_cls, solution)
            solution.add_metadata("incumbent", incumbent)
        config, hpo_note = evaluation_config(self, solution, test, incumbent)

        # Final validation
        instances = self.test_instances if test else self.training_instances
        aucs = []
        performance_data = []
        for dim in self.dims:
            for instance in instances:
                fid, iid = instance  # we expact a tuple of (fid, iid)
                # IOH analyzer logs need a folder (ioh_dir).
                log = self.ioh_dir and (test or self.full_ioh_log)
                log_id = algorithm_id if log else None
                timing = {}
                corrected_aoc = self._run_once(
                    alg_cls, fid, iid, dim, config, analyzer_id=log_id, timing=timing
                )
                performance_data.append(
                    {"fid": fid, "iid": iid, "dim": dim, "auc": corrected_aoc, **timing}
                )
                aucs.append(corrected_aoc)

        auc_mean = np.mean(aucs)
        solution.add_metadata("performance_data", performance_data)
        solution.add_metadata("aucs", aucs)
        solution.set_scores(
            auc_mean,
            f"The algorithm {algorithm_name} scored {auc_mean:.3f} on AOCC (higher is better, 1.0 is the best)."
            + (f"\n{hpo_note}" if hpo_note else ""),
        )

        return solution

    def _evaluate_native(self, solution: Solution, test: bool) -> Solution:
        """Compile the solution's code and score it with the native driver.

        Compile errors, crashes and other failures of the code give the
        solution the failure fitness and feedback for the LLM. The build
        (compile time, cache) and each run's CPU and wall-clock time and
        seed are stored in the metadata.
        """
        from iohblade.native import ensure_language, evaluate_bbob, ioh_version_from

        ioh_version = ioh_version_from(self.dependencies)
        # Set up before the code is read: a failure is a harness error.
        ensure_language(self.language, ioh_version)

        code = solution.code
        instances = self.test_instances if test else self.training_instances
        runs = [(fid, iid, dim) for dim in self.dims for (fid, iid) in instances]
        result = evaluate_bbob(
            code,
            self.language,
            runs,
            problem_class=(
                "SBOX" if self.problem_type == ioh.ProblemClass.SBOX else "BBOB"
            ),
            budget_factor=self.budget_factor,
            ioh_version=ioh_version,
            timeout=self.eval_timeout,
            seed=self.seed,
        )
        solution.language = self.language
        if result.build is not None:
            solution.add_metadata("build", result.build.to_metadata())
        if not result.ok:
            solution.set_scores(
                self.failure_fitness(), feedback=result.feedback, error=result.feedback
            )
            return solution

        performance_data = [
            {
                "fid": run["fid"],
                "iid": run["iid"],
                "dim": run["dim"],
                "auc": run["aocc"],
                "cpu_s": run["cpu_s"],
                "wall_s": run["wall_s"],
                "seed": run["seed"],
            }
            for run in result.runs
        ]
        aucs = [run["auc"] for run in performance_data]
        auc_mean = float(np.mean(aucs))
        solution.add_metadata("performance_data", performance_data)
        solution.add_metadata("aucs", aucs)
        solution.set_scores(
            auc_mean,
            f"The algorithm {solution.name} scored {auc_mean:.3f} on AOCC "
            "(higher is better, 1.0 is the best).",
        )
        return solution

    def test(self, solution: Solution):
        """
        Runs the solution on test instances and returns the fitness score.

        Uses the HPO incumbent of the search (``incumbent`` in the
        solution's metadata) when there is one; the solution is not tuned
        on the test instances.
        """
        return self.evaluate(solution, True)

    def to_dict(self):
        """
        Converts the problem to a dictionary.
        """
        return {
            "name": self.name,
            "dims": self.dims,
            "training_instances": self.training_instances,
            "test_instances": self.test_instances,
            "budget_factor": self.budget_factor,
            "problem_type": (
                "SBOX" if self.problem_type == ioh.ProblemClass.SBOX else "BBOB"
            ),
            "specific_fid": self.specific_fid,
            "specific_group": self.specific_group,
            **({"language": self.language, "seed": self.seed} if self.native else {}),
            **(
                {
                    "hpo": True,
                    "hpo_trials": self.hpo_trials,
                    "hpo_instances": self.hpo_instances,
                }
                if self.hpo
                else {}
            ),
        }

    def get_config(self) -> dict[str, Any]:
        from iohblade.tags import (
            NoiseType,
            ObjectiveType,
            PrimaryCategories,
            VariableType,
        )

        extra_config = self.to_dict()
        extra_config.pop("name")
        extra_config["dependencies"] = self.dependencies
        extra_config["imports"] = self.imports
        tags: list[Any] = [PrimaryCategories.BBO, PrimaryCategories.CO]
        tags.append(NoiseType.NOISELESS)
        tags.append(ObjectiveType.SINGLE_OBJECTIVE)
        tags.append(VariableType.CONTINUOUS)
        config = {
            "tags": tags,
            "name": self.name,
            "prompt": self.get_prompt(),
            "minimisation": False,
            "evaluator": inspect.getsource(self.evaluate),
            "config": extra_config,
        }
        return config


if __name__ == "__main__":
    bbob = BBOB_SBOX()
    for key, value in bbob.get_config().items():
        print(f"------------------------------{key}------------------------------")
        print(value)
