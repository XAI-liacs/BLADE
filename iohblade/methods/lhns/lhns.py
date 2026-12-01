import math
import random
from typing import Any

from iohblade.fitness import is_better
from iohblade.llm import LLM
from iohblade.method import Method
from iohblade.methods.lhns.prompt import Prompt
from iohblade.methods.lhns.taboo_table import TabooTable
from iohblade.problem import Problem
from iohblade.solution import Solution


class LHNS:
    #: Consecutive non-improving iterations after which ILS and TS perturb
    #: (``ils_count >= 10`` in the reference implementation).
    STAGNATION_LIMIT = 10

    def __init__(
        self,
        problem: Problem,
        llm: LLM,
        method: str,
        cooling_rate: float = 0.1,
        table_size: int = 10,
        budget=100,
        minimisation=False,
        ini_ratio: float = 0.1,
    ):
        """LLM-driven heuristic neighbourhood search (LHNS).

        A single-solution method: it deletes lines of the current code
        (destruction) and asks the LLM to repair it. A candidate replaces
        the current solution by simulated annealing. Follows the reference
        implementation (https://github.com/Acquent0/LHNS); paper:
        https://ieeexplore.ieee.org/stamp/stamp.jsp?tp=&arnumber=11043025.

        - Temperature: ``T = cooling_rate * (1 - (t - 1) / budget)`` at
          iteration ``t``, so it cools linearly to almost 0.
        - A worse candidate is accepted with probability
          ``exp(-delta / T)``, where ``delta = |f_new - f_cur| /
          (|f_cur| + 1e-10)`` is the relative worsening.
        - Destruction: ``ceil(r * n)`` of the ``n`` content lines are
          drawn with replacement and deleted; ``def`` and import lines
          (and ``class`` lines) are kept and comment lines always removed.
        - VNS: ``r`` starts at ``ini_ratio``, is reset to it when a
          candidate is accepted and grows by 0.1 per rejection up to 1.0,
          after which it starts again at ``ini_ratio``.
        - ILS and TS destroy with ``r = ini_ratio``. After
          ``STAGNATION_LIMIT`` (10) iterations in a row without improving
          the current solution, ILS asks the LLM to modify the best
          solution so far and TS merges in features of a tabu-table entry.

        Args:
            problem: The problem to solve, with its prompts and evaluation.
            llm: The LLM that generates and repairs code.
            method: One of ``"vns"``, ``"ils"`` or ``"ts"``.
            cooling_rate: Initial temperature of the simulated annealing
                (0.1 in the reference implementation).
            table_size: Size of the tabu table (TS only).
            budget: Number of evaluations: the initial solution plus
                ``budget - 1`` iterations.
            minimisation: Optimisation direction of the problem.
            ini_ratio: Initial (and, for ILS and TS, fixed) destruction
                ratio ``r`` (0.1 in the reference implementation).

        Raises:
            ValueError: If ``method`` is not one of the three variants.
        """
        self.problem: Problem = problem
        self.llm: LLM = llm
        self.table_size: int = table_size
        if method not in ["vns", "ils", "ts"]:
            raise ValueError(
                f"Expected method parameter to be one of 'vns', 'ils', 'ts', got {method}"
            )

        self.method = method

        self.prompt_generator = Prompt(problem)
        self.taboo_table: TabooTable = TabooTable(
            size=table_size, minimisation=minimisation
        )

        self.alpha = cooling_rate
        self.budget = budget
        self.minimisation = minimisation
        self.ini_ratio = ini_ratio
        # Destruction ratio r, adapted by VNS (fixed for ILS and TS).
        self.ratio = ini_ratio
        # Iterations in a row without improving the current solution.
        self.stagnation_count = 0

        self.current_solution = Solution()
        self.best_solution = Solution()

    def _log_best_solution(self, next: Solution):
        print(f"Self score: {self.best_solution.fitness}; new score: {next.fitness}")
        # A failed evaluation (non-finite fitness) never replaces a valid
        # best; until a valid solution exists, the latest one is kept.
        if not self.best_solution.fitness_is_valid() or is_better(
            next.fitness, self.best_solution.fitness, self.minimisation
        ):
            self.best_solution = next

    def temperature(self, iteration_number: int) -> float:
        """Temperature of the simulated annealing at an iteration.

        ``T = cooling_rate * (1 - (t - 1) / budget)``: it starts at
        ``cooling_rate`` and cools linearly towards 0, as in the reference
        implementation.

        Args:
            iteration_number: The iteration ``t`` (1 for the first).

        Returns:
            The temperature, never below 0.
        """
        return max(self.alpha * (1 - (iteration_number - 1) / self.budget), 0.0)

    def simulated_annealing(
        self, next_solution: Solution, iteration_number: int
    ) -> tuple[bool, bool]:
        """Decide whether ``next_solution`` replaces the current solution.

        A better candidate is always accepted. A candidate that is not
        better is accepted with probability ``exp(-delta / T)``, where
        ``delta = |f_new - f_cur| / (|f_cur| + 1e-10)`` is the relative
        worsening and ``T`` is :meth:`temperature`. A failed candidate
        (non-finite fitness) is never accepted over a valid current
        solution.

        Args:
            next_solution: The evaluated candidate.
            iteration_number: The current iteration ``t`` (1 for the first).

        Returns:
            ``(accepted, improved)``: whether the candidate became the
            current solution, and whether it was strictly better than it.
        """
        print("Simulated Annealing....")
        current = self.current_solution
        current_valid = current.fitness_is_valid()
        next_valid = next_solution.fitness_is_valid()
        if not next_valid:
            if not current_valid:
                self.current_solution = random.choice([current, next_solution])
                return self.current_solution is next_solution, False
            return False, False
        if not current_valid or is_better(
            next_solution.fitness, current.fitness, self.minimisation
        ):
            self.current_solution = next_solution
            return True, True

        temperature = self.temperature(iteration_number)
        delta = abs(next_solution.fitness - current.fitness) / (
            abs(current.fitness) + 1e-10
        )
        p = math.exp(-delta / temperature) if temperature > 0 else 0.0
        if random.random() < p:
            self.current_solution = next_solution
            return True, False
        return False, False

    def update_ratio(self, accepted: bool):
        """Adapt the VNS destruction ratio after an iteration.

        Reset to ``ini_ratio`` on acceptance; otherwise grow by 0.1 up to
        1.0, and start again from ``ini_ratio`` after 1.0.

        Args:
            accepted: Whether the iteration's candidate was accepted.
        """
        if accepted:
            self.ratio = self.ini_ratio
        elif self.ratio < 1.0:
            self.ratio = round(self.ratio + 0.1, 1)
        else:
            self.ratio = self.ini_ratio

    def initialise(self):
        """
        Initialises the lhns loop, by generating a initialised solution and assigning it to `self.current_solution`.

        ## Args:
        `None`: Inline method, that updates the LHNS object.

        ## Returns:
        `None`: Nothing to return.
        """
        print("Initialise....")
        initialisation_prompt = self.prompt_generator.get_prompt_i1()
        self.current_solution = self._sample(initialisation_prompt)

    def _sample(self, prompt: str) -> Solution:
        """Ask the LLM for a solution, trying up to 5 times.

        Args:
            prompt: The prompt to send.

        Returns:
            The solution the LLM generated.

        Raises:
            Exception: The LLM's error, if all 5 tries fail.
        """
        for i in range(5):
            try:
                return self.llm.sample_solution([{"role": "user", "content": prompt}])
            except Exception as e:
                if i == 4:
                    raise e
                print("LHNS: Failed to communicate with LLM, retrying...")

    def _record_failed_generation(
        self, operator: str, parent: Solution | None, error: Exception
    ) -> Solution:
        """A candidate the LLM failed to generate, charged as one
        evaluation: it gets the problem's failure fitness and is logged as
        a failed candidate when the problem has a logger.

        Args:
            operator: The LHNS step (i1, vns, ils or ts).
            parent: The solution the step started from, if any.
            error: The LLM's error.

        Returns:
            The failed candidate.
        """
        message = f"LLM failure in LHNS step {operator}: {error!r}"
        print(f"\t{message}")
        failed = Solution(code="", operator=operator)
        failed.parent_ids = [] if parent is None else [parent.id]
        failed.set_scores(self.problem.failure_fitness(), message, message)
        logger = getattr(self.problem, "logger", None)
        if logger is not None:
            logger.log_individual(failed)
        self._log_best_solution(failed)
        return failed

    def evaluate(self, solution: Solution) -> Solution:
        """
        Evaluates the solution with `problem()` function, and returns if it returns, else returns solution un-mutated.

        The problem may return another object than ``solution`` (it does
        when the evaluation runs in a subprocess), so callers must use the
        returned solution.

        ## Args:
        `solution: Solution`: A solution object that needs to be evaluated.

        ## Returns:
        `Solution`: An instance of `solution` input parameters, with updated `fitness`, `feedback`, and `error` members.
        """
        print("Evaluate....")
        evaluated_solution = solution
        evaluated_solution = self.problem(evaluated_solution)
        if evaluated_solution:
            self._log_best_solution(evaluated_solution)
            return evaluated_solution
        return solution

    @staticmethod
    def _is_kept_line(stripped: str) -> bool:
        """Whether a (stripped) line is never deleted: blank, ``def`` or
        import lines as in the reference, and ``class`` lines (BLADE's
        problems ask for classes, the reference for a function)."""
        return (
            stripped == ""
            or stripped.startswith(("def ", "async def ", "class "))
            or stripped.startswith("import")
            or (stripped.startswith("from ") and " import " in stripped)
        )

    def _extract_executable_lines_with_indices(
        self, code: str
    ) -> list[tuple[int, str]]:
        """Return the content lines that destruction may delete.

        As in the reference implementation (``delete_lines`` in
        ``lhns_prompt.py``), every line that is not blank, not a
        ``def``/import line and not a comment is a content line
        (docstring lines included). ``class`` lines are kept as well.

        ## Args:
        `code: str`: A python code string, that is going through destruction phase.

        ## Returns:
        `[(line_number, str)]`: 0-indexed line numbers and the lines as written.
        """
        result = []
        for i, line in enumerate(code.split("\n")):
            stripped = line.strip()
            if self._is_kept_line(stripped) or stripped.startswith("#"):
                continue
            result.append((i, line))
        return result

    def destroy_code(self, r: float, solution: Solution) -> tuple[str, int]:
        """Delete lines of ``solution.code`` (the destruction step).

        As in the reference implementation: ``k = ceil(r * n)`` of the
        ``n`` content lines are drawn with replacement (so ``r = 1.0``
        deletes about 63% of distinct lines) and deleted by index, and all
        comment lines are removed. ``def``, import and ``class`` lines are
        kept.

        ## Args:
            `r: float`: Destruction ratio in (0, 1].
            `solution: Solution`: The solution whose code is destroyed.

        ## Returns:
            `(destroyed_code, k)`: The code without the deleted lines, and
            the number ``k`` of drawn lines, reported to the LLM as the
            number of removed lines (as the reference does).
        """
        lines = solution.code.split("\n")
        comment_lines = {
            i for i, line in enumerate(lines) if line.strip().startswith("#")
        }
        content = [
            i for i, _ in self._extract_executable_lines_with_indices(solution.code)
        ]
        k = min(math.ceil(r * len(content)), len(content))
        deleted = set(random.choices(content, k=k)) if k > 0 else set()
        to_delete = comment_lines | deleted
        print(f"\t\tDeleted {len(deleted)} distinct lines (k = {k}).")
        return (
            "\n".join(line for i, line in enumerate(lines) if i not in to_delete),
            k,
        )

    def get_destroyed_code(self, r: float, solution: Solution) -> str:
        """Destroyed code only; see :meth:`destroy_code`."""
        return self.destroy_code(r, solution)[0]

    def _strip_comment_lines(self, code: str) -> str:
        """The code without its comment lines (TS perturbation, as the
        reference's ``ts_merge_features``)."""
        return "\n".join(
            line for line in code.split("\n") if not line.strip().startswith("#")
        )

    def _destroy_repair(self, r: float) -> Solution:
        """Destroy ``r`` of the current code and ask the LLM to repair it."""
        current = self.current_solution
        destroyed_code, deleted_count = self.destroy_code(r, current)
        prompt = self.prompt_generator.get_prompt_destroy_repair(
            current, destroyed_code, deleted_count
        )
        return self._sample(prompt)

    def _perturbation_due(self) -> bool:
        """Whether ILS/TS perturb in this iteration; resets the counter."""
        if self.stagnation_count >= self.STAGNATION_LIMIT:
            self.stagnation_count = 0
            return True
        return False

    def mutate_lhns_vns(self) -> Solution:
        """One VNS step: destroy-repair with the adaptive ratio ``self.ratio``.

        ## Returns
        `Solution`: The repaired candidate.

        ## Raises:
        The LLM's error if it fails 5 times in a row.
        """
        print("VNS Mutations....")
        return self._destroy_repair(self.ratio)

    def mutate_lhns_ils(self) -> Solution:
        """One ILS step.

        Normally destroy-repair of the current solution with
        ``r = ini_ratio``. After ``STAGNATION_LIMIT`` non-improving
        iterations in a row, the perturbation of the reference (``p1``):
        the LLM is asked to modify the best solution found so far.

        ## Returns
        `Solution`: The new candidate.

        ## Raises:
        The LLM's error if it fails 5 times in a row.
        """
        print("ILS Mutation....")
        if self._perturbation_due():
            prompt = self.prompt_generator.get_prompt_o_index(self.best_solution)
            return self._sample(prompt)
        return self._destroy_repair(self.ratio)

    def mutate_lhns_ts(self) -> Solution:
        """One TS step.

        Normally destroy-repair of the current solution with
        ``r = ini_ratio``. After ``STAGNATION_LIMIT`` non-improving
        iterations in a row, the perturbation of the reference (``p2``):
        the current code (without comments) and the features of a tabu-table
        entry with other code are merged by the LLM. Without such an entry,
        a destroy-repair step is made instead.

        ## Returns
        `Solution`: The new candidate.

        ## Raises:
        The LLM's error if it fails 5 times in a row.
        """
        print("TS Mutation....")
        current = self.current_solution
        if self._perturbation_due():
            taboo_element = self.taboo_table.get_distinct_entry(current)
            if taboo_element:
                prompt = self.prompt_generator.get_prompt_taboo_search(
                    current, self._strip_comment_lines(current.code), taboo_element
                )
                return self._sample(prompt)
        return self._destroy_repair(self.ratio)

    def run(self) -> Solution:
        """
        Run the algorithm.

        Makes exactly `budget` evaluations: the initial solution plus
        `budget - 1` destroy-repair iterations.

        When the LLM fails (5 tries in a row), the step costs one
        evaluation and its candidate counts as failed: it is rejected and
        the search continues, as in the reference (where a failed
        candidate has objective None). A failed initial generation is
        tried again.
        """
        used = 0
        initial = None
        while initial is None and used < self.budget:
            used += 1
            try:
                self.initialise()
            except Exception as error:
                self._record_failed_generation("i1", None, error)
                continue
            initial = self.evaluate(self.current_solution)
        if initial is None:
            return self.best_solution
        self.current_solution = initial
        self.ratio = self.ini_ratio
        self.stagnation_count = 0
        for iteration_number in range(used, self.budget):
            current = self.current_solution
            print(
                f"Gen {iteration_number}: Current: ({current.id}, {current.fitness}, {current.feedback}); Best: ({self.best_solution.id}, {self.best_solution.fitness}, {self.best_solution.feedback}); r = {self.ratio}"
            )
            if self.method == "ts":
                print(f"\tTT: {self.taboo_table.get_fitness_series()}")
            mutate = {
                "vns": self.mutate_lhns_vns,
                "ils": self.mutate_lhns_ils,
                "ts": self.mutate_lhns_ts,
            }.get(self.method)
            if mutate is None:
                raise ValueError(
                    f"Expected method to be in ['vns', 'ils', 'ts'], got {self.method}"
                )
            try:
                next = mutate()
            except Exception as error:
                next = self._record_failed_generation(self.method, current, error)
            else:
                # Use the returned solution: an evaluation in a subprocess
                # returns a new object and leaves `next` unevaluated.
                next = self.evaluate(next)
                if self.method == "ts":
                    self.taboo_table.update_taboo_search_table(current, next)
            accepted, improved = self.simulated_annealing(next, iteration_number)
            self.stagnation_count = 0 if improved else self.stagnation_count + 1
            if self.method == "vns":
                self.update_ratio(accepted)
        return self.best_solution


class LHNS_Method(Method):
    def __init__(
        self,
        llm: LLM,
        budget,
        method,
        cooling_rate: float = 0.1,
        table_size: int = 10,
        name="LHNS",
        minimisation=True,
        ini_ratio: float = 0.1,
    ):
        """
        Initializes LHNS within the benchmarking framework.

        ## Args:
            `llm: LLM`: The LLM instance to use for solution generation.
            `budget: int`: The maximum number of evaluations.
            `method: str` The method to be used in lhns, a string literal in ['vns', 'ils', 'ts']
            `cooling_rate: float`: Initial temperature of the simulated
            annealing; it cools linearly to 0 over the budget.
            `table_size: int`: Size of the tabu table (TS only).
            `name: str`: The name of the method.
            `minimisation: bool`: Objective direction, minimisation if true, maximisation if false.
            `ini_ratio: float`: Initial destruction ratio (VNS adapts it;
            ILS and TS keep it), 0.1 as in the reference implementation.
        """
        super().__init__(llm, budget, f"{name}:{method}")
        self.method = method
        self.minimisation = minimisation
        self.table_size = table_size
        self.cooling_rate = cooling_rate
        self.ini_ratio = ini_ratio

    def __call__(self, problem: Problem):
        """
        Executes the LHNS search on the problem.

        Returns:
            Solution: The best solution found.
        """

        # Get optimisation direction/ set default as maximisaiton.
        minimisation = getattr(problem, "minimisation", False)
        self.minimisation = minimisation

        self.lhns_instance = LHNS(
            problem=problem,
            llm=self.llm,
            method=self.method,
            cooling_rate=self.cooling_rate,
            table_size=self.table_size,
            budget=self.budget,
            minimisation=self.minimisation,
            ini_ratio=self.ini_ratio,
        )
        return self.lhns_instance.run()

    def to_dict(self):
        """
        Returns a dictionary representation of the method including all parameters.

        Returns:
            dict: Dictionary representation of the method.
        """
        return {
            "method_name": self.name if self.name != None else "LHNS",
            "budget": self.budget,
            "kwargs": {
                "method": self.method,
                "minimisation": self.minimisation,
                "cooling_rate": self.cooling_rate,
                "table_size": self.table_size,
                "ini_ratio": self.ini_ratio,
            },
        }

    def get_config(self) -> dict[str, Any]:
        config = {
            "method": self.method,
            "taboo_table_size": self.table_size,
            "evaluation_budget": self.budget,
            "cooling_rate": self.cooling_rate,
            "ini_ratio": self.ini_ratio,
        }
        return {
            "name": "LHNS",
            "source": "https://github.com/XAI-liacs/BLADE/tree/main/iohblade/methods/lhns",
            "config": config,
        }


if __name__ == "__main__":
    from iohblade.benchmarks.packing.circles import CirclePacking
    from iohblade.llm import Dummy_LLM

    problem = CirclePacking()
    llm = Dummy_LLM()
    lhns = LHNS_Method(llm, 10, "vns", minimisation=problem.minimisation)

    for key, value in lhns.get_config().items():
        print(f"==========================={key}===========================")
        print(value)
