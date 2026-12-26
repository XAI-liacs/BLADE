# Ported from ATLAS, framework/atlas_search.py
# Copyright (c) 2026 Danial Yazdani, MIT License (see LICENSE in this folder)
"""ATLAS's search: initialisation, the three layers and the archive update."""

from __future__ import annotations

import random

from ...fitness import Fitness, is_better, to_minimised
from ...llm import LLM
from ...problem import HARNESS_ERROR_PREFIX, Problem
from ...runlog import log
from ...solution import Solution
from .archive_clustering import kmedoids_auto_clustering
from .archive_manager import Archive
from .core_models import CandidateAlgorithm, code_sha256
from .embedding_system import embedding_text, resolve_embedding
from .problem_definitions import ProblemConfig
from .prompt_system import FAILURE_CLASSES, PromptBuilder, classify_failure
from .responses import InvalidResponse, parse_response
from .similarity_metrics import similarity_to_pool

REFINEMENTS = ("improve", "tune", "simplify")


class BudgetExhausted(Exception):
    """No evaluations are left; ends the running layer."""


class ATLASSearch:
    """One run of ATLAS on a problem.

    Args:
        llm: The LLM.
        problem: The BLADE problem.
        budget: Number of evaluations, repairs included.
        params: The parameters of :class:`~iohblade.methods.ATLAS`.
        rng: Random generator for all of the search's random choices.
    """

    def __init__(
        self, llm: LLM, problem: Problem, budget: int, params: dict, rng: random.Random
    ):
        self.llm = llm
        self.problem = problem
        self.budget = budget
        self.p = params
        self.rng = rng
        self.minimisation = bool(getattr(problem, "minimisation", False))
        self.problem_config = ProblemConfig.from_problem(
            problem, params["allow_randomness"]
        )
        self.archive = Archive(params["max_archive_size"])
        self.iteration = 0
        self.evaluations = 0
        self.best_solution: Solution | None = None
        self.repair_statistics = {
            c: {"attempts": 0, "successes": 0} for c in FAILURE_CLASSES
        }
        self._embed = None  # the model is loaded when it is first needed
        self._failed_generations = 0

    # region Run.
    @property
    def exhausted(self) -> bool:
        return self.evaluations >= self.budget

    def run(self) -> Solution | None:
        """Search until the budget is used.

        Returns:
            Solution: The best solution; a failed one if none is valid, and
            None if nothing was evaluated.
        """
        for candidate in self._initial_set():
            self.archive.add(candidate)
        if not self.exhausted:
            self._embed_missing(self.archive.algorithms)
            self._remove_duplicates()
        while not self.exhausted:
            self.iteration += 1
            self._iterate()
        return self.best_solution

    def _initial_set(self) -> list[CandidateAlgorithm]:
        """CREATE, then DIVERGE from random valid algorithms so far."""
        size = self.p["initial_archive_size"]
        n_references = self.p["diverge_num_references"]
        bootstrap = max(
            n_references, int(size * (1.0 - self.p["init_phase2_fraction"]))
        )
        pool: list[CandidateAlgorithm] = []
        try:
            for _ in range(bootstrap):
                self._apply("create", [], pool, layer="init")
            if len(pool) >= n_references:
                for _ in range(size - bootstrap):
                    references = self.rng.sample(pool, n_references)
                    self._apply("diverge", references, pool, layer="init")
            while not pool:
                self._apply("create", [], pool, layer="init")
        except BudgetExhausted:
            pass
        return pool

    def _iterate(self) -> None:
        """One iteration: select, apply the three layers, update."""
        elite_indices = self.select_elite_group()
        elite = [self.archive.algorithms[i] for i in elite_indices]
        representatives, members = self.select_clusters(elite)
        candidates: list[CandidateAlgorithm] = []
        try:
            self._layer1(elite, candidates)
            self._layer2(representatives, members, candidates)
            self._layer3(representatives, candidates)
        except BudgetExhausted:
            pass
        self._embed_missing(candidates)
        for candidate in candidates:
            self.archive.add(candidate)
        n_removed = self._remove_duplicates()
        n_pruned = 0
        if len(self.archive) > self.archive.max_size:
            n_pruned = self.archive.prune_by_similarity(self.select_elite_group())
        log.info(
            "ATLAS iteration %d: %d clusters, %d new, %d duplicates and %d "
            "pruned; archive %d, evaluations %d/%d",
            self.iteration,
            len(representatives),
            len(candidates),
            n_removed,
            n_pruned,
            len(self.archive),
            self.evaluations,
            self.budget,
        )

    # endregion

    # region Selection.
    def select_elite_group(self) -> list[int]:
        """Archive indices of the best algorithm and its nearest neighbours."""
        algorithms = self.archive.algorithms
        best = self.archive.get_best()
        best_index = next(i for i, a in enumerate(algorithms) if a is best)
        similarities = similarity_to_pool(best.embedding, self.archive.embeddings())
        others = [i for i in range(len(algorithms)) if i != best_index]
        others.sort(
            key=lambda i: (
                -float(similarities[i]),
                algorithms[i].objective_value,
                code_sha256(algorithms[i].python_code),
                algorithms[i].get_id(),
            )
        )
        return [best_index] + others[: self.p["elite_group_size"] - 1]

    def select_clusters(
        self, elite: list[CandidateAlgorithm]
    ) -> tuple[list[CandidateAlgorithm], list[list[CandidateAlgorithm]]]:
        """Cluster the archive, then drop the cluster of the best algorithm
        and the elite group's members in the other clusters.

        Returns:
            tuple: The representative (best algorithm) and the members of
            each remaining cluster.
        """
        _, clusters = kmedoids_auto_clustering(
            self.archive.algorithms,
            self.archive.embeddings(),
            min_k=self.p["auto_k_min"],
            max_k=self.p["auto_k_max"],
            min_cluster_size=self.p["min_cluster_size"],
            n_init=self.p["kmedoids_n_init"],
            max_iter=self.p["kmedoids_max_iter"],
        )
        elite_ids = {a.get_id() for a in elite}
        best_id = elite[0].get_id()
        remaining = [
            [a for a in cluster if a.get_id() not in elite_ids]
            for cluster in clusters
            if all(a.get_id() != best_id for a in cluster)
        ]
        remaining = [cluster for cluster in remaining if cluster]
        # Members are sorted by objective value.
        return [cluster[0] for cluster in remaining], remaining

    def _sample(
        self, pool: list[CandidateAlgorithm], n: int
    ) -> list[CandidateAlgorithm]:
        """Uniform random references without replacement."""
        if not pool:
            return []
        return self.rng.sample(pool, min(max(1, n), len(pool)))

    # endregion

    # region Layers.
    def _layer1(self, elite: list, out: list) -> None:
        """Refine the elite region."""
        best, others = elite[0], elite[1:]
        for operator in REFINEMENTS:
            for _ in range(1 + self.p["num_intensive_best_refinement"][operator]):
                self._apply(operator, [best], out, layer=1)
        for member in others:
            self._refine(member, out, layer=1)
        for _ in range(self.p["elite_group_size"]):
            need = min(self.p["combine_num_references"], len(elite))
            references = [best]
            if need > 1:
                references += self._sample(others, need - 1)
            self._combine("combine", references, out, layer=1)

    def _layer2(self, representatives: list, members: list, out: list) -> None:
        """Refine each cluster around its representative."""
        for representative, cluster in zip(representatives, members):
            self._refine(representative, out, layer=2)
            if len(cluster) < self.p["min_cluster_size_for_combine_in_layer2"]:
                continue
            need = max(2, min(self.p["combine_num_references"], len(cluster)))
            others = [a for a in cluster if a is not representative]
            references = [representative] + self._sample(others, need - 1)
            self._combine("combine", references, out, layer=2)

    def _layer3(self, representatives: list, out: list) -> None:
        """Explore across clusters: K calls of each of three streams, with K
        the number of clusters."""
        best = self.archive.get_best()
        n_clusters = len(representatives)
        n_combine = min(self.p["combine_num_references"], n_clusters)
        n_diverge = min(self.p["diverge_num_references"], n_clusters)
        for _ in range(n_clusters):
            references = self._sample(representatives, n_combine)
            self._combine("combine_reps", references, out, layer=3)
        for operator, need in (
            ("combine_best", n_combine),
            ("diverge", n_diverge),
        ):
            for _ in range(n_clusters):
                references = [best]
                if need > 1:
                    references += self._sample(representatives, need - 1)
                self._combine(operator, references, out, layer=3)

    def _refine(self, algorithm: CandidateAlgorithm, out: list, layer: int) -> None:
        """Each single-reference operator with its probability."""
        for operator in REFINEMENTS:
            if self.rng.random() < self.p[f"{operator}_prob"]:
                self._apply(operator, [algorithm], out, layer)

    def _combine(self, operator: str, references: list, out: list, layer: int) -> None:
        """A multi-reference operator, skipped with fewer than 2 references."""
        if len(references) < 2:
            return
        self.rng.shuffle(references)
        self._apply(operator, references, out, layer)

    # endregion

    # region Operators.
    def _apply(self, operator: str, references: list, out: list, layer) -> None:
        """Generate, evaluate and if needed repair one algorithm.

        A valid algorithm is appended to ``out``; others are discarded.

        Raises:
            BudgetExhausted: Before the LLM call, if no evaluation is left.
        """
        if self.exhausted:
            raise BudgetExhausted
        child = self._generate(operator, references, layer)
        if child is None:
            return
        self._evaluate(child)
        if child.is_valid:
            out.append(child)
            return
        for _ in range(self.p["repair_max_attempts"]):
            if child.is_harness_error or self.exhausted:
                return
            statistics = self.repair_statistics[classify_failure(child)]
            statistics["attempts"] += 1
            repaired = self._generate("repair", references, layer, failed=child)
            if repaired is None:
                continue
            self._evaluate(repaired)
            if repaired.is_valid:
                statistics["successes"] += 1
                out.append(repaired)
                return

    def _prompt(self, operator: str, references: list, failed) -> str:
        config = self.problem_config
        match operator:
            case "create":
                prompt = PromptBuilder.build_create_prompt(config)
            case "improve":
                prompt = PromptBuilder.build_improve_prompt(config, references[0])
            case "tune":
                prompt = PromptBuilder.build_tune_prompt(config, references[0])
            case "simplify":
                prompt = PromptBuilder.build_simplify_prompt(config, references[0])
            case "combine" | "combine_reps" | "combine_best":
                prompt = PromptBuilder.build_combine_prompt(config, references)
            case "diverge":
                prompt = PromptBuilder.build_diverge_prompt(config, references)
            case "repair":
                prompt = PromptBuilder.build_repair_prompt(config, failed)
            case _:
                raise ValueError(f"Unknown operator: {operator}")
        # Not a system message: not every BLADE LLM accepts that role.
        system = PromptBuilder.build_system_message(self.p["system_message"])
        return f"{system}\n\n{prompt.strip()}"

    def _generate(
        self, operator: str, references: list, layer, failed=None
    ) -> CandidateAlgorithm | None:
        """Ask the LLM for an algorithm.

        Returns:
            CandidateAlgorithm: Not yet evaluated, or None if the call failed
            or the reply has no usable algorithm (this costs no evaluation).

        Raises:
            RuntimeError: After ``max_failed_generations`` in a row.
        """
        prompt = self._prompt(operator, references, failed)
        try:
            reply = self.llm.query([{"role": "user", "content": prompt}])
            response = parse_response(reply, self.llm, self.problem_config.needs_class)
        except Exception as e:
            self._failed_generations += 1
            kind = "reply not usable" if isinstance(e, InvalidResponse) else "failed"
            log.warning("ATLAS: %s call %s: %s", operator, kind, e)
            limit = self.p["max_failed_generations"]
            if self._failed_generations >= limit:
                raise RuntimeError(
                    f"ATLAS: {limit} LLM calls in a row gave no usable "
                    f"algorithm. Last error: {type(e).__name__}: {e}"
                ) from e
            return None
        self._failed_generations = 0
        # A repair keeps the references of the failed algorithm, as in ATLAS.
        parent_ids = [r.get_id() for r in references]
        solution = Solution(
            code=response.python_code,
            name=self.llm.extract_classname(response.python_code),
            description=response.description,
            generation=self.iteration,
            parent_ids=parent_ids,
            operator=operator,
        )
        solution.metadata["algorithm_name"] = response.algorithm_name
        solution.metadata["layer"] = layer
        if failed is not None:
            solution.metadata["repair_of"] = failed.get_id()
            solution.metadata["failure_class"] = classify_failure(failed)
        return CandidateAlgorithm(
            algorithm_name=response.algorithm_name,
            description=response.description,
            python_code=response.python_code,
            solution=solution,
            operation=operator,
            iteration=self.iteration,
            reference_ids=parent_ids,
        )

    def _evaluate(self, candidate: CandidateAlgorithm) -> None:
        """Evaluate ``candidate`` and set its objective or its error."""
        solution = self.problem(candidate.solution)
        self.evaluations += 1
        candidate.solution = solution
        if isinstance(solution.fitness, Fitness):
            raise ValueError(
                "ATLAS supports single-objective problems only; "
                f"'{solution.name}' got a multi-objective fitness "
                f"({solution.fitness})."
            )
        if self.best_solution is None or is_better(
            solution.fitness, self.best_solution.fitness, self.minimisation
        ):
            self.best_solution = solution
        candidate.objective_value = to_minimised(solution.fitness, self.minimisation)
        if candidate.is_valid:
            return
        error = str(solution.error or solution.feedback or "Unknown error")
        feedback = str(solution.feedback or "")
        lowered = error.lower()
        candidate.error_message = error
        if feedback and feedback != error:
            candidate.error_traceback = feedback
        candidate.is_timeout = "timeout" in lowered or "timed out" in lowered
        candidate.is_memory_limit = "memoryerror" in lowered
        candidate.is_harness_error = HARNESS_ERROR_PREFIX in (
            error[: len(HARNESS_ERROR_PREFIX)],
            feedback[: len(HARNESS_ERROR_PREFIX)],
        )

    # endregion

    # region Archive.
    def _embed_missing(self, algorithms: list[CandidateAlgorithm]) -> None:
        for a in algorithms:
            if a.embedding is None:
                if self._embed is None:
                    self._embed = resolve_embedding(
                        self.p["embedding"], self.p["embedding_device"]
                    )
                text = embedding_text(a.algorithm_name, a.description, a.python_code)
                a.embedding = self._embed(text)

    def _remove_duplicates(self) -> int:
        return self.archive.remove_duplicates(
            self.p["deduplication_similarity_threshold_strict"],
            self.p["deduplication_similarity_threshold_moderate"],
            self.p["deduplication_obj_val_threshold"],
        )

    # endregion
