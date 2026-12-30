"""ATLAS as a BLADE method.

Yazdani et al., "ATLAS: Scaffold-Free Algorithm Synthesis by LLMs via
Embedding-Guided Quality-Diversity Search", IEEE Transactions on Evolutionary
Computation, 2026 (arXiv:2608.15546). Ported from the authors' code,
https://github.com/Danial-Yazdani/ATLAS at commit :data:`ATLAS_COMMIT`
(version 1.0.5, MIT License, see ``LICENSE`` in this folder).

The modules of this package have the names of the original's modules in
``framework/``, so upstream changes are easy to follow. The original's
prompts, operators, selection logic and default hyperparameters are kept.

Deviations from the original, all needed to run on BLADE:

* **Problems.** The original describes four combinatorial problems with
  separate input, output and constraint fields. Here the problem's own prompt
  is the description, its example is shown to CREATE only (as in the
  original), and the interface in the requirements is that of the example.
  Libraries are not pre-imported, so the prompts ask for imports.
* **LLM.** One text message instead of a system message and structured output
  (not every BLADE LLM has them). The prompts still ask for JSON; a reply in
  BLADE's usual format (a description and a Python block) is accepted too.
  The LLM keeps its own temperature (the original uses 1.0).
* **Budget.** The original checks the budget before an operator, but not
  before a REPAIR nor during initialisation. Here nothing is evaluated beyond
  ``budget``. As in the original, a reply without a usable algorithm is
  discarded and costs no evaluation; after ``max_failed_generations`` such
  replies or failed LLM calls in a row the run stops with an error, where the
  original could go on forever.
* **Failures.** BLADE reports one result per evaluation, so the original's
  "partial failure" class (some instances failed) and its prompt do not
  occur. Evaluations that fail in BLADE itself (harness errors) are not
  repaired.
* **Objective.** The fitness is minimised internally; for a maximisation
  problem it is negated.
* **Edge cases.** If no initial algorithm is valid, CREATE goes on until one
  is (the original stops with an error). An archive of 3 algorithms or fewer
  cannot be clustered; then only layer 1 runs (the original stops with an
  error).
* **Random numbers** come from a generator of the run instead of Python's
  global one, seeded from numpy's global state (which an experiment seeds).
* **Embedding model.** Loaded without ``trust_remote_code``: the model is
  part of the transformers versions BLADE uses. Similarities are computed
  with numpy instead of torch. ``embedding="ngram"`` is an addition.
* **Left out:** the token budget, checkpoints (BLADE extends runs by
  replaying them), log files, and the post-search validation and test
  evaluation, which are off or separate from the search in the original.

Where the authors' code and paper differ, the code is followed:

* Exact fitness ties: deduplication resolves them by a hash of the code and
  pruning removes the later algorithm; the paper resolves both at random.
* Pruning skips a pair whose worse algorithm is in the elite region; in the
  paper the other, unprotected algorithm of the pair is removed.
* The number of clusters tried goes up to max(4, sqrt(archive size)), at most
  10; in the paper to max(3, sqrt(archive size)).
"""

from __future__ import annotations

import importlib.util
import random
import warnings
from typing import Any

import numpy as np

from ...llm import LLM
from ...method import Method
from ...problem import Problem
from ...solution import Solution
from .atlas_search import REFINEMENTS, ATLASSearch
from .embedding_system import GTE_MODEL, Embedding, check_embedding
from .prompt_system import DEFAULT_PERSONA

ATLAS_COMMIT = "453da01ad18d8f37a855df3a8971c8220209033b"

# (strict, moderate) deduplication thresholds.
DEFAULT_THRESHOLDS = (0.95, 0.90)
NGRAM_THRESHOLDS = (0.83, 0.70)


class ATLAS(Method):
    """ATLAS: archive-based three-layer algorithm synthesis.

    The initial archive has ``initial_archive_size`` algorithms: 40% from
    CREATE (from scratch), the rest from DIVERGE (unlike 3 random earlier
    ones). Each iteration then:

    1. **refines the elite region**, the best algorithm and its nearest
       neighbours by embedding similarity: IMPROVE, TUNE and SIMPLIFY 3 times
       each on the best, with probability 0.5, 0.5 and 0.2 on the others, and
       5 COMBINEs of the best with another member;
    2. **refines the other clusters** (k-medoids, number of clusters by
       silhouette): the same probabilities on the best of each cluster, and a
       COMBINE with another member;
    3. **explores across clusters**: per cluster, a COMBINE of 2 cluster
       representatives, a COMBINE of the best with one, and a DIVERGE from
       the best and 2 representatives;
    4. **updates the archive**: near-duplicates are removed, and above
       ``max_archive_size`` the worse of the most similar pairs, except in
       the elite region.

    A failed algorithm gets one REPAIR with guidance for its kind of failure
    and is discarded if that fails. The defaults are the paper's, for 500
    evaluations. One iteration takes roughly 20 to 60 evaluations; for 200
    evaluations or fewer use for example ``initial_archive_size=20``
    (8 CREATE, 12 DIVERGE), and report it as a scaled variant.

    Only single-objective (scalar) fitness is supported. The paper evaluates
    combinatorial problems only. See the module docstring
    (``iohblade.methods.atlas.atlas``) for all differences with the original.

    Args:
        llm: The LLM.
        budget: Number of evaluations, REPAIR included.
        name: Name of the method.
        initial_archive_size: Algorithms generated before the first
            iteration.
        init_phase2_fraction: Share of these from DIVERGE.
        max_archive_size: Archive size above which it is pruned; at least
            ``elite_group_size``.
        deduplication_similarity_threshold_strict: Similarity from which the
            worse of two algorithms is always removed. Default 0.95, chosen
            by the authors for the default model, or 0.83 for ``"ngram"``.
        deduplication_similarity_threshold_moderate: Similarity from which
            it is removed if the fitness is about equal. Default 0.90, or
            0.70 for ``"ngram"``.
        deduplication_obj_val_threshold: Largest fitness difference that
            counts as about equal. It is absolute: adapt it to the scale of
            the problem's fitness.
        elite_group_size: Size of the elite region.
        min_cluster_size: Smaller clusters are merged into another.
        kmedoids_n_init: K-medoids runs per number of clusters.
        kmedoids_max_iter: Maximum iterations of a k-medoids run.
        auto_k_min: Smallest number of clusters tried.
        auto_k_max: Largest number tried (at most the square root of the
            archive size).
        min_cluster_size_for_combine_in_layer2: Smaller clusters get no
            COMBINE in layer 2.
        combine_num_references: Algorithms shown to COMBINE.
        diverge_num_references: Algorithms shown to DIVERGE.
        improve_prob: Probability of IMPROVE in layers 1 and 2.
        tune_prob: Probability of TUNE in layers 1 and 2.
        simplify_prob: Probability of SIMPLIFY in layers 1 and 2.
        num_intensive_best_refinement: Calls of each of ``improve``, ``tune``
            and ``simplify`` on the best algorithm beyond the first
            (default 2 each).
        repair_max_attempts: REPAIR attempts per failed algorithm.
        embedding: A sentence-transformers model, an OpenAI embedding model
            (``text-embedding-3-small`` or ``-large``), ``"ngram"``
            (character n-grams, no model needed) or a function from text to a
            vector.
        embedding_device: Device of a sentence-transformers model, such as
            ``cpu`` or ``cuda``; ``auto`` chooses.
        system_message: The role given to the LLM. The original's default
            speaks of combinatorial optimization.
        allow_randomness: Tell the LLM to set random seeds to 42, as the
            original does on all its problems.
        max_failed_generations: Unusable replies and failed LLM calls in a
            row after which the run stops with an error.
        seed: Seed of the search. By default it follows from the seed of the
            experiment's run.
    """

    def __init__(
        self,
        llm: LLM,
        budget: int,
        name: str = "ATLAS",
        initial_archive_size: int = 50,
        init_phase2_fraction: float = 0.6,
        max_archive_size: int = 100,
        deduplication_similarity_threshold_strict: float | None = None,
        deduplication_similarity_threshold_moderate: float | None = None,
        deduplication_obj_val_threshold: float = 0.01,
        elite_group_size: int = 5,
        min_cluster_size: int = 2,
        kmedoids_n_init: int = 10,
        kmedoids_max_iter: int = 300,
        auto_k_min: int = 3,
        auto_k_max: int = 10,
        min_cluster_size_for_combine_in_layer2: int = 2,
        combine_num_references: int = 2,
        diverge_num_references: int = 3,
        improve_prob: float = 0.5,
        tune_prob: float = 0.5,
        simplify_prob: float = 0.2,
        num_intensive_best_refinement: dict[str, int] | None = None,
        repair_max_attempts: int = 1,
        embedding: str | Embedding = GTE_MODEL,
        embedding_device: str = "auto",
        system_message: str = DEFAULT_PERSONA,
        allow_randomness: bool = True,
        max_failed_generations: int = 20,
        seed: int | None = None,
    ):
        super().__init__(llm, budget, name)
        if not (callable(embedding) or (isinstance(embedding, str) and embedding)):
            raise ValueError(
                "embedding must be the name of a model, 'ngram' or a function "
                f"from text to a vector (got {embedding!r})."
            )
        strict, moderate = (
            NGRAM_THRESHOLDS if embedding == "ngram" else DEFAULT_THRESHOLDS
        )
        if deduplication_similarity_threshold_strict is not None:
            strict = deduplication_similarity_threshold_strict
        if deduplication_similarity_threshold_moderate is not None:
            moderate = deduplication_similarity_threshold_moderate
        for key, value, minimum in (
            ("budget", budget, 0),
            ("initial_archive_size", initial_archive_size, 1),
            ("max_archive_size", max_archive_size, 1),
            ("elite_group_size", elite_group_size, 1),
            ("min_cluster_size", min_cluster_size, 1),
            ("kmedoids_n_init", kmedoids_n_init, 1),
            ("kmedoids_max_iter", kmedoids_max_iter, 1),
            ("auto_k_min", auto_k_min, 2),
            ("auto_k_max", auto_k_max, 2),
            (
                "min_cluster_size_for_combine_in_layer2",
                min_cluster_size_for_combine_in_layer2,
                1,
            ),
            ("combine_num_references", combine_num_references, 2),
            ("diverge_num_references", diverge_num_references, 2),
            ("repair_max_attempts", repair_max_attempts, 0),
            ("max_failed_generations", max_failed_generations, 1),
        ):
            _check_int(key, value, minimum)
        for key, value, high in (
            ("init_phase2_fraction", init_phase2_fraction, 1.0),
            ("deduplication_similarity_threshold_strict", strict, 1.0),
            ("deduplication_similarity_threshold_moderate", moderate, 1.0),
            (
                "deduplication_obj_val_threshold",
                deduplication_obj_val_threshold,
                float("inf"),
            ),
            ("improve_prob", improve_prob, 1.0),
            ("tune_prob", tune_prob, 1.0),
            ("simplify_prob", simplify_prob, 1.0),
        ):
            _check_number(key, value, high)
        if moderate > strict:
            raise ValueError(
                "deduplication_similarity_threshold_moderate must not be above "
                f"the strict threshold (got {moderate} and {strict})."
            )
        if elite_group_size > max_archive_size:
            # Pruning never removes the elite region, so it could not shrink
            # the archive to its maximum size.
            raise ValueError(
                "elite_group_size must not be above max_archive_size "
                f"(got {elite_group_size} and {max_archive_size})."
            )
        if seed is not None:
            _check_int("seed", seed, 0)

        self.embedding = embedding
        self.params: dict[str, Any] = {
            "initial_archive_size": initial_archive_size,
            "init_phase2_fraction": init_phase2_fraction,
            "max_archive_size": max_archive_size,
            "deduplication_similarity_threshold_strict": strict,
            "deduplication_similarity_threshold_moderate": moderate,
            "deduplication_obj_val_threshold": deduplication_obj_val_threshold,
            "elite_group_size": elite_group_size,
            "min_cluster_size": min_cluster_size,
            "kmedoids_n_init": kmedoids_n_init,
            "kmedoids_max_iter": kmedoids_max_iter,
            "auto_k_min": auto_k_min,
            "auto_k_max": auto_k_max,
            "min_cluster_size_for_combine_in_layer2": (
                min_cluster_size_for_combine_in_layer2
            ),
            "combine_num_references": combine_num_references,
            "diverge_num_references": diverge_num_references,
            "improve_prob": improve_prob,
            "tune_prob": tune_prob,
            "simplify_prob": simplify_prob,
            "num_intensive_best_refinement": _intensive_refinement(
                num_intensive_best_refinement
            ),
            "repair_max_attempts": repair_max_attempts,
            "embedding": embedding if isinstance(embedding, str) else "custom",
            "embedding_device": embedding_device,
            "system_message": system_message,
            "allow_randomness": allow_randomness,
            "max_failed_generations": max_failed_generations,
            "seed": seed,
        }
        self.search: ATLASSearch | None = None

    def __call__(self, problem: Problem) -> Solution | None:
        """Run ATLAS on ``problem``.

        The archive and the repair statistics stay available in ``search``.

        Returns:
            Solution: The best solution found (None when ``budget`` is 0).

        Raises:
            ImportError: If the packages for clustering or for the embedding
                model are not installed.
            RuntimeError: After ``max_failed_generations`` unusable replies
                or failed LLM calls in a row.
        """
        check_embedding(self.embedding)
        if importlib.util.find_spec("kmedoids") is None:
            raise ImportError(
                "ATLAS needs the `kmedoids` package: `uv sync --group atlas`, "
                "or `pip install kmedoids`."
            )
        size = self.params["initial_archive_size"]
        if size >= self.budget > 2:  # `iohblade check` uses a budget of 2
            warnings.warn(
                f"ATLAS: initialisation takes {size} of {self.budget} "
                "evaluations, so no iteration runs. Lower initial_archive_size.",
                stacklevel=2,
            )
        seed = self.params["seed"]
        if seed is None:
            seed = int(np.random.randint(2**31 - 1))
        self.search = ATLASSearch(
            self.llm,
            problem,
            self.budget,
            {**self.params, "embedding": self.embedding},
            random.Random(seed),
        )
        return self.search.run()

    def to_dict(self) -> dict[str, Any]:
        return {
            "method_name": self.name if self.name is not None else "ATLAS",
            "budget": self.budget,
            **self.params,
        }

    def get_config(self) -> dict[str, Any]:
        return {
            "name": "ATLAS",
            "source": f"github.com/Danial-Yazdani/ATLAS@{ATLAS_COMMIT}",
            "config": dict(self.params),
        }


def _intensive_refinement(extra: dict[str, int] | None) -> dict[str, int]:
    if extra is None:
        return {operator: 2 for operator in REFINEMENTS}
    if not isinstance(extra, dict) or set(extra) - set(REFINEMENTS):
        raise ValueError(
            "num_intensive_best_refinement must map "
            f"{', '.join(REFINEMENTS)} to a number of calls (got {extra!r})."
        )
    for operator, value in extra.items():
        _check_int(f"num_intensive_best_refinement.{operator}", value, 0)
    return {operator: extra.get(operator, 0) for operator in REFINEMENTS}


def _check_int(name: str, value: Any, minimum: int) -> None:
    if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum} (got {value!r}).")


def _check_number(name: str, value: Any, high: float) -> None:
    if (
        not isinstance(value, (int, float))
        or isinstance(value, bool)
        or not 0 <= value <= high
    ):
        bounds = ">= 0" if high == float("inf") else f"in [0, {high}]"
        raise ValueError(f"{name} must be a number {bounds} (got {value!r}).")
