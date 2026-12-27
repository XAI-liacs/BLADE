"""HiFo-Prompt as a BLADE method.

A port of the reference code of Chen et al., "HiFo-Prompt: Prompting with
Hindsight and Foresight for LLM-based Automatic Heuristic Design", ICLR 2026
(arXiv:2508.13333): https://github.com/Challenger-XJTU/HiFo-Prompt at commit
e64ce9edbfb4c8ebffd652b785b0c87261785586 (MIT, see ``LICENSE`` in this
folder). ``tests/unit/test_hifo_prompt.py`` replays a recorded run of the
original code and compares prompts, selections and credits.

Where the original code differs from the paper, the code is followed:

* insights are extracted after each *operator* batch, with probability 0.8,
  from the population the batch started from, not after each generation; the
  pool's clock (recency window of 2, decay) counts these batches too, and
  stops at 50;
* the "Jaccard" similarity divides by the larger word set, not the union,
  and an insight is refused above 0.7 (not at 0.7);
* the navigator counts progress and stagnation per *offspring*, see
  :class:`~iohblade.methods.hifo_prompt.navigator.EvolutionaryNavigator`;
  its progress rule cannot fire with a population larger than one;
* without a rule that applies, the regime is random (25% exploration, 25%
  exploitation, 50% balanced), not always balanced;
* failed offspring are dropped and give no credit (the code has a penalty
  for them that is never reached);
* extraction shows the descriptions of the elite; their code only when a
  description is missing;
* the authors' example scripts evaluate in 4 processes (``exp_n_proc=4``).
  Each process then has its own copy of the pool and the navigator, whose
  updates are lost: insights get no credit or use counts and the counters
  stay 0. The port follows the sequential code path (``exp_n_proc=1``, the
  library's default), which does what the paper describes.

Deviations from the original code, needed for or chosen by BLADE:

* **Budget:** the run stops after exactly ``budget`` evaluations instead of
  a number of generations; the last batch can be partial. There is no
  extraction after the last evaluation.
* **Direction:** maximisation problems are negated, so the search (which
  minimises) is unchanged for minimisation problems. A non-finite fitness is
  a failed evaluation.
* **Seeding:** random choices follow BLADE's run seed (or ``seed``) instead
  of the fixed ``random.seed(2024)`` and an unseeded numpy.
* **Interface and parsing:** as in BLADE's EoH: the interface of the
  problem's example class is stated when it differs from the declared one,
  and the code is evaluated as written (the original cuts it at the last
  ``return`` and appends the output names).
* **No code** in the reply and its 4 retries: the last reply is evaluated,
  and fails, so it uses budget. The original drops such offspring without an
  evaluation, which could loop forever with a budget in evaluations. Errors
  of the LLM or of BLADE itself are raised, not hidden.
* **Empty population** (all evaluations failed): a new initial batch, where
  the original keeps failing to select parents until it ends.
* **Operator weights:** a skipped operator adds nothing (the original adds
  the previous operator's offspring again).
* **Insights:** the seed insights and the extraction prompt are
  problem-neutral by default; ``seed_insights="original"`` and
  ``extraction_prompt="original"`` give the authors', which are written for
  combinatorial optimisation.
* Offspring are generated and evaluated one at a time. Not ported: numba
  decoration, starting from given algorithms, continuing from a saved
  population, and the other selection and management schemes.
"""

from __future__ import annotations

import random
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from ...fitness import Fitness, is_better, to_minimised
from ...llm import LLM
from ...method import Method
from ...problem import Problem
from ...runlog import log
from ...solution import Solution
from ...utils import first_class_name
from ..eoh import _extract_eoh_response
from .insight_pool import InsightPool, insight_credit
from .navigator import EvolutionaryNavigator, description_diversity
from .prompts import (
    CROSSOVERS,
    NEUTRAL_EXTRACTION_PROMPT,
    NEUTRAL_SEED_INSIGHTS,
    OPERATORS,
    ORIGINAL_EXTRACTION_PROMPT,
    ORIGINAL_SEED_INSIGHTS,
    OperatorPrompts,
)
from .prompts import extraction_prompt as build_extraction_prompt
from .prompts import parse_insights

SOURCE = (
    "https://github.com/Challenger-XJTU/HiFo-Prompt/commit/"
    "e64ce9edbfb4c8ebffd652b785b0c87261785586"
)

# Batches of ``pop_size`` offspring that make the initial population.
_INIT_BATCHES = 2
# LLM calls after a reply without code.
_MAX_RETRIES = 4
_EXTRACTION_PROBABILITY = 0.8
_ELITE_FRACTION = 0.3
_MAX_HISTORY = 50
# Objectives are rounded, and equal ones count as duplicates.
_OBJECTIVE_DECIMALS = 5


@dataclass
class _Individual:
    """An evaluated solution with the rounded objective to minimise."""

    solution: Solution
    objective: float

    @property
    def code(self) -> str:
        return self.solution.code

    @property
    def description(self) -> str:
        return self.solution.description


class HiFoPrompt(Method):
    """HiFo-Prompt: EoH-style search with hindsight and foresight prompts.

    Each generation applies the operators ``e1``, ``e2`` (new algorithms
    from several parents), ``m1`` (modify), ``m2`` (change parameters) and
    ``m3`` (simplify), ``pop_size`` offspring each, and keeps the best
    ``pop_size`` algorithms with distinct objectives after each operator.
    Every prompt also gets

    * the insights with the highest utility from a pool of design principles
      (hindsight). The LLM extracts them from the best algorithms, and they
      are credited by how good the offspring of their prompts are;
    * a search regime and a design directive from a navigator (foresight),
      which reacts to stagnation and low diversity.

    Exactly ``budget`` solutions are evaluated: ``2 * pop_size`` initial ones
    and then ``len(operators) * pop_size`` per generation. Extracting
    insights and asking again for missing or duplicate code are extra LLM
    calls that use no evaluations. The metadata of a solution records its
    operator, insights, directive, regime and the rule that chose the regime.
    Only single-objective problems are supported. See the module docstring
    for the differences with the original code and the paper.

    Args:
        llm: The LLM used to generate algorithms and insights.
        budget: Number of evaluations.
        name: Name of the method.
        pop_size: Population size, and number of offspring per operator.
        operators: Operators applied in each generation, in order.
        operator_weights: Probability of applying each operator in a
            generation. ``None`` always applies all.
        n_parents: Number of parents shown by ``e1`` and ``e2`` (at least 2;
            set to 2 when larger than ``pop_size``).
        insights_per_prompt: Number of insights in a prompt; 0 for none.
        pool_size: Capacity of the insight pool.
        seed_insights: Insights the pool starts with: ``"neutral"``,
            ``"original"`` (the authors', for combinatorial optimisation) or
            a list of your own.
        extraction_prompt: Prompt that asks for insights: ``"neutral"``,
            ``"original"`` or your own text with ``{algorithms}`` where the
            best algorithms go. It must ask for a list with one
            insight per line, each starting with a dash.
        seed: Seed of the method's own random choices, from 0 to 2**32 - 1;
            by default they follow BLADE's run seed.
    """

    def __init__(
        self,
        llm: LLM,
        budget: int,
        name: str = "HiFo-Prompt",
        pop_size: int = 8,
        operators: Sequence[str] = OPERATORS,
        operator_weights: Sequence[float] | None = None,
        n_parents: int = 2,
        insights_per_prompt: int = 3,
        pool_size: int = 30,
        seed_insights: str | Sequence[str] = "neutral",
        extraction_prompt: str = "neutral",
        seed: int | None = None,
    ):
        super().__init__(llm, budget, name)
        _check_int("budget", budget, 0)
        _check_int("pop_size", pop_size, 1)
        _check_int("n_parents", n_parents, 2)
        _check_int("insights_per_prompt", insights_per_prompt, 0)
        _check_int("pool_size", pool_size, 1)
        self.pop_size = pop_size
        self.operators = list(operators)
        unknown = [op for op in self.operators if op not in OPERATORS]
        if unknown or not self.operators:
            raise ValueError(
                f"operators must be one or more of {list(OPERATORS)} "
                f"(got {self.operators!r})."
            )
        self.operator_weights = (
            None if operator_weights is None else [float(w) for w in operator_weights]
        )
        if self.operator_weights is not None and (
            len(self.operator_weights) != len(self.operators)
            or not all(0 <= w <= 1 for w in self.operator_weights)
            or not any(self.operator_weights)
        ):
            raise ValueError(
                "operator_weights must give a probability for each operator, "
                f"not all 0 (got {operator_weights!r})."
            )
        self.n_parents = n_parents
        self.insights_per_prompt = insights_per_prompt
        self.pool_size = pool_size
        if isinstance(seed_insights, str):
            if seed_insights not in ("neutral", "original"):
                raise ValueError(
                    "seed_insights must be 'neutral', 'original' or a list of "
                    f"insights (got {seed_insights!r})."
                )
            self.seed_insights: str | list[str] = seed_insights
        else:
            self.seed_insights = list(seed_insights)
        if (
            extraction_prompt not in ("neutral", "original")
            and "{algorithms}" not in extraction_prompt
        ):
            raise ValueError(
                "extraction_prompt must be 'neutral', 'original' or a text "
                f"that contains '{{algorithms}}' (got {extraction_prompt!r})."
            )
        self.extraction_prompt = extraction_prompt
        if seed is not None:
            _check_int("seed", seed, 0)
            if seed >= 2**32:  # numpy's limit
                raise ValueError(f"seed must be smaller than 2**32 (got {seed}).")
        self.seed = seed
        self.insight_pool: InsightPool | None = None
        self.navigator: EvolutionaryNavigator | None = None

    # region Run.
    def __call__(self, problem: Problem) -> Solution | None:
        """Run HiFo-Prompt on ``problem``.

        Returns:
            Solution: The best solution found (None when ``budget`` is 0).
        """
        self._problem = problem
        self._minimisation = bool(getattr(problem, "minimisation", False))
        self._prompts = OperatorPrompts(problem)
        seed = random.getrandbits(32) if self.seed is None else self.seed
        # Two streams, as the original uses both ``random`` and numpy.
        self._rng = random.Random(seed)
        self._np_rng = np.random.RandomState(seed)
        self.insight_pool = InsightPool(self.pool_size, self._initial_insights())
        self.navigator = EvolutionaryNavigator(self._rng)
        self._best_history: list[float] = []
        self._diversity_history: list[float] = []
        self._evaluations = 0
        self._best: Solution | None = None

        population = self._initial_population()
        generation = 1
        while self._evaluations < self.budget:
            for i, operator in enumerate(self.operators):
                if self._evaluations >= self.budget:
                    break
                if not population:
                    population = self._initial_population(generation)
                    continue
                weight = self.operator_weights[i] if self.operator_weights else 1
                if self._np_rng.rand() >= weight:
                    continue
                offspring = self._batch(population, operator, generation)
                population = self._select(population + offspring)
            generation += 1
        return self._best

    def _initial_insights(self) -> Sequence[str]:
        if self.seed_insights == "neutral":
            return NEUTRAL_SEED_INSIGHTS
        if self.seed_insights == "original":
            return ORIGINAL_SEED_INSIGHTS
        return self.seed_insights

    def _initial_population(self, generation: int = 0) -> list[_Individual]:
        population = []
        for _ in range(_INIT_BATCHES):
            population += self._batch([], "i1", generation)
        return self._select(population)

    def _select(self, individuals: list[_Individual]) -> list[_Individual]:
        """The best ``pop_size`` with distinct objectives, best first."""
        unique: dict[float, _Individual] = {}
        for individual in individuals:
            unique.setdefault(individual.objective, individual)
        return sorted(unique.values(), key=lambda ind: ind.objective)[: self.pop_size]

    def _batch(
        self, population: list[_Individual], operator: str, generation: int
    ) -> list[_Individual]:
        """Up to ``pop_size`` offspring; then update histories and insights."""
        self.insight_pool.update_generation(len(self._best_history))
        offspring = []
        for _ in range(min(self.pop_size, self.budget - self._evaluations)):
            individual = self._offspring(population, operator, generation)
            if individual is not None:
                offspring.append(individual)
        if population and self._evaluations < self.budget:
            self._update_histories(population)
            if self._np_rng.random_sample() < _EXTRACTION_PROBABILITY:
                self._extract_insights(population)
        return offspring

    def _offspring(
        self, population: list[_Individual], operator: str, generation: int
    ) -> _Individual | None:
        """Generate and evaluate one offspring (None if it failed)."""
        solution = self._generate(population, operator)
        if any(solution.code == ind.code for ind in population):
            # One more try; a second duplicate is evaluated.
            solution = self._generate(population, operator)
        solution.generation = generation
        insights = solution.metadata["insights"]

        solution = self._problem(solution)
        self._evaluations += 1
        if isinstance(solution.fitness, Fitness):
            raise ValueError(
                "HiFo-Prompt supports single-objective problems only; "
                f"'{solution.name}' got a multi-objective fitness "
                f"({solution.fitness})."
            )
        if self._best is None or is_better(
            solution.fitness, self._best.fitness, self._minimisation
        ):
            self._best = solution
        objective = to_minimised(solution.fitness, self._minimisation)
        if objective == float("inf"):
            return None
        objective = float(np.round(objective, _OBJECTIVE_DECIMALS))
        credit = insight_credit(objective, [ind.objective for ind in population])
        for insight in insights:
            self.insight_pool.update_tip_stats(insight, credit)
        return _Individual(solution, objective)

    def _generate(self, population: list[_Individual], operator: str) -> Solution:
        """Ask the LLM for one new algorithm."""
        regime, directive = self.navigator.get_guidance(
            self._best_history, self._diversity_history
        )
        rule = self.navigator.last_rule
        insights = self.insight_pool.get_tips(self.insights_per_prompt)
        parents: list[_Individual] = []
        if operator != "i1":
            n = 1
            if operator in CROSSOVERS:
                n = self.n_parents if self.n_parents <= self.pop_size else 2
            size = len(population)
            parents = self._rng.choices(
                population, weights=[1 / (rank + 1 + size) for rank in range(size)], k=n
            )
        prompt = self._prompts.build(operator, parents, insights, directive, regime)
        for _ in range(1 + _MAX_RETRIES):
            response = self.llm.query([{"role": "user", "content": prompt}])
            code, description = _extract_eoh_response(response)
            if code:
                break
        else:
            code, description = response, "No code in the reply."
        solution = Solution(
            code=code,
            name=first_class_name(code) or "AlgorithmName",
            description=description,
            parent_ids=list(dict.fromkeys(p.solution.id for p in parents)),
            operator=operator,
        )
        solution.metadata.update(
            insights=insights, directive=directive, regime=regime, regime_rule=rule
        )
        return solution

    def _update_histories(self, population: list[_Individual]) -> None:
        self._best_history.append(min(ind.objective for ind in population))
        del self._best_history[:-_MAX_HISTORY]
        if len(population) >= 2:
            self._diversity_history.append(
                description_diversity([ind.description for ind in population])
            )
            del self._diversity_history[:-_MAX_HISTORY]

    def _extract_insights(self, population: list[_Individual]) -> None:
        """Ask the LLM for design principles of the best individuals."""
        if len(population) < 3 or self.insights_per_prompt == 0:
            return
        elite = population[: max(1, int(len(population) * _ELITE_FRACTION))]
        template = {
            "neutral": NEUTRAL_EXTRACTION_PROMPT,
            "original": ORIGINAL_EXTRACTION_PROMPT,
        }.get(self.extraction_prompt, self.extraction_prompt)
        prompt = build_extraction_prompt(template, elite)
        response = self.llm.query([{"role": "user", "content": prompt}])
        added = [t for t in parse_insights(response) if self.insight_pool.add_tip(t)]
        log.debug("HiFo-Prompt: %d new insight(s): %s", len(added), added)

    # endregion

    def to_dict(self) -> dict[str, Any]:
        return {
            "method_name": self.name if self.name is not None else "HiFo-Prompt",
            "budget": self.budget,
            **self._params(),
        }

    def get_config(self) -> dict[str, Any]:
        return {
            "name": "HiFo-Prompt",
            "source": SOURCE,
            "config": {"budget": self.budget, **self._params()},
        }

    def _params(self) -> dict[str, Any]:
        return {
            "pop_size": self.pop_size,
            "operators": self.operators,
            "operator_weights": self.operator_weights,
            "n_parents": self.n_parents,
            "insights_per_prompt": self.insights_per_prompt,
            "pool_size": self.pool_size,
            "seed_insights": self.seed_insights,
            "extraction_prompt": self.extraction_prompt,
            "seed": self.seed,
        }


def _check_int(name: str, value: Any, minimum: int) -> None:
    if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum} (got {value!r}).")
