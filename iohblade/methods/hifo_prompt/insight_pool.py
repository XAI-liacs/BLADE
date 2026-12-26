"""The insight pool (hindsight) of HiFo-Prompt.

Ported from ``hifo/src/hifo/methods/hifo/insight_pool.py`` of
https://github.com/Challenger-XJTU/HiFo-Prompt (commit e64ce9e, MIT, see
``LICENSE`` in this folder). Only the retrieval strategy the authors use
(``adaptive``) is kept.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

# An insight is refused when it is more similar than this to one in the pool.
SIMILARITY_THRESHOLD = 0.7
USAGE_PENALTY = 0.1
RECENCY_BONUS = 0.2
RECENCY_WINDOW = 2
EMA_RATE = 0.3
DECAY_RATE = 0.01
PROBATION_USES = 3


class InsightPool:
    """A bounded set of design principles with a learned effectiveness.

    Time (``current_generation``) is whatever the caller passes to
    :meth:`update_generation`. As in the original, HiFo-Prompt advances it
    once per operator batch, not once per generation.

    Args:
        max_size: Capacity of the pool.
        initial_tips: Insights the pool starts with.
    """

    def __init__(self, max_size: int = 30, initial_tips: Sequence[str] = ()):
        self.max_size = max_size
        self.tips: list[str] = []
        self.tip_stats: dict[str, dict[str, Any]] = {}
        self.current_generation = 0
        for tip in initial_tips:
            self.add_tip(tip)

    def add_tip(self, tip: str) -> bool:
        """Add an insight, evicting another one when the pool is full.

        Returns:
            bool: False if the insight is too similar to one in the pool.
        """
        if any(self.similarity(tip, t) > SIMILARITY_THRESHOLD for t in self.tips):
            return False
        if len(self.tips) >= self.max_size:
            self._evict()
        self.tips.append(tip)
        self.tip_stats[tip] = {
            "used_count": 0,
            "effectiveness": 0.0,
            "last_used_generation": self.current_generation,
        }
        return True

    def _evict(self) -> None:
        """Remove the insight with the lowest decayed effectiveness.

        Insights used fewer than ``PROBATION_USES`` times are exempt; if all
        are, the least recently used one goes.
        """
        tested = [
            t for t in self.tips if self.tip_stats[t]["used_count"] >= PROBATION_USES
        ]
        if tested:
            evicted = min(tested, key=self._eviction_score)
        else:
            evicted = min(
                self.tips, key=lambda t: self.tip_stats[t]["last_used_generation"]
            )
        self.tips.remove(evicted)
        del self.tip_stats[evicted]

    def _eviction_score(self, tip: str) -> float:
        stats = self.tip_stats[tip]
        idle = self.current_generation - stats["last_used_generation"]
        return stats["effectiveness"] - idle * DECAY_RATE

    def update_generation(self, generation: int) -> None:
        self.current_generation = generation

    def get_tips(self, k: int = 3) -> list[str]:
        """The ``k`` insights with the highest utility; counts as a use."""
        if len(self.tips) <= k:
            selected = list(self.tips)
        else:
            selected = sorted(self.tips, key=self._utility, reverse=True)[:k]
        for tip in selected:
            self.tip_stats[tip]["used_count"] += 1
            self.tip_stats[tip]["last_used_generation"] = self.current_generation
        return selected

    def _utility(self, tip: str) -> float:
        stats = self.tip_stats[tip]
        idle = self.current_generation - stats["last_used_generation"]
        return (
            stats["effectiveness"]
            + -USAGE_PENALTY * math.log(stats["used_count"] + 1)
            + (RECENCY_BONUS if idle <= RECENCY_WINDOW else 0)
        )

    def update_tip_stats(self, tip: str, effectiveness: float) -> None:
        """Credit an insight (moving average); evicted ones are ignored."""
        if tip not in self.tip_stats:
            return
        stats = self.tip_stats[tip]
        value = (1 - EMA_RATE) * stats["effectiveness"] + EMA_RATE * effectiveness
        stats["effectiveness"] = max(-1.0, min(1.0, value))
        stats["last_used_generation"] = self.current_generation

    @staticmethod
    def similarity(tip1: str, tip2: str) -> float:
        """Shared words divided by the size of the larger word set.

        The paper calls this Jaccard similarity, which divides by the size
        of the union and is never larger than this.
        """
        words1 = set(tip1.lower().split())
        words2 = set(tip2.lower().split())
        if not words1 or not words2:
            return 0.0
        return len(words1 & words2) / max(len(words1), len(words2))


def insight_credit(
    objective: float, population_objectives: Sequence[float], minimisation: bool = True
) -> float:
    """Credit of the insights in a prompt, from how good the offspring is.

    The original's ``calculate_insight_effectiveness``, which is written for
    minimisation; objectives of a maximisation problem are negated first.

    Args:
        objective: Objective of the offspring.
        population_objectives: Objectives of the population it came from.
        minimisation: Whether lower objectives are better.

    Returns:
        float: 0 without a population, 0.1 when all its objectives are
        equal, else a value in [-1, 1].
    """
    if not population_objectives:
        return 0.0
    sign = 1 if minimisation else -1
    objective = sign * objective
    objectives = [sign * o for o in population_objectives]
    best, worst = min(objectives), max(objectives)
    average = sum(objectives) / len(objectives)
    if worst == best:
        return 0.1
    performance = (worst - objective) / (worst - best)
    if objective <= best:
        credit = 0.8 + 0.2 * performance
    elif objective <= average:
        credit = 0.2 + 0.6 * performance
    else:
        credit = -0.3 + 0.5 * performance
    return max(-1.0, min(1.0, credit))
