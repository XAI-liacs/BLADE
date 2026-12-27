"""The evolutionary navigator (foresight) of HiFo-Prompt.

Ported from ``hifo/src/hifo/methods/hifo/evolutionary_navigator.py`` of
https://github.com/Challenger-XJTU/HiFo-Prompt (commit e64ce9e, MIT, see
``LICENSE`` in this folder). The directives are the authors'.
"""

from __future__ import annotations

import random
from collections.abc import Sequence

REGIMES = ("exploration", "exploitation", "balanced")
# Probabilities of the regimes when no rule applies.
REGIME_WEIGHTS = (0.25, 0.25, 0.5)
MIN_IMPROVEMENT = 1e-4
STAGNATION_THRESHOLD = 3
PROGRESS_THRESHOLD = 2
DIVERSITY_THRESHOLD = 0.3

DESIGN_DIRECTIVES: dict[str, list[str]] = {
    "general": [
        "optimizing objective function evaluation criteria",
        "considering long-term impact of current decisions",
        "balancing local optimality with global search strategies",
        "improving algorithm robustness across different problem instances",
        "managing computational complexity and time efficiency",
    ],
    "exploitation": [
        "refining core evaluation and scoring functions",
        "fine-tuning critical algorithm parameters and thresholds",
        "optimizing established successful strategies and patterns",
        "reducing unnecessary computational overhead and redundancy",
        "improving precision of existing heuristics and rules",
    ],
    "exploration": [
        "exploring novel solution construction methodologies",
        "investigating alternative problem decomposition approaches",
        "introducing new randomization or adaptive mechanisms",
        "considering completely different algorithmic paradigms",
        "experimenting with hybrid strategy combinations",
    ],
}


class EvolutionaryNavigator:
    """Chooses a search regime and a design directive for each prompt.

    As in the original, the counters are updated on every call (once per
    offspring), although the best objective only changes between operator
    batches. An improvement is therefore followed by stagnation within the
    same batch: with a population larger than one, the progress rule never
    fires, and the stagnation rule fires from the fourth offspring of a
    batch at the latest, until the best objective improves.

    Args:
        rng: Source of the random choices.
    """

    def __init__(self, rng: random.Random):
        self.rng = rng
        self.stagnation_count = 0
        self.improvement_count = 0
        self.last_best_objective: float | None = None
        #: Why the last regime was chosen: ``start``, ``stagnation``,
        #: ``low_diversity``, ``progress`` or ``random``.
        self.last_rule = "start"

    def get_guidance(
        self, best_history: Sequence[float], diversity_history: Sequence[float]
    ) -> tuple[str, str]:
        """The regime and directive for the next prompt.

        Args:
            best_history: Best objective (minimised) after each batch.
            diversity_history: Population diversity after each batch.

        Returns:
            tuple[str, str]: One of ``REGIMES`` and a design directive.
        """
        # Drawn first in the original too, which fixes the random stream.
        directive = self.rng.choice(DESIGN_DIRECTIVES["general"])
        self.last_rule = "start"
        if len(best_history) < 2:
            return "balanced", directive

        current = best_history[-1]
        if self.last_best_objective is not None:
            if self.last_best_objective - current <= MIN_IMPROVEMENT:
                self.stagnation_count += 1
                self.improvement_count = 0
            else:
                self.improvement_count += 1
                self.stagnation_count = 0
        self.last_best_objective = current

        if self.stagnation_count >= STAGNATION_THRESHOLD:
            regime, self.last_rule = "exploration", "stagnation"
        elif diversity_history and diversity_history[-1] < DIVERSITY_THRESHOLD:
            regime, self.last_rule = "exploration", "low_diversity"
        elif self.improvement_count >= PROGRESS_THRESHOLD:
            regime, self.last_rule = "exploitation", "progress"
        else:
            self.last_rule = "random"
            regime = self.rng.choices(REGIMES, weights=REGIME_WEIGHTS, k=1)[0]
        if regime == "balanced":
            directives = (
                DESIGN_DIRECTIVES["general"]
                + DESIGN_DIRECTIVES["exploitation"]
                + DESIGN_DIRECTIVES["exploration"]
            )
        else:
            directives = DESIGN_DIRECTIVES[regime]
        return regime, self.rng.choice(directives)


def description_diversity(descriptions: Sequence[str]) -> float:
    """Fraction of pairs whose descriptions are not exactly equal."""
    n = len(descriptions)
    different = sum(
        descriptions[i] != descriptions[j] for i in range(n) for j in range(i + 1, n)
    )
    return different / (n * (n - 1) / 2)
