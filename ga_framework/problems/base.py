"""Abstract problem: the only thing the engine knows about what it optimizes."""

from __future__ import annotations

import math
from abc import ABC, abstractmethod

from ga_framework.chromosomes.base import Chromosome
from ga_framework.utils.randomness import RandomComponent


class Problem(RandomComponent, ABC):
    """To solve a new problem, inherit from this class and write two methods."""

    @abstractmethod
    def create_random_chromosome(self) -> Chromosome:
        """Factory method returning a valid random chromosome."""

    @abstractmethod
    def evaluate(self, chromosome: Chromosome) -> float:
        """Computes scalar objective value for the given chromosome."""

    # ----- Called by the framework -----

    def checked_evaluate(self, chromosome: Chromosome) -> float:
        """``evaluate`` + a safety check.

        NaN ("not a number") cannot be compared: it would silently win against every
        other solution. Return ``inf`` (or ``-inf``) for an impossible solution.
        """
        value = float(self.evaluate(chromosome))
        if math.isnan(value):
            raise ValueError(f"{type(self).__name__}.evaluate returned NaN for {chromosome}")
        return value

    # ----- Optional hooks: the default versions are enough for most problems -----

    def update(self, generation: int) -> bool:
        """Called at each generation. Return True if the objective itself changed.

        Only useful for time-varying objectives such as dynamic penalties: old
        fitness values are then out of date and the engine evaluates again.
        """
        return False

    def describe(self, chromosome: Chromosome) -> str:
        """Human-readable version of a solution (used in the demo)."""
        return str(chromosome.genes.tolist())
