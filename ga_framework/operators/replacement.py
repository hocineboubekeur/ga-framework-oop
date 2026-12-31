"""Replacement: build generation t+1 from the parents and their offspring."""

from __future__ import annotations

from abc import ABC, abstractmethod

from ga_framework.core.population import Population
from ga_framework.utils.randomness import RandomComponent


class ReplacementStrategy(RandomComponent, ABC):
    """Contract: ``replace`` returns a new population of the same size as the parents."""

    @abstractmethod
    def replace(self, parents: Population, offspring: Population) -> Population:
        """Choose the survivors."""

    def offspring_count(self, population_size: int) -> int:
        """How many children the engine must create at each generation."""
        return population_size

    def set_elitism_rate(self, rate: float) -> None:
        """Receive the ``elitism_rate`` parameter of the engine."""
        if rate > 0:
            raise ValueError(
                f"{type(self).__name__} has no elitism. Use ElitistReplacement."
            )


class GenerationalReplacement(ReplacementStrategy):
    """All the parents die. Strong exploration, but the best solution can be lost."""

    def replace(self, parents: Population, offspring: Population) -> Population:
        return Population(list(offspring), parents.minimize)


class ElitistReplacement(ReplacementStrategy):
    """Keep the top E % of the parents + the best (100 - E) % of the offspring.

    The best fitness can never get worse from one generation to the next.
    """

    def __init__(self, elitism_rate: float = 0.05):
        super().__init__()
        self.set_elitism_rate(elitism_rate)

    def set_elitism_rate(self, rate: float) -> None:
        if not 0.0 <= rate < 1.0:
            raise ValueError("elitism_rate must be in [0, 1).")
        self.elitism_rate = rate

    def elite_count(self, population_size: int) -> int:
        """At least one elite, except if the rate is exactly 0."""
        if self.elitism_rate == 0:
            return 0
        return max(1, round(self.elitism_rate * population_size))

    def replace(self, parents: Population, offspring: Population) -> Population:
        size = len(parents)
        n_elites = self.elite_count(size)
        elites = [parent.clone() for parent in parents.sorted_best_first()[:n_elites]]
        survivors = offspring.sorted_best_first()[: size - n_elites]
        return Population(elites + survivors, parents.minimize)


class SteadyStateReplacement(ReplacementStrategy):
    """Only the ``k`` worst individuals are replaced, the others stay alive."""

    def __init__(self, k: int = 2):
        super().__init__()
        if k < 1:
            raise ValueError("k must be at least 1.")
        self.k = k

    def offspring_count(self, population_size: int) -> int:
        return min(self.k, population_size - 1)

    def replace(self, parents: Population, offspring: Population) -> Population:
        survivors = parents.sorted_best_first()[: len(parents) - len(offspring)]
        return Population(survivors + list(offspring), parents.minimize)
