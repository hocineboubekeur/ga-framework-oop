"""Individual = one chromosome + its fitness + clone()."""

from __future__ import annotations

from ga_framework.chromosomes.base import Chromosome


class Individual:
    """A member of the population.

    The chromosome only describes a solution. The individual is what the
    evolution manipulates: it can be compared, ranked and cloned.
    """

    def __init__(self, chromosome: Chromosome):
        self.chromosome = chromosome

    @property
    def fitness(self) -> float | None:
        """Objective value, or None if the individual was never evaluated."""
        return self.chromosome.fitness

    @fitness.setter
    def fitness(self, value: float | None) -> None:
        self.chromosome.fitness = value

    @property
    def is_evaluated(self) -> bool:
        return self.fitness is not None

    def clone(self) -> "Individual":
        """Independent copy: changing the clone never changes the original.

        Writing ``child = elite`` would only copy a reference. Mutating ``child``
        would then also destroy ``elite``. This is why we always clone first.
        """
        return Individual(self.chromosome.copy())

    def is_better_than(self, other: "Individual", minimize: bool) -> bool:
        if minimize:
            return self.fitness < other.fitness
        return self.fitness > other.fitness

    def __repr__(self) -> str:
        return f"Individual(fitness={self.fitness}, genes={self.chromosome.genes.tolist()})"
