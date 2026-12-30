"""Permutation representation: each value 0..n-1 exactly once (TSP, substitution cipher)."""

from __future__ import annotations

import numpy as np

from ga_framework.chromosomes.base import Chromosome


class PermutationChromosome(Chromosome):
    """Example genes: [3, 1, 0, 2, 4] = visit city 3, then 1, then 0, ...

    Constraint: the genes are a bijection of {0, ..., n-1} (no duplicate, no hole).
    """

    def __init__(self, genes: np.ndarray, check: bool = True):
        super().__init__(genes)
        if check:
            self._check_valid()
            self.genes = self.genes.astype(int)

    @classmethod
    def random(cls, length: int, rng: np.random.Generator) -> "PermutationChromosome":
        return cls(rng.permutation(length))

    def copy(self) -> "PermutationChromosome":
        clone = PermutationChromosome(self.genes, check=False)
        clone.fitness = self.fitness
        return clone

    def is_valid(self) -> bool:
        return bool(np.array_equal(np.sort(self.genes), np.arange(len(self.genes))))

    def repair(self) -> None:
        """Keep the first copy of each value and replace duplicates by missing values.

        OX, PMX, swap and insertion already return valid permutations, so this
        method normally changes nothing. It is a safety net for new operators.
        """
        if self.is_valid():
            return
        n = len(self.genes)
        already_seen: set[int] = set()
        positions_to_fix = []
        for position, value in enumerate(self.genes.tolist()):
            if value in already_seen or not 0 <= value < n:
                positions_to_fix.append(position)
            else:
                already_seen.add(value)
        missing_values = [value for value in range(n) if value not in already_seen]
        self.genes[positions_to_fix] = missing_values

    def distance_to(self, other: Chromosome) -> float:
        """Fraction of positions that differ."""
        return float(np.mean(self.genes != other.genes))
