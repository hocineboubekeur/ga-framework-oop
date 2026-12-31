"""Binary representation: genes are strictly 0 or 1 (feature selection, knapsack)."""

from __future__ import annotations

import numpy as np

from ga_framework.chromosomes.base import Chromosome


class BinaryChromosome(Chromosome):
    """Example genes: [1, 0, 1, 1, 0, 0, 1]."""

    def __init__(self, genes: np.ndarray, check: bool = True):
        super().__init__(genes)
        if check:
            self._check_valid()
            self.genes = self.genes.astype(np.int8)

    @classmethod
    def random(cls, length: int, rng: np.random.Generator) -> "BinaryChromosome":
        """Each bit is 0 or 1 with probability 1/2."""
        return cls(rng.integers(0, 2, size=length))

    def copy(self) -> "BinaryChromosome":
        clone = BinaryChromosome(self.genes, check=False)
        clone.fitness = self.fitness
        return clone

    def is_valid(self) -> bool:
        return bool(np.all((self.genes == 0) | (self.genes == 1)))

    def repair(self) -> None:
        """Round every gene to the nearest bit."""
        self.genes = (self.genes > 0.5).astype(np.int8)

    def distance_to(self, other: Chromosome) -> float:
        """Hamming distance: fraction of positions that differ."""
        return float(np.mean(self.genes != other.genes))
