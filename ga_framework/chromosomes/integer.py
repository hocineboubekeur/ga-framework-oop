"""Integer representation: whole numbers inside bounds (hyperparameters, scheduling)."""

from __future__ import annotations

import numpy as np

from ga_framework.chromosomes.base import Chromosome


class IntegerChromosome(Chromosome):
    """Example genes: [3, 1, 5, 2, 4]. Bounds are INCLUSIVE and duplicates are allowed."""

    def __init__(
        self,
        genes: np.ndarray,
        lower: np.ndarray,
        upper: np.ndarray,
        check: bool = True,
    ):
        super().__init__(genes)
        self.lower = lower
        self.upper = upper
        if check:  # data given by the user: copy the bounds and verify everything
            self.lower = np.array(lower, dtype=int)
            self.upper = np.array(upper, dtype=int)
            self._check_valid()
            self.genes = self.genes.astype(int)

    @classmethod
    def random(
        cls, lower: np.ndarray, upper: np.ndarray, rng: np.random.Generator
    ) -> "IntegerChromosome":
        return cls(rng.integers(lower, upper, endpoint=True), lower, upper)

    def copy(self) -> "IntegerChromosome":
        clone = IntegerChromosome(self.genes, self.lower, self.upper, check=False)
        clone.fitness = self.fitness
        return clone

    def is_valid(self) -> bool:
        whole_numbers = np.all(self.genes == np.round(self.genes))
        inside_bounds = np.all((self.genes >= self.lower) & (self.genes <= self.upper))
        return bool(whole_numbers and inside_bounds)

    def repair(self) -> None:
        """Round to the nearest integer, then bring back inside the bounds."""
        rounded = np.rint(self.genes).astype(int)
        self.genes = np.minimum(np.maximum(rounded, self.lower), self.upper)

    def distance_to(self, other: Chromosome) -> float:
        """Fraction of positions that differ."""
        return float(np.mean(self.genes != other.genes))
