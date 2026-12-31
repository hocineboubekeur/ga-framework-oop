"""Real-valued representation: floats inside box bounds (functions, PID, system ID)."""

from __future__ import annotations

import numpy as np

from ga_framework.chromosomes.base import Chromosome


class RealChromosome(Chromosome):
    """Example genes: [0.25, 1.8, -0.7, 3.2], with lower[i] <= genes[i] <= upper[i]."""

    def __init__(
        self,
        genes: np.ndarray,
        lower: np.ndarray,
        upper: np.ndarray,
        check: bool = True,
    ):
        super().__init__(np.asarray(genes, dtype=float))
        self.lower = lower
        self.upper = upper
        if check:  # data given by the user: copy the bounds and verify everything
            self.lower = np.array(lower, dtype=float)
            self.upper = np.array(upper, dtype=float)
            self._check_valid()

    @classmethod
    def random(
        cls, lower: np.ndarray, upper: np.ndarray, rng: np.random.Generator
    ) -> "RealChromosome":
        """Each gene is uniform between its own bounds."""
        return cls(rng.uniform(lower, upper), lower, upper)

    def copy(self) -> "RealChromosome":
        # The bounds never change, so they can safely be shared between copies.
        clone = RealChromosome(self.genes, self.lower, self.upper, check=False)
        clone.fitness = self.fitness
        return clone

    def is_valid(self) -> bool:
        return bool(np.all((self.genes >= self.lower) & (self.genes <= self.upper)))

    def repair(self) -> None:
        """Bring every gene that left the box back to the nearest bound."""
        self.genes = np.minimum(np.maximum(self.genes, self.lower), self.upper)

    def distance_to(self, other: Chromosome) -> float:
        """Mean absolute difference, each gene being scaled by the width of its box."""
        width = self.upper - self.lower
        # A gene with lower == upper is a constant: its difference is always 0. We
        # divide by 1 instead of 0, otherwise the diversity would be NaN.
        safe_width = np.where(width > 0, width, 1.0)
        return float(np.mean(np.abs(self.genes - other.genes) / safe_width))
