"""BONUS - Contract of a multi-objective problem + the ZDT1 benchmark."""

from __future__ import annotations

from abc import abstractmethod

import numpy as np

from ga_framework.chromosomes import Chromosome, RealChromosome
from ga_framework.problems.base import Problem


class MultiObjectiveProblem(Problem):
    """All the objectives are minimized."""

    @abstractmethod
    def evaluate_objectives(self, chromosome: Chromosome) -> np.ndarray:
        """Return the vector [f1, f2, ...]."""

    def evaluate(self, chromosome: Chromosome) -> float:
        """The engine needs a number. ParetoReplacement overwrites it with the rank."""
        return float(self.evaluate_objectives(chromosome).sum())


class ZDT1Problem(MultiObjectiveProblem):
    """Classical benchmark. The true Pareto front is f2 = 1 - sqrt(f1)."""

    def __init__(self, dimension: int = 10):
        super().__init__()
        self.lower = np.zeros(dimension)
        self.upper = np.ones(dimension)

    def create_random_chromosome(self) -> RealChromosome:
        return RealChromosome.random(self.lower, self.upper, self.rng)

    def evaluate_objectives(self, chromosome: Chromosome) -> np.ndarray:
        x = chromosome.genes
        f1 = x[0]
        g = 1.0 + 9.0 * x[1:].mean()
        f2 = g * (1.0 - np.sqrt(f1 / g))
        return np.array([f1, f2])
