"""Rosenbrock function: f(x, y) = (1 - x)^2 + 100 (y - x^2)^2, minimum 0 at (1, 1).

Two encodings of the SAME problem, to compare them (application D1):
  * RosenbrockProblem        -> RealChromosome   (genes = x, y)
  * BinaryRosenbrockProblem  -> BinaryChromosome (genes = bits of x and y)
"""

from __future__ import annotations

import numpy as np

from ga_framework.chromosomes import BinaryChromosome, Chromosome, RealChromosome
from ga_framework.problems.base import Problem


def rosenbrock(x: np.ndarray) -> float:
    """General formula in any dimension. In 2D it is the formula of the specification."""
    return float(np.sum((1.0 - x[:-1]) ** 2 + 100.0 * (x[1:] - x[:-1] ** 2) ** 2))


class RosenbrockProblem(Problem):
    def __init__(self, dimension: int = 2, lower: float = -5.0, upper: float = 5.0):
        super().__init__()
        self.lower = np.full(dimension, lower)
        self.upper = np.full(dimension, upper)

    def create_random_chromosome(self) -> RealChromosome:
        return RealChromosome.random(self.lower, self.upper, self.rng)

    def evaluate(self, chromosome: Chromosome) -> float:
        return rosenbrock(chromosome.genes)

    def describe(self, chromosome: Chromosome) -> str:
        return "(" + ", ".join(f"{value:.5f}" for value in chromosome.genes) + ")"


class BinaryRosenbrockProblem(Problem):
    """Each variable is written with ``bits`` bits, so its precision is limited:

    precision = (upper - lower) / (2^bits - 1), about 0.00015 for 16 bits on [-5, 5].
    """

    def __init__(
        self, dimension: int = 2, bits: int = 16, lower: float = -5.0, upper: float = 5.0
    ):
        super().__init__()
        self.dimension = dimension
        self.bits = bits
        self.lower = lower
        self.upper = upper
        self.powers_of_two = 2 ** np.arange(bits - 1, -1, -1)

    def create_random_chromosome(self) -> BinaryChromosome:
        return BinaryChromosome.random(self.dimension * self.bits, self.rng)

    def decode(self, chromosome: Chromosome) -> np.ndarray:
        """bits -> integer in [0, 2^bits - 1] -> real number in [lower, upper]."""
        bits_per_variable = chromosome.genes.reshape(self.dimension, self.bits)
        integers = bits_per_variable @ self.powers_of_two
        fraction = integers / (2**self.bits - 1)
        return self.lower + fraction * (self.upper - self.lower)

    def evaluate(self, chromosome: Chromosome) -> float:
        return rosenbrock(self.decode(chromosome))

    def describe(self, chromosome: Chromosome) -> str:
        return "(" + ", ".join(f"{value:.5f}" for value in self.decode(chromosome)) + ")"
