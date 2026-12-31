"""Crossover: combine two parents to create two children."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Tuple

import numpy as np

from ga_framework.chromosomes import (
    BinaryChromosome,
    Chromosome,
    IntegerChromosome,
    PermutationChromosome,
    RealChromosome,
)
from ga_framework.operators.compatibility import ChromosomeOperator, check_probability
from ga_framework.utils.randomness import RandomComponent


class CrossoverOperator(RandomComponent, ChromosomeOperator, ABC):
    """Contract of every crossover.

    ``probability`` is Pc. The ENGINE draws the random number and decides whether
    the pair mates, so ``crossover`` itself always recombines.
    Parents are never modified.
    """

    def __init__(self, probability: float = 0.9):
        super().__init__()
        self.probability = check_probability(probability, "crossover probability")

    @abstractmethod
    def crossover(
        self, parent1: Chromosome, parent2: Chromosome
    ) -> Tuple[Chromosome, Chromosome]:
        """Return two new valid children."""

    def _build_children(
        self,
        parent1: Chromosome,
        parent2: Chromosome,
        genes1: np.ndarray,
        genes2: np.ndarray,
    ) -> Tuple[Chromosome, Chromosome]:
        """Last step of every crossover: wrap the new genes in chromosomes.

        If a child is identical to one of its parents, it keeps the known fitness
        (no useless evaluation).
        """
        children = []
        for genes in (genes1, genes2):
            child = parent1.with_genes(genes)
            for parent in (parent1, parent2):
                if np.array_equal(child.genes, parent.genes):
                    child.fitness = parent.fitness
            children.append(child)
        return children[0], children[1]


# ---------------------------------------------------------------------------
# Binary and integer chromosomes
# ---------------------------------------------------------------------------


class OnePointCrossover(CrossoverOperator):
    """Cut both parents at the same place and exchange the tails.

    101|100 + 010|011  ->  101|011 and 010|100
    """

    compatible_with = (BinaryChromosome, IntegerChromosome)

    def crossover(self, parent1, parent2):
        # cut is in 1 .. n-1: never an empty part (max: chromosome of a single gene)
        cut = self.rng.integers(1, max(2, len(parent1)))
        a, b = parent1.genes, parent2.genes
        genes1 = np.concatenate([a[:cut], b[cut:]])
        genes2 = np.concatenate([b[:cut], a[cut:]])
        return self._build_children(parent1, parent2, genes1, genes2)


class TwoPointCrossover(CrossoverOperator):
    """Exchange the segment between two cut points."""

    compatible_with = (BinaryChromosome, IntegerChromosome)

    def crossover(self, parent1, parent2):
        start, end = np.sort(self.rng.choice(len(parent1) + 1, size=2, replace=False))
        genes1, genes2 = parent1.genes.copy(), parent2.genes.copy()
        genes1[start:end] = parent2.genes[start:end]
        genes2[start:end] = parent1.genes[start:end]
        return self._build_children(parent1, parent2, genes1, genes2)


class UniformCrossover(CrossoverOperator):
    """Each gene is swapped independently with probability ``swap_probability``."""

    compatible_with = (BinaryChromosome, IntegerChromosome)

    def __init__(self, probability: float = 0.9, swap_probability: float = 0.5):
        super().__init__(probability)
        self.swap_probability = check_probability(swap_probability, "swap_probability")

    def crossover(self, parent1, parent2):
        swap = self.rng.random(len(parent1)) < self.swap_probability
        genes1 = np.where(swap, parent2.genes, parent1.genes)
        genes2 = np.where(swap, parent1.genes, parent2.genes)
        return self._build_children(parent1, parent2, genes1, genes2)


# ---------------------------------------------------------------------------
# Real-valued chromosomes
# ---------------------------------------------------------------------------


class ArithmeticCrossover(CrossoverOperator):
    """Weighted average of the parents: child = w * a + (1 - w) * b, w in [0, 1].

    The children are always BETWEEN the parents, so the population can only shrink.
    """

    compatible_with = (RealChromosome,)

    def crossover(self, parent1, parent2):
        w = self.rng.random()
        a, b = parent1.genes, parent2.genes
        genes1 = w * a + (1 - w) * b
        genes2 = (1 - w) * a + w * b
        return self._build_children(parent1, parent2, genes1, genes2)


class BlendCrossover(CrossoverOperator):
    """BLX-alpha: uniform draw in [min - alpha*d, max + alpha*d], with d = |a - b|.

    alpha > 0 lets the children leave the interval of the parents (exploration).
    """

    compatible_with = (RealChromosome,)

    def __init__(self, probability: float = 0.9, alpha: float = 0.5):
        super().__init__(probability)
        self.alpha = alpha

    def crossover(self, parent1, parent2):
        smallest = np.minimum(parent1.genes, parent2.genes)
        largest = np.maximum(parent1.genes, parent2.genes)
        margin = self.alpha * (largest - smallest)
        genes1 = self.rng.uniform(smallest - margin, largest + margin)
        genes2 = self.rng.uniform(smallest - margin, largest + margin)
        return self._build_children(parent1, parent2, genes1, genes2)


class SimulatedBinaryCrossover(CrossoverOperator):
    """SBX (Deb & Agrawal, 1995).

    A random spread factor beta says how far the children are from the parents:

        child1 = 0.5 * [(1 + beta) * a + (1 - beta) * b]
        child2 = 0.5 * [(1 - beta) * a + (1 + beta) * b]

    beta = 1 -> children = parents, beta < 1 -> closer together, beta > 1 -> further
    apart. A large ``eta`` (distribution index eta_c) concentrates beta around 1, so
    the children stay close to the parents. The mean of the two children is always
    the mean of the two parents.
    """

    compatible_with = (RealChromosome,)

    def __init__(self, probability: float = 0.9, eta: float = 15.0):
        super().__init__(probability)
        self.eta = eta

    def crossover(self, parent1, parent2):
        u = self.rng.random(len(parent1))
        exponent = 1.0 / (self.eta + 1.0)
        beta = np.where(
            u <= 0.5,
            (2.0 * u) ** exponent,
            (1.0 / (2.0 * (1.0 - u))) ** exponent,
        )
        a, b = parent1.genes, parent2.genes
        genes1 = 0.5 * ((1 + beta) * a + (1 - beta) * b)
        genes2 = 0.5 * ((1 - beta) * a + (1 + beta) * b)
        return self._build_children(parent1, parent2, genes1, genes2)


# ---------------------------------------------------------------------------
# Permutation chromosomes
# ---------------------------------------------------------------------------


class PermutationCrossover(CrossoverOperator):
    """Shared part of OX and PMX: choose a segment, then build the two children."""

    compatible_with = (PermutationChromosome,)

    def crossover(self, parent1, parent2):
        start, end = np.sort(self.rng.choice(len(parent1) + 1, size=2, replace=False))
        # Plain Python lists are faster than NumPy for gene-by-gene work.
        a, b = parent1.genes.tolist(), parent2.genes.tolist()
        genes1 = np.array(self.make_child(a, b, start, end))
        genes2 = np.array(self.make_child(b, a, start, end))
        return self._build_children(parent1, parent2, genes1, genes2)

    @staticmethod
    @abstractmethod
    def make_child(keeper: list, filler: list, start: int, end: int) -> list:
        """Child that keeps ``keeper[start:end]`` and takes the rest from ``filler``."""


class OrderCrossover(PermutationCrossover):
    """OX: keep a segment of parent 1, fill the rest in the ORDER of parent 2.

    Example of the project specification (Figure 3):
        parent 1 = 1 2 [3 4 5] 6 7      parent 2 = 4 7 1 6 2 3 5
        1. copy the segment 3 4 5 from parent 1;
        2. read parent 2 circularly after the 2nd cut, skip 3 4 5  ->  7 1 6 2;
        3. fill the empty places from left to right.
        child    = 7 1 [3 4 5] 6 2
    """

    @staticmethod
    def make_child(keeper, filler, start, end):
        segment = keeper[start:end]
        in_segment = set(segment)
        circular_filler = filler[end:] + filler[:end]
        remaining = [value for value in circular_filler if value not in in_segment]
        return remaining[:start] + segment + remaining[start:]


class PartiallyMappedCrossover(PermutationCrossover):
    """PMX: keep a segment of parent 1, keep the POSITIONS of parent 2 elsewhere.

    If a value of parent 2 is already in the segment, there is a conflict. The
    segment defines a mapping (value of parent 1 -> value of parent 2 at the same
    position) that we follow until the value is free.

    Example with the segment [2:5]:
        parent 1 = 1 2 [3 4 5] 6 7      parent 2 = 4 7 1 6 2 3 5
        mapping  : 3 -> 1, 4 -> 6, 5 -> 2
        position 0: 4 is taken -> 6        position 1: 7 is free
        position 5: 3 is taken -> 1        position 6: 5 is taken -> 2
        child    = 6 7 [3 4 5] 1 2
    """

    @staticmethod
    def make_child(keeper, filler, start, end):
        mapping = dict(zip(keeper[start:end], filler[start:end]))
        child = list(keeper)
        outside_segment = list(range(start)) + list(range(end, len(keeper)))
        for position in outside_segment:
            value = filler[position]
            while value in mapping:  # already used in the segment
                value = mapping[value]
            child[position] = value
        return child
