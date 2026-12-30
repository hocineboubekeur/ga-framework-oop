"""Mutation: small random changes that keep diversity in the population."""

from __future__ import annotations

from abc import ABC, abstractmethod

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


class MutationOperator(RandomComponent, ChromosomeOperator, ABC):
    """Contract of every mutation.

    Meaning of ``probability`` (Pm):
      * bit-flip, Gaussian, uniform, polynomial, random resetting:
        probability for EACH GENE to change;
      * swap, insertion: probability for the CHROMOSOME to receive one move
        (changing a single gene of a permutation is impossible).

    Design: ``mutate`` is a Template Method. It manages the probability, the
    validity and the dirty flag. Subclasses only write ``_mutated_genes``.
    """

    def __init__(self, probability: float = 0.1):
        super().__init__()
        self.probability = check_probability(probability, "mutation probability")

    def mutate(self, chromosome: Chromosome, probability: float | None = None) -> bool:
        """Mutate ``chromosome`` in place. Return True if at least one gene changed.

        ``probability`` lets the engine (Adaptive GA) replace the default value.
        """
        pm = self.probability if probability is None else probability
        old_genes = chromosome.genes
        chromosome.genes = self._mutated_genes(chromosome, pm)
        chromosome.repair()
        changed = not np.array_equal(old_genes, chromosome.genes)
        if changed:
            chromosome.fitness = None  # dirty flag: must be evaluated again
        return changed

    @abstractmethod
    def _mutated_genes(self, chromosome: Chromosome, pm: float) -> np.ndarray:
        """Return a NEW array of genes (never modify ``chromosome.genes``)."""

    def _choose_genes(self, chromosome: Chromosome, pm: float) -> np.ndarray:
        """Boolean mask: True where the gene must mutate."""
        return self.rng.random(len(chromosome)) < pm


class BitFlipMutation(MutationOperator):
    """Binary: 0 becomes 1 and 1 becomes 0."""

    compatible_with = (BinaryChromosome,)

    def _mutated_genes(self, chromosome, pm):
        chosen = self._choose_genes(chromosome, pm)
        return np.where(chosen, 1 - chromosome.genes, chromosome.genes)


class GaussianMutation(MutationOperator):
    """Real: x' = clip(x + N(0, sigma), L, U).

    ``sigma`` is a fraction of the width of the box: 0.1 means 10 % of (U - L).
    Small sigma = local refinement, large sigma = escape from local optima.
    """

    compatible_with = (RealChromosome,)

    def __init__(self, probability: float = 0.1, sigma: float = 0.1):
        super().__init__(probability)
        self.sigma = sigma

    def _mutated_genes(self, chromosome, pm):
        chosen = self._choose_genes(chromosome, pm)
        width = chromosome.upper - chromosome.lower
        noise = self.rng.normal(0.0, self.sigma, size=len(chromosome)) * width
        return np.where(chosen, chromosome.genes + noise, chromosome.genes)


class UniformMutation(MutationOperator):
    """Real: the gene is replaced by a uniform random value of its box."""

    compatible_with = (RealChromosome,)

    def _mutated_genes(self, chromosome, pm):
        chosen = self._choose_genes(chromosome, pm)
        new_values = self.rng.uniform(chromosome.lower, chromosome.upper)
        return np.where(chosen, new_values, chromosome.genes)


class PolynomialMutation(MutationOperator):
    """Real: polynomial distribution of Deb. A large ``eta`` gives small steps.

    x' = x + delta * (U - L), where delta is in [-1, 1] and mostly close to 0.
    """

    compatible_with = (RealChromosome,)

    def __init__(self, probability: float = 0.1, eta: float = 20.0):
        super().__init__(probability)
        self.eta = eta

    def _mutated_genes(self, chromosome, pm):
        chosen = self._choose_genes(chromosome, pm)
        u = self.rng.random(len(chromosome))
        exponent = 1.0 / (self.eta + 1.0)
        delta = np.where(
            u < 0.5,
            (2.0 * u) ** exponent - 1.0,
            1.0 - (2.0 * (1.0 - u)) ** exponent,
        )
        width = chromosome.upper - chromosome.lower
        return np.where(chosen, chromosome.genes + delta * width, chromosome.genes)


class RandomResettingMutation(MutationOperator):
    """Integer: the gene is replaced by a random integer of its domain."""

    compatible_with = (IntegerChromosome,)

    def _mutated_genes(self, chromosome, pm):
        chosen = self._choose_genes(chromosome, pm)
        new_values = self.rng.integers(chromosome.lower, chromosome.upper, endpoint=True)
        return np.where(chosen, new_values, chromosome.genes)


class SwapMutation(MutationOperator):
    """Permutation: exchange two positions. [3,1,5,2,4] -> [3,2,5,1,4]"""

    compatible_with = (PermutationChromosome,)

    def _mutated_genes(self, chromosome, pm):
        genes = chromosome.genes.copy()
        if len(genes) > 1 and self.rng.random() < pm:  # one gene: nothing to move
            i, j = self.rng.choice(len(genes), size=2, replace=False)
            genes[i], genes[j] = genes[j], genes[i]
        return genes


class InsertionMutation(MutationOperator):
    """Permutation: take one value out and insert it at another position."""

    compatible_with = (PermutationChromosome,)

    def _mutated_genes(self, chromosome, pm):
        genes = chromosome.genes.copy()
        if len(genes) > 1 and self.rng.random() < pm:  # one gene: nothing to move
            origin, destination = self.rng.choice(len(genes), size=2, replace=False)
            value = genes[origin]
            genes = np.insert(np.delete(genes, origin), destination, value)
        return genes
