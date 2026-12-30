from abc import ABC, abstractmethod
from typing import Tuple
import numpy as np

from ..chromosomes.base import Chromosome
from ..chromosomes.binary import BinaryChromosome
from ..chromosomes.real import RealChromosome
from ..chromosomes.integer import IntegerChromosome
from ..chromosomes.permutation import PermutationChromosome


class MutationOperator(ABC):
    """Abstract base class for mutation operators."""

    def __init__(self, compatible_chromosomes: Tuple[type[Chromosome], ...] = ()) -> None:
        self.compatible_chromosomes = compatible_chromosomes

    def check_compatibility(self, chromosome: Chromosome) -> None:
        """Check if the chromosome is compatible with this mutation operator."""
        if not isinstance(chromosome, self.compatible_chromosomes):
            raise TypeError(
                f"Mutation operator {type(self).__name__} is not compatible with {type(chromosome).__name__}."
            )

    @abstractmethod
    def mutate(self, chromosome: Chromosome, rng: np.random.Generator) -> Chromosome:
        """Apply mutation to a chromosome. Must return a new chromosome object."""


# This type of mutation is for BinaryChromosome (0s and 1s)
# and flips randomly chosen bits (0 -> 1, 1 -> 0) based on probability.
class BitFlipMutation(MutationOperator):
    """Binary Bit-Flip Mutation."""

    def __init__(self, probability: float = 0.01) -> None:
        if not (0.0 <= probability <= 1.0):
            raise ValueError(f"probability must be in [0, 1], got {probability}.")
        super().__init__((BinaryChromosome,))
        self.probability = float(probability)

    def mutate(self, chromosome: BinaryChromosome, rng: np.random.Generator) -> BinaryChromosome:
        self.check_compatibility(chromosome)
        new_genes = chromosome.genes.copy()
        mask = rng.random(new_genes.shape) < self.probability
        new_genes[mask] = 1 - new_genes[mask]
        return BinaryChromosome(new_genes)


# This type of mutation is for RealChromosome (decimals)
# and adds a small random bell-curve nudge (size controlled by sigma) to every gene, clipped to bounds.
class GaussianMutation(MutationOperator):
    """Real Gaussian Mutation."""

    def __init__(self, sigma: float = 0.1) -> None:
        if sigma < 0:
            raise ValueError(f"sigma must be non-negative, got {sigma}.")
        super().__init__((RealChromosome,))
        self.sigma = float(sigma)

    def mutate(self, chromosome: RealChromosome, rng: np.random.Generator) -> RealChromosome:
        self.check_compatibility(chromosome)
        new_genes = chromosome.genes.astype(float, copy=True)
        new_genes += rng.normal(0.0, self.sigma, new_genes.shape)
        lower = np.broadcast_to(
            np.asarray(chromosome.lower_bounds, dtype=float), new_genes.shape
        )
        upper = np.broadcast_to(
            np.asarray(chromosome.upper_bounds, dtype=float), new_genes.shape
        )
        new_genes = np.clip(new_genes, lower, upper)
        return RealChromosome(new_genes, chromosome.lower_bounds, chromosome.upper_bounds)


# This type of mutation is for RealChromosome (decimals)
# and replaces randomly chosen genes with a brand-new random decimal inside their bounds.
class UniformRealMutation(MutationOperator):
    """Real Uniform Mutation."""

    def __init__(self, probability: float = 0.1) -> None:
        if not (0.0 <= probability <= 1.0):
            raise ValueError(f"probability must be in [0, 1], got {probability}.")
        super().__init__((RealChromosome,))
        self.probability = float(probability)

    def mutate(self, chromosome: RealChromosome, rng: np.random.Generator) -> RealChromosome:
        self.check_compatibility(chromosome)
        new_genes = chromosome.genes.astype(float, copy=True)
        lower = np.broadcast_to(
            np.asarray(chromosome.lower_bounds, dtype=float), new_genes.shape
        )
        upper = np.broadcast_to(
            np.asarray(chromosome.upper_bounds, dtype=float), new_genes.shape
        )
        mask = rng.random(new_genes.shape) < self.probability
        new_genes[mask] = rng.uniform(lower[mask], upper[mask])
        return RealChromosome(new_genes, chromosome.lower_bounds, chromosome.upper_bounds)


# This type of mutation is for RealChromosome (decimals)
# and nudges randomly chosen genes using a bounded polynomial distribution (controlled by eta) so values stay inside bounds.
class PolynomialMutation(MutationOperator):
    """Real Polynomial Mutation (bounded NSGA-II formulation)."""

    def __init__(self, eta: float = 20.0, probability: float = 0.1) -> None:
        if eta < 0:
            raise ValueError(f"eta must be non-negative, got {eta}.")
        if not (0.0 <= probability <= 1.0):
            raise ValueError(f"probability must be in [0, 1], got {probability}.")
        super().__init__((RealChromosome,))
        self.eta = float(eta)
        self.probability = float(probability)

    def mutate(self, chromosome: RealChromosome, rng: np.random.Generator) -> RealChromosome:
        self.check_compatibility(chromosome)
        new_genes = chromosome.genes.astype(float, copy=True)
        lower = np.broadcast_to(
            np.asarray(chromosome.lower_bounds, dtype=float), new_genes.shape
        )
        upper = np.broadcast_to(
            np.asarray(chromosome.upper_bounds, dtype=float), new_genes.shape
        )

        mask = rng.random(new_genes.shape) < self.probability
        mut_pow = 1.0 / (self.eta + 1.0)

        for idx in np.argwhere(mask):
            i = tuple(idx)
            low = lower[i]
            high = upper[i]
            span = high - low

            if span <= 0.0:
                continue

            x = new_genes[i]
            u = rng.random()

            if u < 0.5:
                delta_1 = np.clip((x - low) / span, 0.0, 1.0)
                xy = 1.0 - delta_1
                val = 2.0 * u + (1.0 - 2.0 * u) * (xy ** (self.eta + 1.0))
                delta_q = (val ** mut_pow) - 1.0
            else:
                delta_2 = np.clip((high - x) / span, 0.0, 1.0)
                xy = 1.0 - delta_2
                val = 2.0 * (1.0 - u) + 2.0 * (u - 0.5) * (xy ** (self.eta + 1.0))
                delta_q = 1.0 - (val ** mut_pow)

            new_genes[i] = np.clip(x + delta_q * span, low, high)

        return RealChromosome(new_genes, chromosome.lower_bounds, chromosome.upper_bounds)


# This type of mutation is for IntegerChromosome (whole numbers)
# and replaces randomly chosen genes with a brand-new random whole number inside their bounds.
class RandomResettingMutation(MutationOperator):
    """Integer Random Resetting Mutation."""

    def __init__(self, probability: float = 0.1) -> None:
        if not (0.0 <= probability <= 1.0):
            raise ValueError(f"probability must be in [0, 1], got {probability}.")
        super().__init__((IntegerChromosome,))
        self.probability = float(probability)

    def mutate(self, chromosome: IntegerChromosome, rng: np.random.Generator) -> IntegerChromosome:
        self.check_compatibility(chromosome)
        new_genes = chromosome.genes.copy()
        lower = np.broadcast_to(
            np.asarray(chromosome.lower_bounds, dtype=int), new_genes.shape
        )
        upper = np.broadcast_to(
            np.asarray(chromosome.upper_bounds, dtype=int), new_genes.shape
        )
        mask = rng.random(new_genes.shape) < self.probability

        for idx in np.argwhere(mask):
            i = tuple(idx)
            new_genes[i] = rng.integers(lower[i], upper[i] + 1)

        return IntegerChromosome(new_genes, chromosome.lower_bounds, chromosome.upper_bounds)


# This type of mutation is for PermutationChromosome (ordered lists with no duplicates)
# and picks two different positions at random and swaps their values.
class SwapMutation(MutationOperator):
    """Permutation Swap Mutation."""

    def __init__(self) -> None:
        super().__init__((PermutationChromosome,))

    def mutate(self, chromosome: PermutationChromosome, rng: np.random.Generator) -> PermutationChromosome:
        self.check_compatibility(chromosome)
        new_genes = chromosome.genes.copy()
        if len(new_genes) < 2:
            return PermutationChromosome(new_genes)
        idx1, idx2 = rng.choice(len(new_genes), size=2, replace=False)
        new_genes[idx1], new_genes[idx2] = new_genes[idx2], new_genes[idx1]
        return PermutationChromosome(new_genes)


# This type of mutation is for PermutationChromosome (ordered lists with no duplicates)
# and takes an item from one random position and inserts it into another random position.
class InsertionMutation(MutationOperator):
    """Permutation Insertion Mutation."""

    def __init__(self) -> None:
        super().__init__((PermutationChromosome,))

    def mutate(self, chromosome: PermutationChromosome, rng: np.random.Generator) -> PermutationChromosome:
        self.check_compatibility(chromosome)
        new_genes = chromosome.genes.tolist()
        if len(new_genes) < 2:
            return PermutationChromosome(np.array(new_genes))
        idx1, idx2 = rng.choice(len(new_genes), size=2, replace=False)
        val = new_genes.pop(idx1)
        new_genes.insert(idx2, val)
        return PermutationChromosome(np.array(new_genes))