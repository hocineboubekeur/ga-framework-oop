from abc import ABC, abstractmethod
from typing import Tuple
import numpy as np

from ..chromosomes.base import Chromosome
from ..chromosomes.binary import BinaryChromosome
from ..chromosomes.real import RealChromosome
from ..chromosomes.integer import IntegerChromosome
from ..chromosomes.permutation import PermutationChromosome


class CrossoverOperator(ABC):
    """Abstract base class for crossover operators."""

    def __init__(self, compatible_chromosomes: Tuple[type[Chromosome], ...] = ()) -> None:
        self.compatible_chromosomes = compatible_chromosomes

    def check_compatibility(self, parent1: Chromosome, parent2: Chromosome) -> None:
        """Check if both parents are compatible, of the same type, and have the same shape."""
        if not isinstance(parent1, self.compatible_chromosomes):
            raise TypeError(
                f"Crossover operator {type(self).__name__} is not compatible with {type(parent1).__name__}."
            )
        if not isinstance(parent2, self.compatible_chromosomes):
            raise TypeError(
                f"Crossover operator {type(self).__name__} is not compatible with {type(parent2).__name__}."
            )
        if type(parent1) is not type(parent2):
            raise TypeError(
                f"Parents must have the same chromosome type, got {type(parent1).__name__} and {type(parent2).__name__}."
            )
        if parent1.genes.shape != parent2.genes.shape:
            raise ValueError(
                f"Parents must have the same shape, got {parent1.genes.shape} and {parent2.genes.shape}."
            )

    @abstractmethod
    def crossover(
        self, parent1: Chromosome, parent2: Chromosome, rng: np.random.Generator
    ) -> Tuple[Chromosome, Chromosome]:
        """Apply crossover to two parents. Must return two new chromosome objects."""


def _make_child(chrom: Chromosome, genes: np.ndarray) -> Chromosome:
    """Build a new chromosome of the same type as ``chrom``.

    For RealChromosome and IntegerChromosome, passes along the bounds
    so the child remains valid.
    """
    kwargs = {"genes": genes.copy()}
    if isinstance(chrom, (RealChromosome, IntegerChromosome)):
        kwargs["lower_bounds"] = chrom.lower_bounds
        kwargs["upper_bounds"] = chrom.upper_bounds
    return type(chrom)(**kwargs)


# This type of crossover is for BinaryChromosome and IntegerChromosome
# and picks one random cut point, then swaps the tails of the two parents.
class OnePointCrossover(CrossoverOperator):
    """Binary & Integer One-Point Crossover."""

    def __init__(self) -> None:
        super().__init__((BinaryChromosome, IntegerChromosome))

    def crossover(
        self, parent1: Chromosome, parent2: Chromosome, rng: np.random.Generator
    ) -> Tuple[Chromosome, Chromosome]:
        self.check_compatibility(parent1, parent2)
        n = len(parent1.genes)
        if n < 2:
            return _make_child(parent1, parent1.genes), _make_child(parent2, parent2.genes)

        point = rng.integers(1, n)
        child1_genes = np.concatenate([parent1.genes[:point], parent2.genes[point:]])
        child2_genes = np.concatenate([parent2.genes[:point], parent1.genes[point:]])
        return _make_child(parent1, child1_genes), _make_child(parent2, child2_genes)


# This type of crossover is for BinaryChromosome and IntegerChromosome
# and picks two random cut points, then swaps the middle segment between the two parents.
class TwoPointCrossover(CrossoverOperator):
    """Binary & Integer Two-Point Crossover."""

    def __init__(self) -> None:
        super().__init__((BinaryChromosome, IntegerChromosome))

    def crossover(
        self, parent1: Chromosome, parent2: Chromosome, rng: np.random.Generator
    ) -> Tuple[Chromosome, Chromosome]:
        self.check_compatibility(parent1, parent2)
        n = len(parent1.genes)
        if n < 2:
            return _make_child(parent1, parent1.genes), _make_child(parent2, parent2.genes)

        if n == 2:
            point1, point2 = 1, 2
        else:
            point1, point2 = sorted(rng.choice(np.arange(1, n), size=2, replace=False))

        child1_genes = np.concatenate(
            [parent1.genes[:point1], parent2.genes[point1:point2], parent1.genes[point2:]]
        )
        child2_genes = np.concatenate(
            [parent2.genes[:point1], parent1.genes[point1:point2], parent2.genes[point2:]]
        )
        return _make_child(parent1, child1_genes), _make_child(parent2, child2_genes)


# This type of crossover is for BinaryChromosome and IntegerChromosome
# and flips a weighted coin at each gene position to decide whether to swap values between parents.
class UniformCrossover(CrossoverOperator):
    """Binary & Integer Uniform Crossover."""

    def __init__(self, probability: float = 0.5) -> None:
        if not (0.0 <= probability <= 1.0):
            raise ValueError(f"probability must be in [0, 1], got {probability}.")
        super().__init__((BinaryChromosome, IntegerChromosome))
        self.probability = float(probability)

    def crossover(
        self, parent1: Chromosome, parent2: Chromosome, rng: np.random.Generator
    ) -> Tuple[Chromosome, Chromosome]:
        self.check_compatibility(parent1, parent2)
        mask = rng.random(parent1.genes.shape) < self.probability

        child1_genes = np.where(mask, parent2.genes, parent1.genes)
        child2_genes = np.where(mask, parent1.genes, parent2.genes)
        return _make_child(parent1, child1_genes), _make_child(parent2, child2_genes)


# This type of crossover is for RealChromosome (decimals)
# and blends the two parents using a fixed weighted average (controlled by alpha).
class ArithmeticCrossover(CrossoverOperator):
    """Real Arithmetic Crossover."""

    def __init__(self, alpha: float = 0.5) -> None:
        if not (0.0 <= alpha <= 1.0):
            raise ValueError(f"alpha must be in [0, 1], got {alpha}.")
        super().__init__((RealChromosome,))
        self.alpha = float(alpha)

    def crossover(
        self, parent1: RealChromosome, parent2: RealChromosome, rng: np.random.Generator
    ) -> Tuple[RealChromosome, RealChromosome]:
        self.check_compatibility(parent1, parent2)
        p1 = parent1.genes.astype(float)
        p2 = parent2.genes.astype(float)

        lower = np.broadcast_to(np.asarray(parent1.lower_bounds, dtype=float), p1.shape)
        upper = np.broadcast_to(np.asarray(parent1.upper_bounds, dtype=float), p1.shape)

        child1_genes = np.clip(self.alpha * p1 + (1.0 - self.alpha) * p2, lower, upper)
        child2_genes = np.clip(self.alpha * p2 + (1.0 - self.alpha) * p1, lower, upper)

        return (
            RealChromosome(child1_genes, parent1.lower_bounds, parent1.upper_bounds),
            RealChromosome(child2_genes, parent1.lower_bounds, parent1.upper_bounds),
        )


# This type of crossover is for RealChromosome (decimals)
# and stretches the range between the two parents by alpha, then picks random values inside that range (clipped to bounds).
class BLXAlphaCrossover(CrossoverOperator):
    """Real BLX-alpha Crossover."""

    def __init__(self, alpha: float = 0.5) -> None:
        if alpha < 0:
            raise ValueError(f"alpha must be non-negative, got {alpha}.")
        super().__init__((RealChromosome,))
        self.alpha = float(alpha)

    def crossover(
        self, parent1: RealChromosome, parent2: RealChromosome, rng: np.random.Generator
    ) -> Tuple[RealChromosome, RealChromosome]:
        self.check_compatibility(parent1, parent2)
        p1 = parent1.genes.astype(float)
        p2 = parent2.genes.astype(float)

        lower = np.broadcast_to(np.asarray(parent1.lower_bounds, dtype=float), p1.shape)
        upper = np.broadcast_to(np.asarray(parent1.upper_bounds, dtype=float), p1.shape)

        c_min = np.minimum(p1, p2)
        c_max = np.maximum(p1, p2)
        interval = c_max - c_min

        # Extend the range by alpha and keep it inside chromosome bounds
        low = np.clip(c_min - self.alpha * interval, lower, upper)
        high = np.clip(c_max + self.alpha * interval, lower, upper)

        child1_genes = np.clip(rng.uniform(low, high), lower, upper)
        child2_genes = np.clip(rng.uniform(low, high), lower, upper)

        return (
            RealChromosome(child1_genes, parent1.lower_bounds, parent1.upper_bounds),
            RealChromosome(child2_genes, parent1.lower_bounds, parent1.upper_bounds),
        )


# This type of crossover is for RealChromosome (decimals)
# and spreads children symmetrically around the parents using a spread factor controlled by eta (clipped to bounds).
class SBXCrossover(CrossoverOperator):
    """Real Simulated Binary Crossover (SBX)."""

    def __init__(self, eta: float = 20.0) -> None:
        if eta < 0:
            raise ValueError(f"eta must be non-negative, got {eta}.")
        super().__init__((RealChromosome,))
        self.eta = float(eta)

    def crossover(
        self, parent1: RealChromosome, parent2: RealChromosome, rng: np.random.Generator
    ) -> Tuple[RealChromosome, RealChromosome]:
        self.check_compatibility(parent1, parent2)
        p1 = parent1.genes.astype(float)
        p2 = parent2.genes.astype(float)

        lower = np.broadcast_to(np.asarray(parent1.lower_bounds, dtype=float), p1.shape)
        upper = np.broadcast_to(np.asarray(parent1.upper_bounds, dtype=float), p1.shape)

        u = rng.random(p1.shape)
        exp = 1.0 / (self.eta + 1.0)
        beta = np.where(u <= 0.5, (2.0 * u) ** exp, (1.0 / (2.0 * (1.0 - u))) ** exp)

        child1_genes = np.clip(0.5 * ((1.0 + beta) * p1 + (1.0 - beta) * p2), lower, upper)
        child2_genes = np.clip(0.5 * ((1.0 - beta) * p1 + (1.0 + beta) * p2), lower, upper)

        return (
            RealChromosome(child1_genes, parent1.lower_bounds, parent1.upper_bounds),
            RealChromosome(child2_genes, parent1.lower_bounds, parent1.upper_bounds),
        )


# This type of crossover is for PermutationChromosome (ordered lists with no duplicates)
# and copies a middle segment from one parent, then fills the remaining slots in the other parent's relative order.
class OrderCrossover(CrossoverOperator):
    """Permutation Order Crossover (OX)."""

    def __init__(self) -> None:
        super().__init__((PermutationChromosome,))

    def crossover(
        self, parent1: PermutationChromosome, parent2: PermutationChromosome, rng: np.random.Generator
    ) -> Tuple[PermutationChromosome, PermutationChromosome]:
        self.check_compatibility(parent1, parent2)
        n = len(parent1.genes)
        p1 = parent1.genes.copy()
        p2 = parent2.genes.copy()

        if n < 2:
            return PermutationChromosome(p1), PermutationChromosome(p2)

        point1 = rng.integers(0, n - 1)
        point2 = rng.integers(point1 + 1, n + 1)

        def _build_child(seg_parent: np.ndarray, order_parent: np.ndarray) -> np.ndarray:
            child = np.full(n, -1, dtype=seg_parent.dtype)
            child[point1:point2] = seg_parent[point1:point2]
            in_segment = set(child[point1:point2].tolist())

            # Walk order_parent starting after point2 and wrap around
            order_seq = np.concatenate([order_parent[point2:], order_parent[:point2]])
            remaining = [gene for gene in order_seq if gene not in in_segment]

            fill_positions = list(range(point2, n)) + list(range(0, point1))
            for pos, gene in zip(fill_positions, remaining):
                child[pos] = gene
            return child

        child1 = _build_child(p1, p2)
        child2 = _build_child(p2, p1)
        return PermutationChromosome(child1), PermutationChromosome(child2)


# This type of crossover is for PermutationChromosome (ordered lists with no duplicates)
# and copies a middle segment from one parent, then fills outer slots from the other parent using a mapping table to avoid duplicates.
class PartiallyMappedCrossover(CrossoverOperator):
    """Permutation Partially Mapped Crossover (PMX)."""

    def __init__(self) -> None:
        super().__init__((PermutationChromosome,))

    def crossover(
        self, parent1: PermutationChromosome, parent2: PermutationChromosome, rng: np.random.Generator
    ) -> Tuple[PermutationChromosome, PermutationChromosome]:
        self.check_compatibility(parent1, parent2)
        n = len(parent1.genes)
        p1 = parent1.genes.copy()
        p2 = parent2.genes.copy()

        if n < 2:
            return PermutationChromosome(p1), PermutationChromosome(p2)

        point1 = rng.integers(0, n - 1)
        point2 = rng.integers(point1 + 1, n + 1)

        child1 = p1.copy()
        child2 = p2.copy()

        # Build mapping tables for the segment
        map_1_to_2 = {}  # gene from parent2 segment -> gene from parent1 segment
        map_2_to_1 = {}  # gene from parent1 segment -> gene from parent2 segment

        for i in range(point1, point2):
            gene1 = p1[i]
            gene2 = p2[i]
            map_1_to_2[gene2] = gene1
            map_2_to_1[gene1] = gene2

        # Fill child1 outside segment using mapping from parent2
        for i in range(n):
            if i < point1 or i >= point2:
                gene = p2[i]
                while gene in map_2_to_1:
                    gene = map_2_to_1[gene]
                child1[i] = gene

        # Fill child2 outside segment using mapping from parent1
        for i in range(n):
            if i < point1 or i >= point2:
                gene = p1[i]
                while gene in map_1_to_2:
                    gene = map_1_to_2[gene]
                child2[i] = gene

        child1[point1:point2] = p1[point1:point2]
        child2[point1:point2] = p2[point1:point2]

        return PermutationChromosome(child1), PermutationChromosome(child2)