"""Replacement strategies controlling generational survival and elitism.

============================================================================
REFERENCE STUDY HEADER
----------------------------------------------------------------------------
OWNER               : Bachouche Rymene (Selection, Replacement & Benchmarks)
ROLE IN FRAMEWORK   : Decides which individuals survive into generation t+1:
                        - GenerationalReplacement (Simple GA / SGA)
                        - ElitistReplacement (top E% parents + best offspring)
                        - SteadyStateReplacement (replace k worst parents only)
PREREQUISITES       :
  - Elitism monotonicity: f_best(t+1) <= f_best(t) for minimization (Q3.6)
  - Trade-off between convergence speed and premature convergence at high E%
  - How `SteadyStateReplacement` triggers incremental offspring batches in
    `engine.py`
REBUILD TIPS        : Always copy survivors (`.copy()`) so no Individual
                      instance is shared across two Population objects.
============================================================================
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Sequence
import numpy as np

from ga_framework.core.individual import Individual
from ga_framework.core.population import Population


class ReplacementStrategy(ABC):
    """Abstract base class defining how the next generation population is formed."""

    @abstractmethod
    def replace(
        self,
        parents: Population,
        offspring: Sequence[Individual],
        minimize: bool = True,
        rng: np.random.Generator | None = None,
    ) -> Population:
        """Construct the next generation population from parents and offspring."""


class GenerationalReplacement(ReplacementStrategy):
    """Simple GA (SGA) strategy replacing the entire parent population with offspring."""

    def replace(
        self,
        parents: Population,
        offspring: Sequence[Individual],
        minimize: bool = True,
        rng: np.random.Generator | None = None,
    ) -> Population:
        target_size = len(parents)
        if len(offspring) < target_size:
            raise ValueError(
                f"GenerationalReplacement requires at least {target_size} offspring, "
                f"got {len(offspring)}."
            )
        return Population([ind.copy() for ind in offspring[:target_size]])


class ElitistReplacement(ReplacementStrategy):
    """Preserves the top E% best parents unchanged alongside the best offspring."""

    def __init__(
        self, elitism_rate: float = 0.05, elitism_count: int | None = None
    ) -> None:
        if not 0.0 <= elitism_rate <= 1.0:
            raise ValueError("elitism_rate must lie in [0.0, 1.0].")
        if elitism_count is not None and elitism_count < 0:
            raise ValueError("elitism_count must be non-negative.")
        self.elitism_rate = float(elitism_rate)
        self.elitism_count = elitism_count

    def resolve_elite_count(self, population_size: int) -> int:
        if self.elitism_count is not None:
            return min(self.elitism_count, population_size)
        if self.elitism_rate == 0.0:
            return 0
        return min(population_size, max(1, int(round(self.elitism_rate * population_size))))

    def replace(
        self,
        parents: Population,
        offspring: Sequence[Individual],
        minimize: bool = True,
        rng: np.random.Generator | None = None,
    ) -> Population:
        target_size = len(parents)
        n_elites = self.resolve_elite_count(target_size)
        n_offspring_needed = target_size - n_elites
        if len(offspring) < n_offspring_needed:
            raise ValueError(
                f"ElitistReplacement needs {n_offspring_needed} offspring, got {len(offspring)}."
            )

        # Sort best-to-worst -> `elites` keeps top k parents unchanged (with
        # cached fitness intact!), then fills remaining slots with best children.
        elites = parents.top_k(n_elites, minimize=minimize)
        sorted_offspring = sorted(
            offspring,
            key=lambda ind: float(ind.fitness),  # type: ignore[arg-type]
            reverse=not minimize,
        )
        survivors = [ind.copy() for ind in sorted_offspring[:n_offspring_needed]]
        return Population(elites + survivors)


class SteadyStateReplacement(ReplacementStrategy):
    """Incremental steady-state strategy replacing only the k worst individuals."""

    def __init__(self, num_replace: int = 2, only_if_better: bool = False) -> None:
        if num_replace < 1:
            raise ValueError("num_replace must be at least 1.")
        self.num_replace = int(num_replace)
        self.only_if_better = bool(only_if_better)

    def replace(
        self,
        parents: Population,
        offspring: Sequence[Individual],
        minimize: bool = True,
        rng: np.random.Generator | None = None,
    ) -> Population:
        if not offspring:
            return parents.copy()

        # Sort best-to-worst so worst individuals sit at the tail
        sorted_parents = [ind.copy() for ind in parents.sorted(minimize=minimize)]
        sorted_offspring = sorted(
            offspring,
            key=lambda ind: float(ind.fitness),  # type: ignore[arg-type]
            reverse=not minimize,
        )
        k = min(self.num_replace, len(sorted_parents), len(sorted_offspring))

        # Replace the worst k parents (tail indices len-1, len-2, ...) with the
        # best k offspring (head indices 0, 1, ...).
        for idx in range(k):
            parent_pos = len(sorted_parents) - 1 - idx
            candidate = sorted_offspring[idx]
            if not self.only_if_better or candidate.is_better_than(
                sorted_parents[parent_pos], minimize=minimize
            ):
                sorted_parents[parent_pos] = candidate.copy()

        return Population(sorted_parents)
