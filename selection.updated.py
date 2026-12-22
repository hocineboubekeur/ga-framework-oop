"""Selection operator contracts and concrete strategies.

============================================================================
REFERENCE STUDY HEADER
----------------------------------------------------------------------------
OWNER               : Bachouche Rymene (Selection, Replacement & Benchmarks)
ROLE IN FRAMEWORK   : Chooses parent copies from a `Population` while
                      controlling selection pressure across BOTH
                      minimization (`minimize=True`) and maximization
                      (`minimize=False`, including negative cipher scores!).
PREREQUISITES       :
  - Probability normalization & weighted sampling (`rng.choice(..., p=w)`)
  - Cumulative distribution function (`np.cumsum`) & binary search (`np.searchsorted`)
  - Baker's linear rank probability formula (`s in [1.0, 2.0]`)
  - Copy isolation (always return `.copy()` so children never alias parents)
REBUILD TIPS        : Test negative fitness (`[-50, -10, -1]`) AND uniform
                      fitness (`[5, 5, 5]`) right away — those are the two
                      edge cases that break naive Roulette Wheel code!
============================================================================
"""

from __future__ import annotations

from abc import ABC, abstractmethod
import numpy as np

from ga_framework.core.individual import Individual
from ga_framework.core.population import Population


def _compute_selection_weights(fitnesses: np.ndarray, minimize: bool) -> np.ndarray:
    """Convert raw objective fitness values into normalized selection probabilities."""
    n = fitnesses.size
    if not np.all(np.isfinite(fitnesses)):
        raise ValueError("Fitness values must all be finite.")

    if n == 0:
        raise ValueError("Cannot compute selection weights for an empty population.")

    min_f = float(np.min(fitnesses))
    max_f = float(np.max(fitnesses))
    span = max_f - min_f

    # Edge case: everyone has identical fitness -> give uniform odds (avoid / 0).
    if span <= 1e-12:
        return np.full(n, 1.0 / n, dtype=np.float64)

    # Classic textbook Roulette for non-negative maximization: p_i = f_i / sum(f).
    if not minimize and min_f >= 0.0:
        total = float(np.sum(fitnesses))
        if total > 0.0:
            return fitnesses / total

    # Invert for minimization or shift negative maximization values into positive weights
    # Adding `0.05 * span` ensures even the worst individual keeps a tiny
    # positive probability instead of literally 0.0 (helps diversity).
    scores = (max_f - fitnesses) if minimize else (fitnesses - min_f)
    shifted = scores + 0.05 * span
    return shifted / float(np.sum(shifted))


class SelectionOperator(ABC):
    """Abstract base class for parent selection mechanisms."""

    @abstractmethod
    def select(
        self,
        population: Population,
        num_parents: int,
        rng: np.random.Generator,
        minimize: bool = True,
    ) -> list[Individual]:
        """Select ``num_parents`` independent copies from ``population``."""


class RouletteWheelSelection(SelectionOperator):
    """Fitness-proportionate Roulette Wheel selection."""

    def select(
        self,
        population: Population,
        num_parents: int,
        rng: np.random.Generator,
        minimize: bool = True,
    ) -> list[Individual]:
        if num_parents < 0:
            raise ValueError("num_parents must be non-negative.")
        if num_parents == 0:
            return []
        weights = _compute_selection_weights(population.fitness_array(), minimize=minimize)
        indices = rng.choice(len(population), size=num_parents, replace=True, p=weights)
        return [population[int(idx)].copy() for idx in indices]


class StochasticUniversalSampling(SelectionOperator):
    """Stochastic Universal Sampling (SUS) using N equally spaced pointers."""

    def select(
        self,
        population: Population,
        num_parents: int,
        rng: np.random.Generator,
        minimize: bool = True,
    ) -> list[Individual]:
        if num_parents < 0:
            raise ValueError("num_parents must be non-negative.")
        if num_parents == 0:
            return []

        weights = _compute_selection_weights(population.fitness_array(), minimize=minimize)
        # MATH: Build cumulative slices `[0, w0, w0+w1, ..., 1.0]` like a
        # pie chart, then spin ONCE with `num_parents` equally spaced pointers.
        cdf = np.cumsum(weights)
        cdf[-1] = 1.0  # guard floating-point rounding

        step = 1.0 / num_parents
        start = float(rng.uniform(0.0, step))
        pointers = start + step * np.arange(num_parents, dtype=np.float64)

        # `searchsorted` finds which pie slice each pointer landed in (O(N log N)).
        selected_indices = np.searchsorted(cdf, pointers, side="right")
        selected_indices = np.clip(selected_indices, 0, len(population) - 1)
        # Shuffle so sequential pairing avoids positional clustering
        rng.shuffle(selected_indices)
        return [population[int(idx)].copy() for idx in selected_indices]


class RankSelection(SelectionOperator):
    """Linear rank-based selection mitigating super-individual premature convergence."""

    def __init__(self, selection_pressure: float = 1.5) -> None:
        if not 1.0 <= selection_pressure <= 2.0:
            raise ValueError("selection_pressure for linear ranking must lie in [1.0, 2.0].")
        self.selection_pressure = float(selection_pressure)

    def select(
        self,
        population: Population,
        num_parents: int,
        rng: np.random.Generator,
        minimize: bool = True,
    ) -> list[Individual]:
        if num_parents < 0:
            raise ValueError("num_parents must be non-negative.")
        if num_parents == 0:
            return []

        n = len(population)
        if n == 0:
            raise ValueError("Cannot select from an empty population.")
        if any(ind.fitness is None for ind in population):
            raise ValueError("Cannot select from a population containing unevaluated individuals.")

        if n == 1:
            return [population[0].copy() for _ in range(num_parents)]

        # Sort worst-to-best so rank 0 is worst and rank n-1 is best
        worst_to_best = list(reversed(population.sorted(minimize=minimize)))
        ranks = np.arange(n, dtype=np.float64)
        s = self.selection_pressure
        # MATH: Baker's linear ranking formula. Notice the probabilities ALWAYS
        # sum to 1 for any `s in [1.0, 2.0]`; `s = 1.0` is uniform random, and
        # `s = 2.0` gives the best individual twice the average odds.
        probs = ((2.0 - s) + 2.0 * (s - 1.0) * (ranks / (n - 1))) / n
        probs /= float(np.sum(probs))

        indices = rng.choice(n, size=num_parents, replace=True, p=probs)
        return [worst_to_best[int(idx)].copy() for idx in indices]


class TournamentSelection(SelectionOperator):
    """k-way Tournament Selection returning copies of tournament winners."""

    def __init__(self, tournament_size: int = 3) -> None:
        if tournament_size < 1:
            raise ValueError("tournament_size must be at least 1.")
        self.tournament_size = int(tournament_size)

    def select(
        self,
        population: Population,
        num_parents: int,
        rng: np.random.Generator,
        minimize: bool = True,
    ) -> list[Individual]:
        if num_parents < 0:
            raise ValueError("num_parents must be non-negative.")
        if num_parents == 0:
            return []

        pop_len = len(population)
        if pop_len == 0:
            raise ValueError("Cannot select from an empty population.")
        if any(ind.fitness is None for ind in population):
            raise ValueError("Cannot select from a population containing unevaluated individuals.")

        k = min(self.tournament_size, pop_len)
        selected: list[Individual] = []
        for _ in range(num_parents):
            # Sample k DISTINCT contenders (`replace=False`) and pick the winner.
            # Larger k = stronger selection pressure = faster but riskier convergence.
            contender_idx = rng.choice(pop_len, size=k, replace=False)
            best_ind = population[int(contender_idx[0])]
            for idx in contender_idx[1:]:
                candidate = population[int(idx)]
                if candidate.is_better_than(best_ind, minimize=minimize):
                    best_ind = candidate
            selected.append(best_ind.copy())
        return selected
