"""Selection: choose the parents. Good individuals must be chosen more often."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from ga_framework.core.individual import Individual
from ga_framework.core.population import Population
from ga_framework.utils.randomness import RandomComponent


class SelectionOperator(RandomComponent, ABC):
    """Contract: return ``count`` parents (the same individual can appear many times).

    The parents are returned by reference, not copied. The engine clones them
    before any modification.
    """

    @abstractmethod
    def select(self, population: Population, count: int) -> list[Individual]:
        """Choose ``count`` parents in ``population``."""


def fitness_proportions(population: Population) -> np.ndarray:
    """Size of each slice of the roulette wheel (the sum is 1).

    * Maximization with positive fitness: the slice is f_i / sum(f_j).
    * Otherwise (minimization or negative values) f_i cannot be a slice size, so we
      first shift the scores: weight_i = score_i - worst_score. The worst individual
      gets an empty slice.
    * Infinite values (impossible solutions) count as the worst finite value.
    """
    scores = population.scores()
    finite = scores[np.isfinite(scores)]
    if len(finite) == 0:
        return np.full(len(scores), 1.0 / len(scores))
    scores = np.clip(scores, finite.min(), finite.max())
    if population.minimize or scores.min() < 0:
        weights = scores - scores.min()
    else:
        weights = scores
    total = weights.sum()
    if total == 0:  # all individuals are equal: same chance for everybody
        return np.full(len(scores), 1.0 / len(scores))
    return weights / total


class RouletteWheelSelection(SelectionOperator):
    """Spin the wheel ``count`` times. P(i) = f_i / sum(f_j)."""

    def select(self, population: Population, count: int) -> list[Individual]:
        wheel = np.cumsum(fitness_proportions(population))
        spins = self.rng.random(count) * wheel[-1]
        winners = np.searchsorted(wheel, spins, side="right")
        return [population[i] for i in winners]


class StochasticUniversalSampling(SelectionOperator):
    """Spin the wheel ONCE, with ``count`` equally spaced pointers.

    An individual with an expected number of copies e_i receives either floor(e_i)
    or ceil(e_i) copies: the luck of the roulette disappears.
    """

    def select(self, population: Population, count: int) -> list[Individual]:
        wheel = np.cumsum(fitness_proportions(population))
        step = wheel[-1] / count
        pointers = self.rng.uniform(0, step) + step * np.arange(count)
        winners = np.searchsorted(wheel, pointers, side="right")
        winners = np.minimum(winners, len(population) - 1)  # floating point safety
        # Copies of the same individual are neighbours. Without a shuffle, an
        # individual would mate with itself.
        self.rng.shuffle(winners)
        return [population[i] for i in winners]


class RankSelection(SelectionOperator):
    """P(i) = rank_i / sum(ranks), with rank 1 = worst and rank N = best.

    Only the ORDER matters, so a super-individual cannot take over the wheel.
    """

    def select(self, population: Population, count: int) -> list[Individual]:
        n = len(population)
        ranks = np.empty(n)
        ranks[np.argsort(population.scores(), kind="stable")] = np.arange(1, n + 1)
        winners = self.rng.choice(n, size=count, p=ranks / ranks.sum())
        return [population[i] for i in winners]


class TournamentSelection(SelectionOperator):
    """Draw ``tournament_size`` individuals at random and keep the best one.

    A bigger tournament means a higher selection pressure.
    """

    def __init__(self, tournament_size: int = 3):
        super().__init__()
        if tournament_size < 1:
            raise ValueError("tournament_size must be at least 1.")
        self.tournament_size = tournament_size

    def select(self, population: Population, count: int) -> list[Individual]:
        scores = population.scores()
        # One line = one tournament, one column = one candidate.
        candidates = self.rng.integers(len(population), size=(count, self.tournament_size))
        best_column = np.argmax(scores[candidates], axis=1)
        winners = candidates[np.arange(count), best_column]
        return [population[i] for i in winners]
