"""Population: a CLASS that manages a group of individuals (not just a list)."""

from __future__ import annotations

from typing import Iterator

import numpy as np

from ga_framework.core.individual import Individual
from ga_framework.problems.base import Problem


class Population:
    """Group of individuals + the direction of the optimization.

    ``minimize`` is stored here so that "who is the best?" is answered in one
    single place. Selection and replacement only call ``scores()``,
    ``sorted_best_first()`` or ``get_best()``.
    """

    def __init__(self, individuals: list[Individual], minimize: bool = True):
        self.individuals = individuals
        self.minimize = minimize

    # ----- Creation and evaluation -----

    @classmethod
    def initialize(cls, problem: Problem, size: int, minimize: bool = True) -> "Population":
        """Create ``size`` random individuals with the factory method of the problem."""
        individuals = [Individual(problem.create_random_chromosome()) for _ in range(size)]
        return cls(individuals, minimize)

    def evaluate(self, problem: Problem) -> int:
        """Evaluate only the individuals whose fitness is unknown (dirty flag).

        Returns the number of evaluations really done.
        """
        evaluations = 0
        for individual in self.individuals:
            if not individual.is_evaluated:
                individual.fitness = problem.checked_evaluate(individual.chromosome)
                evaluations += 1
        return evaluations

    def forget_fitness(self) -> None:
        """Mark everybody as "to evaluate again" (the objective itself changed)."""
        for individual in self.individuals:
            individual.fitness = None

    # ----- Ranking -----

    def fitness_values(self) -> np.ndarray:
        """Raw objective values, in the order of the individuals."""
        return np.array([individual.fitness for individual in self.individuals])

    def finite_fitness_values(self) -> np.ndarray:
        """Same values without the infinite ones (impossible solutions).

        One single infinite value would make the mean and the std useless.
        """
        values = self.fitness_values()
        return values[np.isfinite(values)]

    def scores(self) -> np.ndarray:
        """Same information, but where HIGHER IS ALWAYS BETTER.

        This is the only trick needed to support both minimization and
        maximization: every operator maximizes the score.
        """
        values = self.fitness_values()
        return -values if self.minimize else values

    def sorted_best_first(self) -> list[Individual]:
        order = np.argsort(-self.scores(), kind="stable")
        return [self.individuals[i] for i in order]

    def get_best(self) -> Individual:
        return self.individuals[int(np.argmax(self.scores()))]

    # ----- Diversity -----

    def diversity(self) -> float:
        """Mean distance between the individuals and the best one (0 = all identical)."""
        best = self.get_best().chromosome
        return float(np.mean([ind.chromosome.distance_to(best) for ind in self.individuals]))

    # ----- Make the class usable like a Python sequence -----

    def __len__(self) -> int:
        return len(self.individuals)

    def __iter__(self) -> Iterator[Individual]:
        return iter(self.individuals)

    def __getitem__(self, index: int) -> Individual:
        return self.individuals[index]
