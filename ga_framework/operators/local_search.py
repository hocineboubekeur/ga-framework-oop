"""Local search: improve a few solutions between two generations.

This strategy is what turns the standard GA into the HYBRID / MEMETIC GA (variant 5).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Callable

import numpy as np

from ga_framework.chromosomes import Chromosome, PermutationChromosome, RealChromosome
from ga_framework.core.individual import Individual
from ga_framework.core.population import Population
from ga_framework.operators.compatibility import ChromosomeOperator
from ga_framework.utils.randomness import RandomComponent


class LocalSearch(RandomComponent, ChromosomeOperator, ABC):
    """Hill climbing on the best offspring of each generation.

    1. take the ``individuals`` best children;
    2. for each one, try ``trials`` random neighbours;
    3. each time a neighbour is better, it replaces the solution.

    The improved genes AND fitness are written back in the population (Lamarckian
    update). Subclasses only define what a "neighbour" is.
    """

    def __init__(self, individuals: int = 1, trials: int = 30):
        super().__init__()
        self.individuals = individuals
        self.trials = trials

    def refine(self, population: Population, evaluate: Callable[[Chromosome], float]) -> None:
        """``evaluate`` is given by the engine, which counts the evaluations."""
        for individual in population.sorted_best_first()[: self.individuals]:
            self._climb(individual, evaluate, population.minimize)

    def _climb(self, individual: Individual, evaluate, minimize: bool) -> None:
        for _ in range(self.trials):
            candidate = Individual(self.neighbour(individual.chromosome))
            candidate.fitness = evaluate(candidate.chromosome)
            if candidate.is_better_than(individual, minimize):
                individual.chromosome = candidate.chromosome

    @abstractmethod
    def neighbour(self, chromosome: Chromosome) -> Chromosome:
        """Return a NEW chromosome, slightly different."""


class GaussianHillClimbing(LocalSearch):
    """Continuous problems: small Gaussian step on all the genes.

    The size of the step is drawn between 10^-5 and 10^-1 of the box, so the search
    can make big moves far from the optimum and tiny ones close to it.
    """

    compatible_with = (RealChromosome,)

    def neighbour(self, chromosome):
        step = 10.0 ** self.rng.uniform(-5, -1)
        noise = self.rng.normal(0.0, step, size=len(chromosome))
        return chromosome.with_genes(
            chromosome.genes + noise * (chromosome.upper - chromosome.lower)
        )


class TwoOptSearch(LocalSearch):
    """TSP: a 2-opt move reverses a segment of the tour, which removes crossings."""

    compatible_with = (PermutationChromosome,)

    def neighbour(self, chromosome):
        start, end = np.sort(self.rng.choice(len(chromosome) + 1, size=2, replace=False))
        genes = chromosome.genes.copy()
        genes[start:end] = genes[start:end][::-1]
        return chromosome.with_genes(genes)


class SwapHillClimbing(LocalSearch):
    """Permutations where the POSITION matters (cipher keys): swap two values."""

    compatible_with = (PermutationChromosome,)

    def neighbour(self, chromosome):
        i, j = self.rng.choice(len(chromosome), size=2, replace=False)
        genes = chromosome.genes.copy()
        genes[i], genes[j] = genes[j], genes[i]
        return chromosome.with_genes(genes)
