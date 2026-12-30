"""What a run returns: statistics of every generation + the final answer."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ga_framework.core.individual import Individual
from ga_framework.core.population import Population


@dataclass(frozen=True)
class GenerationStats:
    """Photo of the population at one generation."""

    generation: int
    evaluations: int  # total number of evaluations since the start
    best: float  # best fitness of THIS generation
    mean: float
    median: float
    std: float
    diversity: float
    best_so_far: float  # best fitness found since the start of the run
    crossover_prob: float  # values used now (they move in the Adaptive GA)
    mutation_prob: float

    @classmethod
    def from_population(
        cls,
        population: Population,
        generation: int,
        evaluations: int,
        best_so_far: float,
        crossover_prob: float,
        mutation_prob: float,
    ) -> "GenerationStats":
        best = float(population.get_best().fitness)
        values = population.finite_fitness_values()
        if len(values) == 0:  # nobody is feasible yet
            values = np.zeros(1)
            mean = median = best
        else:
            mean, median = float(values.mean()), float(np.median(values))
        return cls(
            generation=generation,
            evaluations=evaluations,
            best=best,
            mean=mean,
            median=median,
            std=float(values.std()),
            diversity=population.diversity(),
            best_so_far=float(best_so_far),
            crossover_prob=crossover_prob,
            mutation_prob=mutation_prob,
        )


@dataclass
class OptimizationResult:
    """Final report of ``GeneticAlgorithm.run()``."""

    best_individual: Individual
    history: list[GenerationStats]
    execution_time: float  # seconds
    stop_reason: str
    minimize: bool
    seed: int | None

    @property
    def best_fitness(self) -> float:
        return self.best_individual.fitness

    @property
    def best_genes(self) -> np.ndarray:
        return self.best_individual.chromosome.genes

    @property
    def generations(self) -> int:
        return self.history[-1].generation

    @property
    def evaluations(self) -> int:
        return self.history[-1].evaluations

    def curve(self, name: str) -> np.ndarray:
        """One column of the history, e.g. ``result.curve("mean")``."""
        return np.array([getattr(stats, name) for stats in self.history])

    def generations_to_convergence(self, fraction: float = 0.99) -> int:
        """First generation that reached ``fraction`` of the total improvement.

        Example: the best goes from 100 to 0. With fraction = 0.99, the answer is
        the first generation where the best is <= 1.
        """
        best = self.curve("best_so_far")
        total_improvement = abs(best[0] - best[-1])
        improvement = np.abs(best[0] - best)
        first_index = int(np.argmax(improvement >= fraction * total_improvement))
        return self.history[first_index].generation

    def __str__(self) -> str:
        return (
            f"best fitness = {self.best_fitness:.6g} | "
            f"{self.generations} generations | {self.evaluations} evaluations | "
            f"{self.execution_time:.2f} s | stopped by {self.stop_reason}"
        )
