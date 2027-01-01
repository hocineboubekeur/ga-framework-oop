"""EXAMPLE 2 - constraints: knapsack with static and dynamic penalties (Q4.2, Q4.3).

Maximize the value of the objects in the bag, total weight <= capacity.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from ga_framework import GeneticAlgorithm
from ga_framework.chromosomes import BinaryChromosome
from ga_framework.operators import BitFlipMutation, TwoPointCrossover
from ga_framework.problems import DynamicPenalty, PenalizedProblem, Problem, StaticPenalty

data_rng = np.random.default_rng(0)
VALUES = data_rng.integers(10, 100, size=30)
WEIGHTS = data_rng.integers(5, 50, size=30)
CAPACITY = int(WEIGHTS.sum() * 0.4)


class Knapsack(Problem):
    """genes[i] = 1 if object i is in the bag. This class ignores the capacity."""

    def create_random_chromosome(self):
        return BinaryChromosome.random(len(VALUES), self.rng)

    def evaluate(self, chromosome):
        return float(chromosome.genes @ VALUES)


def overweight(chromosome) -> float:
    """The constraint: how many kilograms above the capacity?"""
    return float(chromosome.genes @ WEIGHTS - CAPACITY)


def exact_optimum() -> int:
    """Dynamic programming, to check the answer of the GA."""
    best = np.zeros(CAPACITY + 1, dtype=int)
    for value, weight in zip(VALUES, WEIGHTS):
        best[weight:] = np.maximum(best[weight:], best[:-weight] + value)
    return int(best[-1])


if __name__ == "__main__":
    print(f"capacity = {CAPACITY}, exact optimum = {exact_optimum()}")
    for penalty in (StaticPenalty(weight=20), DynamicPenalty(weight=2, growth=0.2)):
        problem = PenalizedProblem(Knapsack(), [overweight], penalty, minimize=False)
        ga = GeneticAlgorithm(
            problem,
            TwoPointCrossover(0.9),
            BitFlipMutation(1 / 30),
            population_size=100,
            max_generations=150,
            minimize=False,
            seed=0,
        )
        result = ga.run()
        best = result.best_individual.chromosome
        print(
            f"{type(penalty).__name__:<15} value = {best.genes @ VALUES}, "
            f"weight = {best.genes @ WEIGHTS}, feasible = {problem.is_feasible(best)}"
        )
