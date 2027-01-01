"""EXAMPLE 3 - a NEW representation with NEW operators (Q1.5, Q2.5, Open/Closed).

Problem: design the cheapest cylindrical can of at least 330 ml.
  genes = [radius (real), height (real), material (integer 0, 1 or 2)]

The representation mixes real and integer genes. Nothing is changed in ga_framework:
everything below lives in the user's own file.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from ga_framework import GeneticAlgorithm
from ga_framework.chromosomes import RealChromosome
from ga_framework.operators import GaussianMutation, SimulatedBinaryCrossover
from ga_framework.problems import PenalizedProblem, Problem, StaticPenalty

MATERIALS = ["steel", "aluminium", "glass"]
COST_PER_CM2 = np.array([0.05, 0.03, 0.08])


class MixedChromosome(RealChromosome):
    """Real genes, except those marked True in ``is_integer`` which are rounded."""

    is_integer = np.array([False, False, True])

    def copy(self):
        clone = MixedChromosome(self.genes, self.lower, self.upper, check=False)
        clone.fitness = self.fitness
        return clone

    def is_valid(self):
        integers = self.genes[self.is_integer]
        return super().is_valid() and bool(np.all(integers == np.round(integers)))

    def repair(self):
        super().repair()  # clip to the bounds
        self.genes = np.where(self.is_integer, np.round(self.genes), self.genes)


class MixedMutation(GaussianMutation):
    """Gaussian noise on the real genes, random reset on the integer genes."""

    compatible_with = (MixedChromosome,)

    def _mutated_genes(self, chromosome, pm):
        genes = super()._mutated_genes(chromosome, pm)
        reset = chromosome.is_integer & self._choose_genes(chromosome, pm)
        new_values = self.rng.uniform(chromosome.lower - 0.5, chromosome.upper + 0.5)
        return np.where(reset, new_values, genes)


class CanDesign(Problem):
    lower, upper = np.array([1.0, 1.0, 0.0]), np.array([10.0, 30.0, 2.0])

    def create_random_chromosome(self):
        genes = self.rng.uniform(self.lower, self.upper)
        genes[2] = round(genes[2])
        return MixedChromosome(genes, self.lower, self.upper)

    def evaluate(self, chromosome):
        radius, height, material = chromosome.genes
        surface = 2 * np.pi * radius**2 + 2 * np.pi * radius * height
        return float(surface * COST_PER_CM2[int(material)])


def missing_volume(chromosome) -> float:
    radius, height, _ = chromosome.genes
    return 330 - np.pi * radius**2 * height


if __name__ == "__main__":
    problem = PenalizedProblem(CanDesign(), [missing_volume], StaticPenalty(weight=1.0))
    ga = GeneticAlgorithm(
        problem,
        SimulatedBinaryCrossover(0.9, eta=5),  # works: MixedChromosome IS a RealChromosome
        MixedMutation(0.3, sigma=0.03),
        population_size=100,
        max_generations=300,
        seed=0,
    )
    result = ga.run()
    radius, height, material = result.best_genes
    exact_radius = (330 / (2 * np.pi)) ** (1 / 3)  # classical result: height = 2 * radius
    print(result)
    print(f"GA    : radius = {radius:.3f}, height = {height:.3f}, {MATERIALS[int(material)]}")
    print(f"Theory: radius = {exact_radius:.3f}, height = {2 * exact_radius:.3f}, aluminium")
