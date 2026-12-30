"""The generic engine. It contains ZERO problem-specific code.

Look at the imports: only abstract classes and default strategies. The engine never
asks which problem or which chromosome it is working on. To solve a new problem we
inject other objects and this file never changes (Open/Closed Principle).
"""

from __future__ import annotations

import copy
import time

import numpy as np

from ga_framework.chromosomes.base import Chromosome
from ga_framework.core.individual import Individual
from ga_framework.core.population import Population
from ga_framework.core.result import GenerationStats, OptimizationResult
from ga_framework.core.stopping import (
    AnyCriterion,
    MaxGenerationsCriterion,
    StoppingCriterion,
)
from ga_framework.operators.compatibility import check_probability
from ga_framework.operators.crossover import CrossoverOperator
from ga_framework.operators.local_search import LocalSearch
from ga_framework.operators.mutation import MutationOperator
from ga_framework.operators.parameter_control import ConstantParameters, ParameterControl
from ga_framework.operators.replacement import ElitistReplacement, ReplacementStrategy
from ga_framework.operators.selection import SelectionOperator, TournamentSelection
from ga_framework.problems.base import Problem

DEFAULT_MAX_GENERATIONS = 200


class GeneticAlgorithm:
    """Coordinates the evolution. Every decision is delegated to an injected object.

    Parameters
    ----------
    problem            what to optimize (creates and evaluates chromosomes)
    crossover          how two parents are combined
    mutation           how a child is modified
    population_size    number of individuals N
    max_generations    generation limit (200 if no limit and no criterion is given)
    selection          how parents are chosen (default: tournament of size 3)
    crossover_prob     Pc. If None, use the probability stored in ``crossover``
    mutation_prob      Pm. If None, use the probability stored in ``mutation``
    replacement        how the next generation is built (default: elitist, 5 %)
    elitism_rate       if given, sent to the replacement strategy
    stopping_criterion when to stop (combined with ``max_generations`` if both given)
    minimize           True to minimize the objective, False to maximize it
    random_seed        same seed = same run. ``seed`` is a shorter name for it
    parameter_control  hook of the Adaptive GA (default: Pc and Pm are constant)
    local_search       hook of the Hybrid GA (default: none)
    """

    def __init__(
        self,
        problem: Problem,
        crossover: CrossoverOperator,
        mutation: MutationOperator,
        population_size: int = 100,
        max_generations: int | None = None,
        selection: SelectionOperator | None = None,
        crossover_prob: float | None = None,
        mutation_prob: float | None = None,
        replacement: ReplacementStrategy | None = None,
        elitism_rate: float | None = None,
        stopping_criterion: StoppingCriterion | None = None,
        minimize: bool = True,
        random_seed: int | None = None,
        seed: int | None = None,
        parameter_control: ParameterControl | None = None,
        local_search: LocalSearch | None = None,
    ):
        if population_size < 2:
            raise ValueError("population_size must be at least 2.")
        if max_generations is not None and max_generations < 0:
            raise ValueError("max_generations cannot be negative.")

        self.problem = problem
        self.population_size = population_size
        self.selection = selection or TournamentSelection(tournament_size=3)
        self.crossover = crossover
        self.mutation = mutation
        self.minimize = minimize
        self.random_seed = random_seed if random_seed is not None else seed

        self.crossover_prob = check_probability(
            crossover.probability if crossover_prob is None else crossover_prob,
            "crossover_prob",
        )
        self.mutation_prob = check_probability(
            mutation.probability if mutation_prob is None else mutation_prob,
            "mutation_prob",
        )
        self.parameter_control = parameter_control or ConstantParameters(
            self.crossover_prob, self.mutation_prob
        )

        self.replacement = replacement or ElitistReplacement(elitism_rate=0.05)
        if elitism_rate is not None:
            self.replacement = copy.copy(self.replacement)  # do not modify the user's object
            self.replacement.set_elitism_rate(elitism_rate)

        self.stopping_criterion = self._build_stopping(stopping_criterion, max_generations)
        self.local_search = local_search
        self.evaluations = 0

    # ------------------------------------------------------------------
    # The 10-step pipeline
    # ------------------------------------------------------------------

    def run(self) -> OptimizationResult:
        """Run the evolution. The step numbers are those of the specification."""
        start_time = time.perf_counter()
        self._reset()

        # Step 1 - Initialize the population with the seeded generator.
        population = Population.initialize(self.problem, self.population_size, self.minimize)
        self._check_compatibility(population[0].chromosome)

        # Step 2 - Evaluate the initial population.
        self.evaluations += population.evaluate(self.problem)
        best_ever = population.get_best().clone()
        pc, pm = self.parameter_control.probabilities(population)
        history = [self._statistics(population, 0, best_ever, pc, pm)]

        # Step 9 - Check the stopping criterion (before each new generation).
        while not self.stopping_criterion.should_stop(history, self.minimize):
            generation = history[-1].generation + 1
            if self.problem.update(generation):
                self._evaluate_again(population, best_ever)

            # Steps 3, 4, 5 - Select the parents, cross them, mutate the children.
            pc, pm = self.parameter_control.probabilities(population)
            offspring = self._create_offspring(population, pc, pm)

            # Step 6 - Evaluate the new children only (unchanged clones are skipped).
            self.evaluations += offspring.evaluate(self.problem)
            if self.local_search is not None:
                self.local_search.refine(offspring, self._evaluate_and_count)

            # Step 7 - Build the next generation.
            best_ever = self._best_of(best_ever, offspring.get_best())
            population = self.replacement.replace(population, offspring)

            # Step 8 - Record the statistics.
            history.append(self._statistics(population, generation, best_ever, pc, pm))

        # Step 10 - Return the best solution and the full history.
        return OptimizationResult(
            best_individual=best_ever,
            history=history,
            execution_time=time.perf_counter() - start_time,
            stop_reason=self.stopping_criterion.reason(history, self.minimize),
            minimize=self.minimize,
            seed=self.random_seed,
        )

    # ------------------------------------------------------------------
    # Steps 3, 4 and 5: reproduction
    # ------------------------------------------------------------------

    def _create_offspring(self, population: Population, pc: float, pm: float) -> Population:
        """Create as many children as the replacement strategy asks for."""
        count = self.replacement.offspring_count(len(population))
        n_pairs = (count + 1) // 2
        parents = self.selection.select(population, 2 * n_pairs)

        children: list[Individual] = []
        for i in range(n_pairs):
            children.extend(self._mate(parents[2 * i], parents[2 * i + 1], pc))
        children = children[:count]  # one child too many when count is odd

        for child in children:
            self.mutation.mutate(child.chromosome, pm)
        return Population(children, self.minimize)

    def _mate(
        self, parent1: Individual, parent2: Individual, pc: float
    ) -> tuple[Individual, Individual]:
        """Crossover with probability Pc, otherwise the children are clones."""
        if self.rng.random() < pc:
            chromosome1, chromosome2 = self.crossover.crossover(
                parent1.chromosome, parent2.chromosome
            )
            return Individual(chromosome1), Individual(chromosome2)
        return parent1.clone(), parent2.clone()

    # ------------------------------------------------------------------
    # Small helpers
    # ------------------------------------------------------------------

    def _reset(self) -> None:
        """Prepare a new run: one fresh seeded generator shared by all components."""
        self.rng = np.random.default_rng(self.random_seed)
        self.evaluations = 0
        self.parameter_control.reset()
        components = [
            self.problem,
            self.selection,
            self.crossover,
            self.mutation,
            self.replacement,
            self.local_search,
        ]
        for component in components:
            if component is not None:
                component.set_rng(self.rng)

    def _check_compatibility(self, chromosome: Chromosome) -> None:
        """Each operator says itself whether it accepts this representation."""
        for operator in (self.crossover, self.mutation, self.local_search):
            if operator is not None:
                operator.check_compatibility(chromosome)

    def _evaluate_and_count(self, chromosome: Chromosome) -> float:
        """Given to the local search, so its evaluations are counted too."""
        self.evaluations += 1
        return self.problem.checked_evaluate(chromosome)

    def _evaluate_again(self, population: Population, best_ever: Individual) -> None:
        """The objective changed (dynamic penalty): all known values are out of date."""
        population.forget_fitness()
        self.evaluations += population.evaluate(self.problem)
        best_ever.fitness = self._evaluate_and_count(best_ever.chromosome)

    def _best_of(self, best_ever: Individual, challenger: Individual) -> Individual:
        """Keep a private clone of the best solution, so nothing can destroy it."""
        if challenger.is_better_than(best_ever, self.minimize):
            return challenger.clone()
        return best_ever

    def _statistics(
        self,
        population: Population,
        generation: int,
        best_ever: Individual,
        pc: float,
        pm: float,
    ) -> GenerationStats:
        return GenerationStats.from_population(
            population, generation, self.evaluations, best_ever.fitness, pc, pm
        )

    @staticmethod
    def _build_stopping(
        criterion: StoppingCriterion | None, max_generations: int | None
    ) -> StoppingCriterion:
        if criterion is None and max_generations is None:
            return MaxGenerationsCriterion(DEFAULT_MAX_GENERATIONS)
        if criterion is None:
            return MaxGenerationsCriterion(max_generations)
        if max_generations is None:
            return criterion
        return AnyCriterion(criterion, MaxGenerationsCriterion(max_generations))
