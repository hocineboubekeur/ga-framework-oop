"""The five GA variants = five CONFIGURATIONS of the same engine.

There is no subclass of GeneticAlgorithm. A variant is obtained by injecting another
strategy (composition over inheritance), so all combinations stay possible, for
example an adaptive + hybrid GA.

Every function accepts the other parameters of GeneticAlgorithm as keyword arguments:

    ga = elitist_ga(problem, OrderCrossover(), SwapMutation(), k=2, seed=1)
"""

from __future__ import annotations

from ga_framework.core.engine import GeneticAlgorithm
from ga_framework.operators.crossover import CrossoverOperator
from ga_framework.operators.local_search import LocalSearch
from ga_framework.operators.mutation import MutationOperator
from ga_framework.operators.parameter_control import AdaptiveParameters
from ga_framework.operators.replacement import (
    ElitistReplacement,
    GenerationalReplacement,
    SteadyStateReplacement,
)
from ga_framework.problems.base import Problem


def simple_ga(
    problem: Problem, crossover: CrossoverOperator, mutation: MutationOperator, **settings
) -> GeneticAlgorithm:
    """Variant 1 - SGA: the offspring replace the whole population."""
    return GeneticAlgorithm(
        problem, crossover, mutation, replacement=GenerationalReplacement(), **settings
    )


def elitist_ga(
    problem: Problem,
    crossover: CrossoverOperator,
    mutation: MutationOperator,
    elitism_rate: float = 0.05,
    **settings,
) -> GeneticAlgorithm:
    """Variant 2 - Elitist: the best parents survive, so the best never gets worse."""
    return GeneticAlgorithm(
        problem, crossover, mutation, replacement=ElitistReplacement(elitism_rate), **settings
    )


def steady_state_ga(
    problem: Problem,
    crossover: CrossoverOperator,
    mutation: MutationOperator,
    k: int = 2,
    **settings,
) -> GeneticAlgorithm:
    """Variant 3 - Steady-State: only the k worst individuals are replaced per step."""
    return GeneticAlgorithm(
        problem, crossover, mutation, replacement=SteadyStateReplacement(k), **settings
    )


def adaptive_ga(
    problem: Problem,
    crossover: CrossoverOperator,
    mutation: MutationOperator,
    control: AdaptiveParameters | None = None,
    elitism_rate: float = 0.05,
    **settings,
) -> GeneticAlgorithm:
    """Variant 4 - Adaptive: Pc and Pm follow the variance of the fitness."""
    return GeneticAlgorithm(
        problem,
        crossover,
        mutation,
        replacement=ElitistReplacement(elitism_rate),
        parameter_control=control or AdaptiveParameters(),
        **settings,
    )


def hybrid_ga(
    problem: Problem,
    crossover: CrossoverOperator,
    mutation: MutationOperator,
    local_search: LocalSearch,
    elitism_rate: float = 0.05,
    **settings,
) -> GeneticAlgorithm:
    """Variant 5 - Hybrid / Memetic: local search improves the best children."""
    return GeneticAlgorithm(
        problem,
        crossover,
        mutation,
        replacement=ElitistReplacement(elitism_rate),
        local_search=local_search,
        **settings,
    )
