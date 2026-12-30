"""ga_framework: a generic object-oriented genetic algorithm library.

Quick start:

    from ga_framework import GeneticAlgorithm
    from ga_framework.operators import OrderCrossover, SwapMutation
    from ga_framework.problems import TSPProblem

    ga = GeneticAlgorithm(TSPProblem.random_cities(20), OrderCrossover(), SwapMutation(0.3))
    print(ga.run())
"""

from ga_framework.core.engine import GeneticAlgorithm
from ga_framework.core.individual import Individual
from ga_framework.core.population import Population
from ga_framework.core.result import GenerationStats, OptimizationResult
from ga_framework.core.stopping import (
    AnyCriterion,
    MaxEvaluationsCriterion,
    MaxGenerationsCriterion,
    StagnationCriterion,
    StoppingCriterion,
    TargetFitnessCriterion,
)
from ga_framework.core.variants import (
    adaptive_ga,
    elitist_ga,
    hybrid_ga,
    simple_ga,
    steady_state_ga,
)

__all__ = [
    "GeneticAlgorithm",
    "Individual",
    "Population",
    "GenerationStats",
    "OptimizationResult",
    "StoppingCriterion",
    "MaxGenerationsCriterion",
    "MaxEvaluationsCriterion",
    "TargetFitnessCriterion",
    "StagnationCriterion",
    "AnyCriterion",
    "simple_ga",
    "elitist_ga",
    "steady_state_ga",
    "adaptive_ga",
    "hybrid_ga",
]
