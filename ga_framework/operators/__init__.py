"""Genetic operators: interchangeable strategies injected in the engine."""

from ga_framework.operators.compatibility import IncompatibleOperatorError
from ga_framework.operators.crossover import (
    ArithmeticCrossover,
    BlendCrossover,
    CrossoverOperator,
    OnePointCrossover,
    OrderCrossover,
    PartiallyMappedCrossover,
    SimulatedBinaryCrossover,
    TwoPointCrossover,
    UniformCrossover,
)
from ga_framework.operators.local_search import (
    GaussianHillClimbing,
    LocalSearch,
    SwapHillClimbing,
    TwoOptSearch,
)
from ga_framework.operators.mutation import (
    BitFlipMutation,
    GaussianMutation,
    InsertionMutation,
    MutationOperator,
    PolynomialMutation,
    RandomResettingMutation,
    SwapMutation,
    UniformMutation,
)
from ga_framework.operators.parameter_control import (
    AdaptiveParameters,
    ConstantParameters,
    ParameterControl,
)
from ga_framework.operators.pareto import ParetoReplacement
from ga_framework.operators.replacement import (
    ElitistReplacement,
    GenerationalReplacement,
    ReplacementStrategy,
    SteadyStateReplacement,
)
from ga_framework.operators.selection import (
    RankSelection,
    RouletteWheelSelection,
    SelectionOperator,
    StochasticUniversalSampling,
    TournamentSelection,
)

__all__ = [name for name in dir() if name[0].isupper()]
