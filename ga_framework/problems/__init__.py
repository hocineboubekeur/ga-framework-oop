"""Optimization problems (what we solve)."""

from ga_framework.problems.base import Problem
from ga_framework.problems.feature_selection import FeatureSelectionProblem
from ga_framework.problems.multi_objective import MultiObjectiveProblem, ZDT1Problem
from ga_framework.problems.penalty import (
    DynamicPenalty,
    PenalizedProblem,
    PenaltyFunction,
    StaticPenalty,
)
from ga_framework.problems.rosenbrock import BinaryRosenbrockProblem, RosenbrockProblem
from ga_framework.problems.substitution_cipher import (
    LanguageModel,
    SubstitutionCipherProblem,
)
from ga_framework.problems.system_id import SystemIdentificationProblem
from ga_framework.problems.tsp import TSPProblem

__all__ = [name for name in dir() if name[0].isupper()]
