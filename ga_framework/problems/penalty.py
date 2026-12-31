"""Constraints: add a static or dynamic penalty to ANY problem (Decorator pattern).

    problem = PenalizedProblem(KnapsackProblem(...), constraints=[overweight],
                               penalty=StaticPenalty(weight=10), minimize=False)

Neither the original problem nor the engine is modified.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Callable

from ga_framework.chromosomes.base import Chromosome
from ga_framework.problems.base import Problem

# A constraint returns the size of the violation: 0 = respected, > 0 = violated.
Constraint = Callable[[Chromosome], float]


class PenaltyFunction(ABC):
    """How much does a violation cost at generation t?"""

    is_dynamic = False

    @abstractmethod
    def cost(self, violation: float, generation: int) -> float:
        """Return a positive cost."""


class StaticPenalty(PenaltyFunction):
    """cost = weight * violation (the same during the whole run)."""

    def __init__(self, weight: float):
        self.weight = weight

    def cost(self, violation: float, generation: int) -> float:
        return self.weight * violation


class DynamicPenalty(PenaltyFunction):
    """cost = weight * (1 + growth * t) * violation.

    Tolerant at the beginning (exploration through infeasible regions), severe at
    the end (the final solution must be feasible).
    """

    is_dynamic = True

    def __init__(self, weight: float, growth: float = 0.1):
        self.weight = weight
        self.growth = growth

    def cost(self, violation: float, generation: int) -> float:
        return self.weight * (1.0 + self.growth * generation) * violation


class PenalizedProblem(Problem):
    """Wraps a problem and adds the penalty to its objective."""

    def __init__(
        self,
        problem: Problem,
        constraints: list[Constraint],
        penalty: PenaltyFunction,
        minimize: bool = True,
    ):
        super().__init__()
        self.problem = problem
        self.constraints = constraints
        self.penalty = penalty
        self.minimize = minimize
        self.generation = 0

    def set_rng(self, rng) -> None:
        super().set_rng(rng)
        self.problem.set_rng(rng)

    def create_random_chromosome(self) -> Chromosome:
        return self.problem.create_random_chromosome()

    def total_violation(self, chromosome: Chromosome) -> float:
        return sum(max(0.0, constraint(chromosome)) for constraint in self.constraints)

    def is_feasible(self, chromosome: Chromosome) -> bool:
        return self.total_violation(chromosome) == 0

    def evaluate(self, chromosome: Chromosome) -> float:
        cost = self.penalty.cost(self.total_violation(chromosome), self.generation)
        objective = self.problem.evaluate(chromosome)
        # The penalty must always make the solution WORSE.
        return objective + cost if self.minimize else objective - cost

    def update(self, generation: int) -> bool:
        self.generation = generation
        return self.penalty.is_dynamic

    def describe(self, chromosome: Chromosome) -> str:
        return self.problem.describe(chromosome)
