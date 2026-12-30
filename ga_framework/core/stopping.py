"""Stopping criteria. They only read the history, so the engine loop ignores them."""

from __future__ import annotations

from abc import ABC, abstractmethod

from ga_framework.core.result import GenerationStats


class StoppingCriterion(ABC):
    """Answers one question: "should the evolution stop now?" """

    @abstractmethod
    def should_stop(self, history: list[GenerationStats], minimize: bool) -> bool:
        """``history[-1]`` describes the current generation."""

    def reason(self, history: list[GenerationStats], minimize: bool) -> str:
        """Text shown in the final result."""
        return type(self).__name__


class MaxGenerationsCriterion(StoppingCriterion):
    """Stop after a fixed number of generations."""

    def __init__(self, max_generations: int):
        self.max_generations = max_generations

    def should_stop(self, history: list[GenerationStats], minimize: bool) -> bool:
        return history[-1].generation >= self.max_generations


class MaxEvaluationsCriterion(StoppingCriterion):
    """Stop after a budget of fitness evaluations.

    Needed for FAIR comparisons: one steady-state generation costs 2 evaluations
    while one generational step costs a whole population.

    Combine it with a generation limit: if all the individuals become identical and
    Pm = 0, nothing new is ever evaluated and the budget alone would never be spent.
    """

    def __init__(self, max_evaluations: int):
        self.max_evaluations = max_evaluations

    def should_stop(self, history: list[GenerationStats], minimize: bool) -> bool:
        return history[-1].evaluations >= self.max_evaluations


class TargetFitnessCriterion(StoppingCriterion):
    """Stop as soon as the best fitness is good enough."""

    def __init__(self, target: float):
        self.target = target

    def should_stop(self, history: list[GenerationStats], minimize: bool) -> bool:
        best = history[-1].best_so_far
        return best <= self.target if minimize else best >= self.target


class StagnationCriterion(StoppingCriterion):
    """Stop when the best fitness did not improve during ``patience`` generations.

    ``max_generations`` is an optional safety limit.
    """

    def __init__(
        self,
        patience: int = 50,
        max_generations: int | None = None,
        tolerance: float = 1e-12,
    ):
        self.patience = patience
        self.max_generations = max_generations
        self.tolerance = tolerance

    def should_stop(self, history: list[GenerationStats], minimize: bool) -> bool:
        return self._limit_reached(history) or self._is_stagnating(history)

    def _limit_reached(self, history: list[GenerationStats]) -> bool:
        if self.max_generations is None:
            return False
        return history[-1].generation >= self.max_generations

    def _is_stagnating(self, history: list[GenerationStats]) -> bool:
        if len(history) <= self.patience:
            return False
        before = history[-1 - self.patience].best_so_far
        now = history[-1].best_so_far
        return before == now or abs(before - now) <= self.tolerance

    def reason(self, history: list[GenerationStats], minimize: bool) -> str:
        if self._limit_reached(history):
            return "StagnationCriterion (max generations)"
        return f"StagnationCriterion (no progress for {self.patience} generations)"


class AnyCriterion(StoppingCriterion):
    """Combine several criteria: stop when at least one of them says stop."""

    def __init__(self, *criteria: StoppingCriterion):
        self.criteria = criteria

    def should_stop(self, history: list[GenerationStats], minimize: bool) -> bool:
        return any(c.should_stop(history, minimize) for c in self.criteria)

    def reason(self, history: list[GenerationStats], minimize: bool) -> str:
        triggered = [c for c in self.criteria if c.should_stop(history, minimize)]
        return " + ".join(c.reason(history, minimize) for c in triggered)
