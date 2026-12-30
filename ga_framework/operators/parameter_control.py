"""Parameter control: which Pc and Pm must be used at this generation?

This strategy is what turns the standard GA into the ADAPTIVE GA (variant 4).
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from ga_framework.core.population import Population


class ParameterControl(ABC):
    @abstractmethod
    def probabilities(self, population: Population) -> tuple[float, float]:
        """Return (Pc, Pm) for the next generation."""

    def reset(self) -> None:
        """Called at the start of each run. Forget the previous run."""


class ConstantParameters(ParameterControl):
    """Default behaviour: Pc and Pm never change."""

    def __init__(self, crossover_prob: float, mutation_prob: float):
        self.crossover_prob = crossover_prob
        self.mutation_prob = mutation_prob

    def probabilities(self, population: Population) -> tuple[float, float]:
        return self.crossover_prob, self.mutation_prob


class AdaptiveParameters(ParameterControl):
    """Pc and Pm follow the spread of the fitness values.

        spread = std(fitness now) / std(fitness of the first generation), cut at 1
        Pm = pm_max - spread * (pm_max - pm_min)
        Pc = pc_min + spread * (pc_max - pc_min)

    * Diverse population (spread close to 1): low Pm, high Pc -> combine solutions.
    * Everybody is similar (spread close to 0): Pm rises -> escape the local optimum.
    """

    def __init__(
        self,
        pc_min: float = 0.6,
        pc_max: float = 0.9,
        pm_min: float = 0.05,
        pm_max: float = 0.4,
    ):
        self.pc_min, self.pc_max = pc_min, pc_max
        self.pm_min, self.pm_max = pm_min, pm_max
        self.initial_std: float | None = None

    def reset(self) -> None:
        self.initial_std = None

    def probabilities(self, population: Population) -> tuple[float, float]:
        values = population.finite_fitness_values()
        std = float(values.std()) if len(values) > 0 else 0.0
        if self.initial_std is None:
            self.initial_std = std
        spread = min(1.0, std / self.initial_std) if self.initial_std > 0 else 0.0
        pm = self.pm_max - spread * (self.pm_max - self.pm_min)
        pc = self.pc_min + spread * (self.pc_max - self.pc_min)
        return pc, pm
