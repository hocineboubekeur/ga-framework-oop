"""Compatibility check between an operator and a chromosome representation."""

from __future__ import annotations

from ga_framework.chromosomes.base import Chromosome


class IncompatibleOperatorError(TypeError):
    """Raised when an operator receives a representation it does not support."""


class ChromosomeOperator:
    """Mixin for operators that touch the genes (crossover, mutation, local search).

    Each operator declares the representations it supports in ``compatible_with``.
    The engine asks every operator ONCE, before the first generation, so a wrong
    configuration (e.g. one-point crossover on a TSP) fails immediately with a
    clear message instead of silently producing corrupted solutions.
    """

    compatible_with: tuple[type[Chromosome], ...] = (Chromosome,)

    def check_compatibility(self, chromosome: Chromosome) -> None:
        if not isinstance(chromosome, self.compatible_with):
            accepted = ", ".join(cls.__name__ for cls in self.compatible_with)
            raise IncompatibleOperatorError(
                f"{type(self).__name__} cannot be used with "
                f"{type(chromosome).__name__} (accepted: {accepted})."
            )


def check_probability(value: float, name: str) -> float:
    """Return ``value`` if it is a probability, raise ValueError otherwise."""
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} must be between 0 and 1, got {value}.")
    return value
