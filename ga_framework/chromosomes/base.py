from abc import ABC, abstractmethod
from typing import Any, Optional
import numpy as np


class Chromosome(ABC):
    """Base chromosome class with genes, fitness caching, and copy/validate methods."""

    def __init__(self, genes: np.ndarray, fitness: Optional[float] = None) -> None:
        self.genes = genes  # validated & copied in property setter
        self._fitness = fitness

    @property
    def genes(self) -> np.ndarray:
        return self._genes

    @genes.setter
    def genes(self, value: np.ndarray) -> None:
        validated = self.validate(value)
        # Defensive copy with explicit copy=True
        self._genes = np.array(validated, copy=True)
        # Whenever genes change, invalidate fitness cache
        self._fitness = None

    @property
    def fitness(self) -> Optional[float]:
        return self._fitness

    @fitness.setter
    def fitness(self, value: float) -> None:
        self._fitness = value

    @abstractmethod
    def validate(self, genes: np.ndarray) -> np.ndarray:
        """Validate and return sanitized genes array.

        Subclasses must implement this to check gene constraints.
        Should raise ValueError for invalid inputs.
        """

    def copy(self) -> "Chromosome":
        """Return a deep copy of this chromosome."""
        new = object.__new__(type(self))
        new._genes = self._genes.copy()
        new._fitness = self._fitness
        return new

    def __repr__(self) -> str:
        return f"{type(self).__name__}(genes={self._genes.tolist()}, fitness={self._fitness})"