"""Abstract chromosome: the contract that every gene representation follows."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np


class Chromosome(ABC):
    """A candidate solution, stored as a NumPy array of genes.

    ``fitness`` is the "dirty flag" of the framework:
      * ``None``  -> the genes are new, the engine must evaluate them;
      * a number  -> the genes did not change, no need to evaluate again.
    Consequence: never write ``chromosome.genes[i] = ...`` directly, because the old
    fitness would stay. Use ``with_genes`` or a mutation operator.
    User code normally reads the fitness through the ``Individual`` wrapper.
    """

    def __init__(self, genes: np.ndarray):
        # np.array makes a COPY. If we kept a reference, changing the array outside
        # would silently change the chromosome and its fitness would become wrong.
        self.genes = np.array(genes)
        self.fitness: float | None = None

    # ----- Contract: every concrete representation must implement these -----

    @abstractmethod
    def copy(self) -> "Chromosome":
        """Return an independent copy (genes are NOT shared), fitness included."""

    @abstractmethod
    def is_valid(self) -> bool:
        """Return True if the genes respect the constraints of the representation."""

    @abstractmethod
    def repair(self) -> None:
        """Modify the genes in place so that ``is_valid()`` becomes True."""

    @abstractmethod
    def distance_to(self, other: "Chromosome") -> float:
        """Return a distance in [0, 1]. Used only to measure population diversity."""

    # ----- Shared behaviour -----

    def with_genes(self, genes: np.ndarray) -> "Chromosome":
        """Create a chromosome of the same type and same bounds, with other genes.

        Operators use this method to build children, so they never need to know
        which concrete class they are working with.
        """
        child = self.copy()
        child.genes = np.array(genes)  # copy, for the same reason as in __init__
        child.fitness = None  # new genes -> must be evaluated
        child.repair()  # validity is guaranteed here, for every operator
        return child

    def _check_valid(self) -> None:
        """Used by constructors to refuse invalid genes immediately."""
        if not self.is_valid():
            raise ValueError(f"Invalid genes for {type(self).__name__}: {self.genes}")

    def __len__(self) -> int:
        return len(self.genes)

    def __repr__(self) -> str:
        return f"{type(self).__name__}({self.genes.tolist()}, fitness={self.fitness})"
