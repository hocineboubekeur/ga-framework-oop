"""One small base class that gives every random component a seeded generator."""

from __future__ import annotations

import numpy as np


class RandomComponent:
    """Base class of everything that needs random numbers (problems, operators...).

    Reproducibility rule of the framework: nobody calls ``np.random.xxx``
    directly. The engine creates ONE seeded NumPy Generator and hands it to all
    components with ``set_rng``. Same seed -> same random numbers -> same run.
    """

    def __init__(self) -> None:
        # Unseeded generator, so a component also works alone (outside the engine).
        self.rng: np.random.Generator = np.random.default_rng()

    def set_rng(self, rng: np.random.Generator) -> None:
        """Called by the engine to share its seeded generator."""
        self.rng = rng
