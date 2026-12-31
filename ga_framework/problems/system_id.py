"""System identification: find K, zeta, omega_n of G(s) = K / (s^2 + 2 zeta wn s + wn^2).

We measure the step response y(t) of an unknown system and we look for the parameters
whose simulated response is the closest: J(X) = mean((y_measured - y_simulated)^2).
"""

from __future__ import annotations

import numpy as np

from ga_framework.chromosomes import Chromosome, RealChromosome
from ga_framework.problems.base import Problem


def step_response(parameters: np.ndarray, time: np.ndarray) -> np.ndarray:
    """Exact response of G(s) to a unit step.

    The poles are p1, p2 = wn * (-zeta +/- sqrt(zeta^2 - 1)), and
        y(t) = K / wn^2 * (1 + (p2 * exp(p1 t) - p1 * exp(p2 t)) / (p1 - p2)).
    Complex numbers handle the oscillating case (zeta < 1) and the non-oscillating
    case (zeta > 1) with the same formula.
    """
    gain, zeta, omega = parameters
    if abs(zeta - 1.0) < 1e-6:
        zeta = 1.0 + 1e-6  # avoid p1 = p2, i.e. a division by zero
    root = np.sqrt(complex(zeta**2 - 1.0))
    p1 = omega * (-zeta + root)
    p2 = omega * (-zeta - root)
    transient = (p2 * np.exp(p1 * time) - p1 * np.exp(p2 * time)) / (p1 - p2)
    return gain / omega**2 * (1.0 + transient.real)


class SystemIdentificationProblem(Problem):
    """genes = [K, zeta, omega_n]."""

    def __init__(
        self,
        time: np.ndarray,
        measured: np.ndarray,
        lower: tuple = (0.1, 0.05, 0.1),
        upper: tuple = (20.0, 2.0, 10.0),
    ):
        super().__init__()
        self.time = np.asarray(time, dtype=float)
        self.measured = np.asarray(measured, dtype=float)
        self.lower = np.asarray(lower, dtype=float)
        self.upper = np.asarray(upper, dtype=float)

    @classmethod
    def simulated(
        cls,
        true_parameters: tuple = (4.0, 0.3, 2.0),
        noise_std: float = 0.0,
        noise_seed: int = 0,
        duration: float = 10.0,
        n_samples: int = 200,
    ) -> "SystemIdentificationProblem":
        """Create fake measurements: exact response + Gaussian sensor noise."""
        time = np.linspace(0.0, duration, n_samples)
        noise_rng = np.random.default_rng(noise_seed)
        noise = noise_rng.normal(0.0, noise_std, size=n_samples)
        return cls(time, step_response(np.array(true_parameters), time) + noise)

    def create_random_chromosome(self) -> RealChromosome:
        return RealChromosome.random(self.lower, self.upper, self.rng)

    def evaluate(self, chromosome: Chromosome) -> float:
        error = self.measured - step_response(chromosome.genes, self.time)
        return float(np.mean(error**2))

    def describe(self, chromosome: Chromosome) -> str:
        gain, zeta, omega = chromosome.genes
        return f"K = {gain:.4f}, zeta = {zeta:.4f}, omega_n = {omega:.4f}"
