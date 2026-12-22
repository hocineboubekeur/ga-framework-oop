"""Domain B1: Dynamic Second-Order System Parameter Identification.

============================================================================
REFERENCE STUDY HEADER
----------------------------------------------------------------------------
OWNER               : Bachouche Rymene (Demo Benchmarks Lead — D5)
ROLE IN FRAMEWORK   : Fits physical parameters [K, zeta, omega_n] of a canonical
                      second-order transfer function against noisy step-response
                      data using MSE fitness, with a SciPy least_squares baseline.
PREREQUISITES       :
  - Damping regimes: underdamped (zeta < 1), critical (zeta = 1), overdamped (zeta > 1)
  - Mean Squared Error (MSE) objective over time-series samples
  - `scipy.optimize.least_squares` with box bounds
REBUILD TIPS        : Watch the critical-damping tolerance (`1.0 +/- 1e-9`) so
                      `sqrt(1 - zeta^2)` never receives a negative number.
============================================================================
"""

from __future__ import annotations

import time
from typing import Any
import numpy as np
from scipy import optimize

from ga_framework.chromosomes.base import Chromosome
from ga_framework.chromosomes.real import RealChromosome
from ga_framework.problems.base import Problem


def second_order_step_response(
    t: np.ndarray, k: float, zeta: float, omega_n: float
) -> np.ndarray:
    """Analytical unit-step response of G(s) = K / (s^2 + 2*zeta*omega_n*s + omega_n^2)."""
    t = np.asarray(t, dtype=np.float64)
    if not np.all(np.isfinite(t)):
        raise ValueError("Time samples must all be finite.")
    if not np.all(np.isfinite([k, zeta, omega_n])):
        raise ValueError("System parameters must all be finite.")
    if zeta < 0.0:
        raise ValueError("Damping ratio zeta must be non-negative.")
    if omega_n <= 0.0:
        raise ValueError("Natural frequency omega_n must be positive.")

    # MATH: DC gain = lim_{t->inf} y(t) = K / omega_n^2.
    dc_gain = k / (omega_n ** 2)
    # Branch across the 3 damping regimes with a 1e-9 guard against sqrt(< 0).
    if zeta < 1.0 - 1e-9:
        # Underdamped: decaying sinusoid with damped frequency wd.
        wd = omega_n * np.sqrt(1.0 - zeta ** 2)
        envelope = np.exp(-zeta * omega_n * t)
        osc = np.cos(wd * t) + (zeta / np.sqrt(1.0 - zeta ** 2)) * np.sin(wd * t)
        return dc_gain * (1.0 - envelope * osc)
    if zeta <= 1.0 + 1e-9:
        # Critically damped: fastest non-oscillatory response.
        return dc_gain * (1.0 - np.exp(-omega_n * t) * (1.0 + omega_n * t))
    # Overdamped: sum of two decaying real exponentials (poles -r1, -r2).
    sq = np.sqrt(zeta ** 2 - 1.0)
    r1 = omega_n * (zeta - sq)
    r2 = omega_n * (zeta + sq)
    return dc_gain * (1.0 - (r2 * np.exp(-r1 * t) - r1 * np.exp(-r2 * t)) / (r2 - r1))


class SystemIdentificationProblem(Problem):
    """Estimate X = [K, zeta, omega_n] of G(s) = K / (s^2 + 2*zeta*omega_n*s + omega_n^2) via MSE."""

    def __init__(
        self,
        true_params: tuple[float, float, float] = (5.0, 0.35, 2.5),
        t_end: float = 10.0,
        n_points: int = 120,
        noise_std: float = 0.015,
        lower_bounds: tuple[float, float, float] = (0.1, 0.05, 0.2),
        upper_bounds: tuple[float, float, float] = (15.0, 2.0, 10.0),
        seed: int = 42,
    ) -> None:
        super().__init__(minimize=True)

        params = np.asarray(true_params, dtype=np.float64)
        self.lower_bounds = np.asarray(lower_bounds, dtype=np.float64)
        self.upper_bounds = np.asarray(upper_bounds, dtype=np.float64)

        if params.shape != (3,) or not np.all(np.isfinite(params)):
            raise ValueError("true_params must contain three finite values: [K, zeta, omega_n].")
        if self.lower_bounds.shape != (3,) or self.upper_bounds.shape != (3,):
            raise ValueError("lower_bounds and upper_bounds must each contain exactly three values.")
        if not np.all(np.isfinite(self.lower_bounds)) or not np.all(np.isfinite(self.upper_bounds)):
            raise ValueError("Parameter bounds must all be finite.")
        if np.any(self.lower_bounds >= self.upper_bounds):
            raise ValueError("Each lower bound must be strictly smaller than its upper bound.")
        if self.lower_bounds[1] < 0.0 or self.lower_bounds[2] <= 0.0:
            raise ValueError("Bounds must enforce zeta >= 0 and omega_n > 0.")
        if np.any(params < self.lower_bounds) or np.any(params > self.upper_bounds):
            raise ValueError("true_params must lie within the supplied parameter bounds.")

        if not np.isfinite(t_end) or t_end <= 0.0:
            raise ValueError("t_end must be a finite positive number.")
        if isinstance(n_points, (bool, np.bool_)) or not isinstance(n_points, (int, np.integer)):
            raise TypeError("n_points must be an integer.")
        if n_points < 2:
            raise ValueError("n_points must be at least 2.")
        if not np.isfinite(noise_std) or noise_std < 0.0:
            raise ValueError("noise_std must be a finite non-negative number.")

        self.true_params = tuple(float(v) for v in params)
        self.t = np.linspace(0.0, float(t_end), int(n_points))
        rng = np.random.default_rng(seed)
        clean_y = second_order_step_response(self.t, *self.true_params)
        self.y_measured = clean_y + rng.normal(0.0, float(noise_std), size=clean_y.shape)

    def create_random_chromosome(
        self, rng: np.random.Generator | None = None
    ) -> RealChromosome:
        rng = rng or np.random.default_rng()
        genes = rng.uniform(self.lower_bounds, self.upper_bounds)
        return RealChromosome(genes, self.lower_bounds, self.upper_bounds)

    def evaluate(self, chromosome: Chromosome) -> float:
        if not isinstance(chromosome, RealChromosome):
            raise TypeError("SystemIdentificationProblem requires a RealChromosome.")
        if len(chromosome) != 3:
            raise ValueError("SystemIdentificationProblem requires exactly 3 genes [K, zeta, omega_n].")
        k, zeta, wn = (float(v) for v in chromosome.genes)
        y_sim = second_order_step_response(self.t, k, zeta, wn)
        return float(np.mean((self.y_measured - y_sim) ** 2))

    def solve_with_scipy(
        self, x0: tuple[float, float, float] = (2.0, 0.6, 1.5)
    ) -> dict[str, Any]:
        """Compare against scipy.optimize.least_squares."""
        initial = np.asarray(x0, dtype=np.float64)
        if initial.shape != (3,) or not np.all(np.isfinite(initial)):
            raise ValueError("x0 must contain three finite values: [K, zeta, omega_n].")
        if np.any(initial < self.lower_bounds) or np.any(initial > self.upper_bounds):
            raise ValueError("x0 must lie within the supplied parameter bounds.")

        t0 = time.perf_counter()

        def residuals(p: np.ndarray) -> np.ndarray:
            return self.y_measured - second_order_step_response(self.t, float(p[0]), float(p[1]), float(p[2]))

        res = optimize.least_squares(
            residuals,
            initial,
            bounds=(self.lower_bounds, self.upper_bounds),
        )
        mse = float(np.mean(res.fun ** 2))
        return {
            "params": res.x,
            "mse": mse,
            "nfev": int(res.nfev),
            "success": bool(res.success),
            "elapsed_time": time.perf_counter() - t0,
        }
