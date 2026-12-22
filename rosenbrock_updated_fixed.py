"""Domain D1 & D3: Rosenbrock Function (Real & Binary) and Nonlinear System Solving.

============================================================================
REFERENCE STUDY HEADER
----------------------------------------------------------------------------
OWNER               : Bachouche Rymene (Demo Benchmarks Lead — D5)
ROLE IN FRAMEWORK   : Provides continuous real-valued and binary Gray-coded
                      Rosenbrock benchmarks, an L-BFGS-B memetic local search
                      helper, and a 2D nonlinear root-finding problem with
                      SciPy baselines for comparison.
PREREQUISITES       :
  - Rosenbrock banana valley: global minimum f(1,...,1) = 0
  - `scipy.optimize.minimize(..., method="L-BFGS-B")` & `scipy.optimize.root`
  - Gray code XOR decoding (prevents Hamming cliffs in binary encodings)
  - Least-squares residual formulation: f1^2 + f2^2 = 0 iff f1 = f2 = 0
REBUILD TIPS        : Match bounds order `(low, high)` when passing to SciPy.
                      Always test `evaluate(np.ones(dim)) == 0.0` first.
============================================================================
"""

from __future__ import annotations

import time
from typing import Any
import numpy as np
from scipy import optimize

from ga_framework.chromosomes.base import Chromosome
from ga_framework.chromosomes.binary import BinaryChromosome
from ga_framework.chromosomes.real import RealChromosome
from ga_framework.problems.base import Problem


def _rosenbrock_value(x: np.ndarray) -> float:
    # MATH: Generalized n-D Rosenbrock sum_{i=0}^{n-2} [100*(x_{i+1}-x_i^2)^2 + (1-x_i)^2].
    # Narrow curved valley makes axis-aligned mutations struggle without crossover/local search.
    return float(np.sum(100.0 * (x[1:] - x[:-1] ** 2) ** 2 + (1.0 - x[:-1]) ** 2))


class RosenbrockProblem(Problem):
    """Continuous n-dimensional Rosenbrock minimization benchmark (Domain D1)."""

    def __init__(
        self,
        dim: int = 2,
        bounds: tuple[float, float] = (-5.0, 5.0),
    ) -> None:
        if not isinstance(dim, (int, np.integer)) or isinstance(dim, (bool, np.bool_)):
            raise TypeError("dim must be an integer.")
        if bounds[0] >= bounds[1]:
            raise ValueError("Lower bound must be smaller than upper bound.")
        if dim < 2:
            raise ValueError("RosenbrockProblem requires dim >= 2.")
        super().__init__(minimize=True)
        self.dim = int(dim)
        self.lower_bounds = np.full(self.dim, float(bounds[0]), dtype=np.float64)
        self.upper_bounds = np.full(self.dim, float(bounds[1]), dtype=np.float64)

    def create_random_chromosome(
        self, rng: np.random.Generator | None = None
    ) -> RealChromosome:
        rng = rng or np.random.default_rng()
        genes = rng.uniform(self.lower_bounds, self.upper_bounds)
        return RealChromosome(genes, self.lower_bounds, self.upper_bounds)

    def evaluate(self, chromosome: Chromosome) -> float:
        if not isinstance(chromosome, RealChromosome) or len(chromosome) != self.dim:
            raise TypeError(f"RosenbrockProblem expects a {self.dim}D RealChromosome.")
        return _rosenbrock_value(chromosome.genes)

    def solve_with_scipy(
        self, x0: np.ndarray | None = None, method: str = "L-BFGS-B"
    ) -> dict[str, Any]:
        """Solve using SciPy classical numerical solver for baseline comparison."""
        start = np.zeros(self.dim, dtype=np.float64) if x0 is None else np.asarray(x0, dtype=np.float64)
        if start.shape != (self.dim,):
            raise ValueError(f"x0 must have exactly {self.dim} elements.")
        t0 = time.perf_counter()
        bounds = list(zip(self.lower_bounds, self.upper_bounds))
        res = optimize.minimize(_rosenbrock_value, start, method=method, bounds=bounds)
        return {
            "x": res.x,
            "fun": float(res.fun),
            "nit": int(getattr(res, "nit", 0)),
            "nfev": int(res.nfev),
            "success": bool(res.success),
            "elapsed_time": time.perf_counter() - t0,
        }


class BinaryRosenbrockProblem(Problem):
    """Binary-encoded Rosenbrock benchmark (using Gray code decoding) for Binary vs. Real comparison."""

    def __init__(
        self,
        dim: int = 2,
        bounds: tuple[float, float] = (-5.0, 5.0),
        bits_per_var: int = 16,
        use_gray_code: bool = True,
    ) -> None:
        if not isinstance(dim, (int, np.integer)) or isinstance(dim, (bool, np.bool_)):
            raise TypeError("dim must be an integer.")
        if not isinstance(bits_per_var, (int, np.integer)) or isinstance(bits_per_var, (bool, np.bool_)):
            raise TypeError("bits_per_var must be an integer.")
        if bounds[0] >= bounds[1]:
            raise ValueError("Lower bound must be smaller than upper bound.")
        if dim < 2 or bits_per_var < 4:
            raise ValueError("Require dim >= 2 and bits_per_var >= 4.")
        super().__init__(minimize=True)
        self.dim = int(dim)
        self.bounds = (float(bounds[0]), float(bounds[1]))
        self.bits_per_var = int(bits_per_var)
        self.use_gray_code = bool(use_gray_code)
        # NUMPY: Bit weights [2^(B-1), ..., 2, 1] turn decoded bits into integers via dot product.
        self._weights = 2.0 ** np.arange(self.bits_per_var - 1, -1, -1, dtype=np.float64)
        self._max_int = float((1 << self.bits_per_var) - 1)

    def decode(self, chromosome: BinaryChromosome) -> np.ndarray:
        """Decode bitstring (with optional Gray-to-binary conversion) to continuous vector."""
        if not isinstance(chromosome, BinaryChromosome):
            raise TypeError("decode expects a BinaryChromosome.")
        expected_length = self.dim * self.bits_per_var
        if len(chromosome) != expected_length:
            raise ValueError(
                f"Expected a binary chromosome with {expected_length} bits, got {len(chromosome)}."
            )
        bits = chromosome.genes.reshape(self.dim, self.bits_per_var)
        if self.use_gray_code:
            # MATH: Gray->binary cumulative XOR: b_0 = g_0, b_k = b_{k-1} XOR g_k.
            # WHY: Adjacent integer values differ by only 1 bit in Gray code,
            # avoiding Hamming cliffs like 0111 -> 1000.
            bin_bits = np.empty_like(bits)
            bin_bits[:, 0] = bits[:, 0]
            for col in range(1, self.bits_per_var):
                bin_bits[:, col] = bin_bits[:, col - 1] ^ bits[:, col]
        else:
            bin_bits = bits
        ints = bin_bits @ self._weights
        lo, hi = self.bounds
        return lo + (ints / self._max_int) * (hi - lo)

    def create_random_chromosome(
        self, rng: np.random.Generator | None = None
    ) -> BinaryChromosome:
        rng = rng or np.random.default_rng()
        genes = rng.integers(0, 2, size=self.dim * self.bits_per_var, dtype=np.int8)
        return BinaryChromosome(genes)

    def evaluate(self, chromosome: Chromosome) -> float:
        if not isinstance(chromosome, BinaryChromosome):
            raise TypeError("BinaryRosenbrockProblem expects a BinaryChromosome.")
        x = self.decode(chromosome)
        return _rosenbrock_value(x)


def rosenbrock_local_search(
    chromosome: Chromosome,
    problem: Problem,
    rng: np.random.Generator,
    max_iter: int = 20,
) -> RealChromosome:
    """Bounded L-BFGS-B local refinement step for Hybrid Memetic GA on continuous problems."""
    if not isinstance(chromosome, RealChromosome):
        raise TypeError("rosenbrock_local_search requires a RealChromosome.")
    bounds = list(zip(chromosome.lower_bounds, chromosome.upper_bounds))

    # WHY: Wrapping `problem.evaluate` lets L-BFGS-B stay decoupled from the
    # chromosome class while still respecting box constraints.
    def obj(x: np.ndarray) -> float:
        return problem.evaluate(RealChromosome(x, chromosome.lower_bounds, chromosome.upper_bounds, clip=True))

    res = optimize.minimize(
        obj,
        chromosome.genes.copy(),
        method="L-BFGS-B",
        bounds=bounds,
        options={"maxiter": max_iter},
    )
    out = RealChromosome(res.x, chromosome.lower_bounds, chromosome.upper_bounds, clip=True)
    # WHY: Cache the refined fitness so the GA engine skips re-evaluating `out`.
    out.fitness = float(res.fun)
    return out


class NonlinearSystemProblem(Problem):
    """Domain D3: Solve f1(x,y) = x^2 + y^2 - 25 = 0, f2(x,y) = x - y - 1 = 0."""

    def __init__(self, bounds: tuple[float, float] = (-10.0, 10.0)) -> None:
        if bounds[0] >= bounds[1]:
            raise ValueError("Lower bound must be smaller than upper bound.")
        super().__init__(minimize=True)
        self.lower_bounds = np.full(2, float(bounds[0]), dtype=np.float64)
        self.upper_bounds = np.full(2, float(bounds[1]), dtype=np.float64)

    def create_random_chromosome(
        self, rng: np.random.Generator | None = None
    ) -> RealChromosome:
        rng = rng or np.random.default_rng()
        return RealChromosome(
            rng.uniform(self.lower_bounds, self.upper_bounds),
            self.lower_bounds,
            self.upper_bounds,
        )

    @staticmethod
    def residuals(xy: np.ndarray) -> np.ndarray:
        x, y = float(xy[0]), float(xy[1])
        # MATH: Exact roots are (4, 3) and (-3, -4); sum of squares equals 0 only at roots.
        return np.array([x**2 + y**2 - 25.0, x - y - 1.0], dtype=np.float64)

    def evaluate(self, chromosome: Chromosome) -> float:
        if not isinstance(chromosome, RealChromosome) or len(chromosome) != 2:
            raise TypeError("NonlinearSystemProblem expects a 2D RealChromosome.")
        f1, f2 = self.residuals(chromosome.genes)
        return float(f1**2 + f2**2)

    def solve_with_scipy_root(self, x0: tuple[float, float] = (1.0, 1.0)) -> dict[str, Any]:
        """Baseline solver via scipy.optimize.root."""
        t0 = time.perf_counter()
        sol = optimize.root(self.residuals, np.asarray(x0, dtype=np.float64))
        r = self.residuals(sol.x)
        return {
            "x": sol.x,
            "objective": float(np.sum(r**2)),
            "success": bool(sol.success),
            "elapsed_time": time.perf_counter() - t0,
        }
