"""Domain D2: Traveling Salesman Problem (TSP) and 2-opt Memetic Local Search.

============================================================================
REFERENCE STUDY HEADER
----------------------------------------------------------------------------
OWNER               : Bachouche Rymene (Demo Benchmarks Lead — D5)
ROLE IN FRAMEWORK   : Implements symmetric Euclidean TSP on `PermutationChromosome`
                      plus a 2-opt segment-reversal local search for memetic GA.
PREREQUISITES       :
  - Broadcasting pairwise distances: `pts[:, None, :] - pts[None, :, :]`
  - Circular indexing with `np.roll(tour, -1)` to close the tour loop
  - 2-opt move: replace edges (a,b),(c,d) with (a,c),(b,d) by reversing [i+1:j+1]
  - Edge case: skip `i == 0 and j == n - 1` (reversing the whole tour is a no-op)
REBUILD TIPS        : Test `create_benchmark(n, layout='circle')` first — the
                      optimal tour walks sequentially around the perimeter, so
                      you can verify exact optimality immediately.
============================================================================
"""

from __future__ import annotations

import numpy as np

from ga_framework.chromosomes.base import Chromosome
from ga_framework.chromosomes.permutation import PermutationChromosome
from ga_framework.problems.base import Problem


class TSPProblem(Problem):
    """Symmetric Euclidean Traveling Salesman Problem using PermutationChromosome."""

    def __init__(
        self,
        distance_matrix: np.ndarray,
        coords: np.ndarray | None = None,
    ) -> None:
        super().__init__(minimize=True)
        dist = np.asarray(distance_matrix, dtype=np.float64)
        if dist.ndim != 2 or dist.shape[0] != dist.shape[1] or dist.shape[0] < 2:
            raise ValueError("distance_matrix must be a square (N x N) matrix with N >= 2.")
        if not np.all(np.isfinite(dist)):
            raise ValueError("distance_matrix must contain only finite values.")
        if np.any(dist < 0.0):
            raise ValueError("distance_matrix cannot contain negative distances.")
        if not np.allclose(dist, dist.T, rtol=1e-10, atol=1e-10):
            raise ValueError("distance_matrix must be symmetric.")
        if not np.allclose(np.diag(dist), 0.0, rtol=0.0, atol=1e-10):
            raise ValueError("distance_matrix must have a zero diagonal.")

        self.distance_matrix: np.ndarray = dist.copy()
        self.n_cities: int = int(dist.shape[0])
        if coords is None:
            self.coords = None
        else:
            pts = np.asarray(coords, dtype=np.float64)
            if pts.shape != (self.n_cities, 2) or not np.all(np.isfinite(pts)):
                raise ValueError("coords must be a finite array with shape (N, 2).")
            self.coords = pts.copy()

    def create_random_chromosome(
        self, rng: np.random.Generator | None = None
    ) -> PermutationChromosome:
        rng = rng or np.random.default_rng()
        return PermutationChromosome(rng.permutation(self.n_cities))

    def evaluate(self, chromosome: Chromosome) -> float:
        if not isinstance(chromosome, PermutationChromosome) or len(chromosome) != self.n_cities:
            raise TypeError(f"TSPProblem requires a {self.n_cities}-city PermutationChromosome.")
        # NUMPY: `np.roll(tour, -1)` shifts cities left by 1 so edge (tour[-1], tour[0])
        # closes the cycle without writing a Python loop.
        tour = chromosome.genes
        return float(np.sum(self.distance_matrix[tour, np.roll(tour, -1)]))

    @classmethod
    def from_coords(cls, coords: np.ndarray) -> TSPProblem:
        """Build a TSPProblem from (N, 2) city coordinates."""
        pts = np.asarray(coords, dtype=np.float64)
        if pts.ndim != 2 or pts.shape[1] != 2 or pts.shape[0] < 2:
            raise ValueError("coords must have shape (N, 2) with N >= 2.")
        if not np.all(np.isfinite(pts)):
            raise ValueError("coords must contain only finite values.")
        # NUMPY: Broadcasting (N,1,2) - (1,N,2) yields full (N,N,2) pairwise deltas.
        diff = pts[:, None, :] - pts[None, :, :]
        dist_matrix = np.sqrt(np.sum(diff * diff, axis=-1))
        return cls(distance_matrix=dist_matrix, coords=pts)

    @classmethod
    def create_benchmark(
        cls,
        n_cities: int = 20,
        layout: str = "random",
        seed: int = 42,
    ) -> TSPProblem:
        """Create reproducible TSP benchmark ('random' in [0,100]^2 or 'circle' of radius 50)."""
        if isinstance(n_cities, (bool, np.bool_)) or not isinstance(n_cities, (int, np.integer)) or n_cities < 2:
            raise ValueError("n_cities must be an integer >= 2.")
        rng = np.random.default_rng(seed)
        if layout == "circle":
            angles = np.linspace(0.0, 2.0 * np.pi, n_cities, endpoint=False)
            coords = np.column_stack([50.0 + 45.0 * np.cos(angles), 50.0 + 45.0 * np.sin(angles)])
        elif layout == "random":
            coords = rng.uniform(0.0, 100.0, size=(n_cities, 2))
        else:
            raise ValueError("layout must be 'random' or 'circle'.")
        return cls.from_coords(coords)


def tsp_two_opt_local_search(
    chromosome: Chromosome,
    problem: Problem,
    rng: np.random.Generator,
    max_passes: int = 2,
) -> PermutationChromosome:
    """2-opt tour improvement local search for Hybrid Memetic GA on TSP."""
    if not isinstance(chromosome, PermutationChromosome) or not isinstance(problem, TSPProblem):
        raise TypeError("tsp_two_opt_local_search requires PermutationChromosome and TSPProblem.")

    if isinstance(max_passes, (bool, np.bool_)) or not isinstance(max_passes, (int, np.integer)) or max_passes < 0:
        raise ValueError("max_passes must be a non-negative integer.")

    D = problem.distance_matrix
    tour = chromosome.genes.copy()
    n = tour.size
    if n < 4:
        result = chromosome.copy()
        result.fitness = problem.evaluate(result)
        return result

    for _ in range(max_passes):
        improved = False
        for i in range(n - 1):
            a, b = int(tour[i]), int(tour[(i + 1) % n])
            d_ab = D[a, b]
            for j in range(i + 2, n):
                # TRAP: Edge (tour[0], tour[n-1]) is adjacent in a closed cycle;
                # reversing between them yields the same undirected tour.
                if i == 0 and j == n - 1:
                    continue
                c, d = int(tour[j]), int(tour[(j + 1) % n])
                # MATH: O(1) delta evaluation — positive gain means replacing
                # (a,b)+(c,d) with (a,c)+(b,d) strictly shortens the tour.
                gain = (d_ab + D[c, d]) - (D[a, c] + D[b, d])
                if gain > 1e-10:
                    # Slice reversal reconnects a->c and b->d in-place.
                    tour[i + 1 : j + 1] = tour[i + 1 : j + 1][::-1]
                    b = int(tour[(i + 1) % n])
                    d_ab = D[a, b]
                    improved = True
        if not improved:
            break

    result = PermutationChromosome(tour)
    result.fitness = problem.evaluate(result)
    return result
