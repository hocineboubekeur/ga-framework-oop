"""Traveling Salesman Problem: shortest closed tour visiting each city once."""

from __future__ import annotations

import numpy as np

from ga_framework.chromosomes import Chromosome, PermutationChromosome
from ga_framework.problems.base import Problem


class TSPProblem(Problem):
    """genes = order of the visits. Example: [2, 0, 1] = 2 -> 0 -> 1 -> back to 2."""

    def __init__(self, distance_matrix: np.ndarray, coordinates: np.ndarray | None = None):
        super().__init__()
        self.distance_matrix = np.asarray(distance_matrix, dtype=float)
        self.coordinates = coordinates  # only used to draw the tour
        n_rows, n_columns = self.distance_matrix.shape
        if n_rows != n_columns:
            raise ValueError("The distance matrix must be square.")

    # ----- Three ways to create an instance -----

    @classmethod
    def from_coordinates(cls, coordinates: np.ndarray) -> "TSPProblem":
        """Euclidean distances between points (x, y)."""
        coordinates = np.asarray(coordinates, dtype=float)
        differences = coordinates[:, None, :] - coordinates[None, :, :]
        return cls(np.sqrt((differences**2).sum(axis=2)), coordinates)

    @classmethod
    def random_cities(cls, n_cities: int, map_seed: int = 0) -> "TSPProblem":
        """Random cities in a 100 x 100 square. ``map_seed`` fixes the map."""
        map_rng = np.random.default_rng(map_seed)
        return cls.from_coordinates(map_rng.uniform(0, 100, size=(n_cities, 2)))

    @classmethod
    def circle(cls, n_cities: int, radius: float = 50.0) -> "TSPProblem":
        """Cities on a circle: the optimum is known (follow the circle)."""
        angles = 2 * np.pi * np.arange(n_cities) / n_cities
        points = radius * np.column_stack([np.cos(angles), np.sin(angles)])
        return cls.from_coordinates(points)

    # ----- Contract of Problem -----

    @property
    def n_cities(self) -> int:
        return len(self.distance_matrix)

    def create_random_chromosome(self) -> PermutationChromosome:
        return PermutationChromosome.random(self.n_cities, self.rng)

    def evaluate(self, chromosome: Chromosome) -> float:
        tour = chromosome.genes
        next_city = np.append(tour[1:], tour[0])  # the last city goes back to the first
        return float(self.distance_matrix[tour, next_city].sum())

    def describe(self, chromosome: Chromosome) -> str:
        return " -> ".join(str(city) for city in chromosome.genes)
