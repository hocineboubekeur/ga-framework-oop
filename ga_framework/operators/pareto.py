"""BONUS - Multi-objective extension: NSGA-II (Deb et al., 2002).

The engine is NOT modified. NSGA-II is written as a ReplacementStrategy:
  1. merge parents and offspring;
  2. sort them in Pareto fronts (front 1 = nobody dominates them);
  3. inside a front, prefer isolated solutions (large crowding distance);
  4. keep the N best.

The pair (front, crowding) is then written as ONE number in ``fitness``:
fitness = front + 1 / (2 + crowding). Smaller is better, and a tournament on this
number is exactly the "crowded comparison" of NSGA-II.
"""

from __future__ import annotations

import numpy as np

from ga_framework.core.individual import Individual
from ga_framework.core.population import Population
from ga_framework.operators.replacement import ReplacementStrategy
from ga_framework.problems.multi_objective import MultiObjectiveProblem


def dominates(a: np.ndarray, b: np.ndarray) -> bool:
    """a dominates b: never worse, and strictly better at least once (minimization)."""
    return bool(np.all(a <= b) and np.any(a < b))


def non_dominated_fronts(objectives: np.ndarray) -> np.ndarray:
    """Return the front number (1, 2, 3...) of each line of ``objectives``."""
    # dominance[i, j] is True if solution i dominates solution j.
    a, b = objectives[:, None, :], objectives[None, :, :]
    dominance = np.all(a <= b, axis=2) & np.any(a < b, axis=2)

    front = np.zeros(len(objectives), dtype=int)
    current = 0
    while np.any(front == 0):
        current += 1
        waiting = front == 0
        dominated_by_waiting = dominance[waiting].any(axis=0)
        front[waiting & ~dominated_by_waiting] = current
    return front


def crowding_distances(objectives: np.ndarray) -> np.ndarray:
    """Distance between the two neighbours of each solution (inf at the extremes)."""
    n, n_objectives = objectives.shape
    distances = np.zeros(n)
    for m in range(n_objectives):
        order = np.argsort(objectives[:, m])
        values = objectives[order, m]
        distances[order[[0, -1]]] = np.inf
        width = values[-1] - values[0]
        if width > 0 and n > 2:
            distances[order[1:-1]] += (values[2:] - values[:-2]) / width
    return distances


class ParetoReplacement(ReplacementStrategy):
    """Use with ``minimize=True`` and a ``MultiObjectiveProblem``.

    After ``run()``, the solution is not one individual but ``self.pareto_front``.
    """

    def __init__(self, problem: MultiObjectiveProblem):
        super().__init__()
        self.problem = problem
        self.pareto_front: list[Individual] = []

    def replace(self, parents: Population, offspring: Population) -> Population:
        merged = [individual.clone() for individual in [*parents, *offspring]]
        objectives = np.array(
            [self.problem.evaluate_objectives(ind.chromosome) for ind in merged]
        )
        fronts = non_dominated_fronts(objectives)
        for front in np.unique(fronts):
            members = np.flatnonzero(fronts == front)
            crowding = crowding_distances(objectives[members])
            for index, distance in zip(members, crowding):
                merged[index].fitness = float(front + 1.0 / (2.0 + distance))

        next_population = Population(
            Population(merged, minimize=True).sorted_best_first()[: len(parents)],
            minimize=True,
        )
        self.pareto_front = [ind for ind in next_population if ind.fitness < 2.0]
        return next_population
