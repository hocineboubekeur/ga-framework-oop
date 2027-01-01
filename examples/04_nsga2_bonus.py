"""EXAMPLE 4 - BONUS: NSGA-II with the unchanged engine.

Only the replacement strategy is different (ParetoReplacement).
The figure is saved in results/figures/nsga2_zdt1.png.
"""

import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT))

import matplotlib.pyplot as plt
import numpy as np

from ga_framework import GeneticAlgorithm
from ga_framework.operators import (
    GaussianMutation,
    ParetoReplacement,
    SimulatedBinaryCrossover,
    TournamentSelection,
)
from ga_framework.problems import ZDT1Problem
from ga_framework.utils.visualization import COLORS

if __name__ == "__main__":
    problem = ZDT1Problem(dimension=10)
    replacement = ParetoReplacement(problem)
    ga = GeneticAlgorithm(
        problem,
        SimulatedBinaryCrossover(0.9),
        GaussianMutation(0.1, sigma=0.05),
        population_size=100,
        max_generations=250,
        selection=TournamentSelection(2),
        replacement=replacement,
        seed=0,
    )
    ga.run()
    front = np.array(
        [problem.evaluate_objectives(ind.chromosome) for ind in replacement.pareto_front]
    )
    gap = np.abs(front[:, 1] - (1 - np.sqrt(front[:, 0])))
    print(f"{len(front)} non-dominated solutions, mean gap to the true front = {gap.mean():.4f}")

    figure, ax = plt.subplots(figsize=(6, 4))
    f1 = np.linspace(0, 1, 200)
    ax.plot(f1, 1 - np.sqrt(f1), color=COLORS[1], lw=2, label="True Pareto front")
    ax.scatter(front[:, 0], front[:, 1], s=22, color=COLORS[0], edgecolor="white",
               linewidth=0.5, zorder=3, label="NSGA-II (100 solutions)")  # fmt: skip
    ax.set(title="NSGA-II on ZDT1", xlabel="f1 (minimize)", ylabel="f2 (minimize)")
    ax.legend()
    output = PROJECT / "results" / "figures" / "nsga2_zdt1.png"
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output)
    print("figure saved in", output.relative_to(PROJECT))
