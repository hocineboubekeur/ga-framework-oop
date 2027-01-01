"""LIVE DEMO (D5) - the same GeneticAlgorithm class solves very different problems.

    python demo/live_demo.py            # the 3 mandatory benchmarks + the cipher
    python demo/live_demo.py 1          # only Rosenbrock (2 = features, 3 = TSP, 4 = cipher)
    python demo/live_demo.py --plots    # also open the figures
    python demo/live_demo.py --seed 7   # another seed, to show it was not chosen

At the end, the script proves that engine.py was not modified: its SHA-256
fingerprint is computed before the first problem and after the last one.
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT))  # the demo also works without "pip install"

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from ga_framework import GeneticAlgorithm, StagnationCriterion  # noqa: E402
from ga_framework.core import engine  # noqa: E402
from ga_framework.operators import (  # noqa: E402
    BitFlipMutation,
    GaussianMutation,
    OnePointCrossover,
    OrderCrossover,
    PartiallyMappedCrossover,
    SimulatedBinaryCrossover,
    SwapHillClimbing,
    SwapMutation,
    TournamentSelection,
)
from ga_framework.problems import (  # noqa: E402
    FeatureSelectionProblem,
    LanguageModel,
    RosenbrockProblem,
    SubstitutionCipherProblem,
    TSPProblem,
)
from ga_framework.problems.substitution_cipher import apply_key, random_key  # noqa: E402
from ga_framework.utils.visualization import plot_single_run, plot_tour  # noqa: E402


def engine_fingerprint() -> str:
    return hashlib.sha256(Path(inspect.getfile(engine)).read_bytes()).hexdigest()[:16]


def show_header(number: int, title: str, ga: GeneticAlgorithm) -> None:
    """Print which cartridges are plugged in the engine."""
    chromosome = ga.problem.create_random_chromosome()
    print(f"\n{'=' * 78}\nPROBLEM {number} - {title}\n{'=' * 78}")
    print(f"  engine     : {type(ga).__module__}.{type(ga).__name__}")
    print(f"  chromosome : {type(chromosome).__name__} ({len(chromosome)} genes)")
    print(f"  selection  : {type(ga.selection).__name__}")
    print(f"  crossover  : {type(ga.crossover).__name__} (Pc = {ga.crossover_prob})")
    print(f"  mutation   : {type(ga.mutation).__name__} (Pm = {ga.mutation_prob:.3g})")


def demo_rosenbrock(seed: int):
    """Real chromosome: Tournament + SBX + Gaussian mutation."""
    ga = GeneticAlgorithm(
        problem=RosenbrockProblem(),
        population_size=100,
        selection=TournamentSelection(3),
        crossover=SimulatedBinaryCrossover(probability=0.9, eta=5),
        mutation=GaussianMutation(probability=0.2, sigma=0.05),
        max_generations=300,
        minimize=True,
        seed=seed,
    )
    show_header(1, "Rosenbrock function (real-valued)", ga)
    result = ga.run()
    print(f"\n  {result}")
    print(f"  solution   : {ga.problem.describe(result.best_individual.chromosome)}")
    print("  expected   : (1, 1) with f = 0")
    return "Rosenbrock", result, None


def demo_feature_selection(seed: int):
    """Binary chromosome: Tournament + one-point + bit-flip."""
    problem = FeatureSelectionProblem.breast_cancer(n_noise_features=30)
    ga = GeneticAlgorithm(
        problem=problem,
        population_size=50,
        selection=TournamentSelection(3),
        crossover=OnePointCrossover(probability=0.9),
        mutation=BitFlipMutation(probability=1 / problem.n_features),
        max_generations=50,
        minimize=True,
        seed=seed,
    )
    show_header(2, "Feature selection (binary), 30 real + 30 noise features", ga)
    print("\n  testing about 2000 feature subsets...", flush=True)
    result = ga.run()
    mask = result.best_genes.astype(bool)
    everything = np.ones(problem.n_features, dtype=bool)
    print(f"  {result}")
    print(f"  selected   : {mask.sum()} features, including {mask[30:].sum()} noise features")
    print(f"  test accuracy with all 60 features     : {problem.test_accuracy(everything):.1%}")
    print(f"  test accuracy with the selected ones   : {problem.test_accuracy(mask):.1%}")
    return "Feature selection", result, None


def demo_tsp(seed: int):
    """Permutation chromosome: Tournament + OX + swap."""
    problem = TSPProblem.circle(20)
    ga = GeneticAlgorithm(
        problem=problem,
        population_size=120,
        selection=TournamentSelection(tournament_size=3),
        crossover=OrderCrossover(probability=0.85),
        mutation=SwapMutation(probability=0.3),
        stopping_criterion=StagnationCriterion(patience=100, max_generations=500),
        minimize=True,
        seed=seed,
    )
    show_header(3, "Traveling salesman, 20 cities on a circle (permutation)", ga)
    result = ga.run()
    optimum = problem.n_cities * problem.distance_matrix[0, 1]
    print(f"\n  {result}")
    print(f"  tour       : {problem.describe(result.best_individual.chromosome)}")
    print(f"  optimum    : {optimum:.3f} (follow the circle)")
    print(f"  gap        : {100 * abs(result.best_fitness / optimum - 1):.2f} %")
    return "TSP", result, (problem.coordinates, result.best_genes)


def demo_cipher(seed: int):
    """Permutation chromosome again, but we MAXIMIZE and use PMX + local search."""
    message = (PROJECT / "experiments" / "data" / "moby_dick_opening.txt").read_text()[:500]
    secret = apply_key(message, random_key(2026))
    ga = GeneticAlgorithm(
        problem=SubstitutionCipherProblem(secret, LanguageModel.english()),
        population_size=200,
        selection=TournamentSelection(3),
        crossover=PartiallyMappedCrossover(probability=0.9),
        mutation=SwapMutation(probability=0.3),
        local_search=SwapHillClimbing(individuals=1, trials=50),
        max_generations=100,
        minimize=False,
        seed=seed,
    )
    show_header(4, "Main application: breaking a substitution cipher (permutation)", ga)
    print(f"\n  cipher text: {secret[:150]}...")
    result = ga.run()
    best = result.best_individual.chromosome
    print(f"\n  {result}")
    print(f"  decrypted  : {ga.problem.decrypt(best)[:150]}...")
    print(f"  accuracy   : {ga.problem.accuracy(best, message):.1%} of the letters")
    return "Substitution cipher", result, None


DEMOS = {"1": demo_rosenbrock, "2": demo_feature_selection, "3": demo_tsp, "4": demo_cipher}


def show_plots(outputs) -> None:
    figure, axes = plt.subplots(1, len(outputs), figsize=(5 * len(outputs), 4), squeeze=False)
    for ax, (title, result, _) in zip(axes[0], outputs):
        plot_single_run(result, ax, title)
    figure.tight_layout()
    for title, result, tour in outputs:
        if tour is not None:
            plot_tour(*tour, title=f"{title}: length = {result.best_fitness:.1f}")
    plt.show()


def main() -> None:
    parser = argparse.ArgumentParser(description="Live demonstration of ga_framework")
    parser.add_argument("problems", nargs="*", help="1, 2, 3 and/or 4 (default: all)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--plots", action="store_true", help="open the figures at the end")
    arguments = parser.parse_args()

    before = engine_fingerprint()
    chosen = arguments.problems or list(DEMOS)
    outputs = [DEMOS[number](arguments.seed) for number in chosen]
    after = engine_fingerprint()

    print(f"\n{'=' * 78}\nPROOF - the engine was never modified\n{'=' * 78}")
    print(f"  engine.py before the first problem : {before}")
    print(f"  engine.py after the last problem   : {after}")
    print(f"  identical: {before == after}\n")
    if arguments.plots:
        show_plots(outputs)


if __name__ == "__main__":
    main()
