"""EXAMPLE 1 - integer chromosome: tune a decision tree (application C2, small version).

Shows how a user adds a new problem WITHOUT touching the package: one class, two methods.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sklearn.datasets import load_wine
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.tree import DecisionTreeClassifier

from ga_framework import GeneticAlgorithm
from ga_framework.chromosomes import IntegerChromosome
from ga_framework.operators import RandomResettingMutation, UniformCrossover
from ga_framework.problems import Problem


class DecisionTreeTuning(Problem):
    """genes = [max_depth, min_samples_split, min_samples_leaf]"""

    lower, upper = [1, 2, 1], [15, 30, 20]

    def __init__(self):
        super().__init__()
        X, y = load_wine(return_X_y=True)
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=0.3, stratify=y, random_state=0
        )

    def create_random_chromosome(self):
        return IntegerChromosome.random(self.lower, self.upper, self.rng)

    def build_tree(self, chromosome):
        depth, split, leaf = (int(gene) for gene in chromosome.genes)
        return DecisionTreeClassifier(
            max_depth=depth, min_samples_split=split, min_samples_leaf=leaf, random_state=0
        )

    def evaluate(self, chromosome):
        """Cross-validation error on the training set only (no data leakage)."""
        scores = cross_val_score(self.build_tree(chromosome), self.X_train, self.y_train, cv=5)
        return 1.0 - scores.mean()


if __name__ == "__main__":
    problem = DecisionTreeTuning()
    ga = GeneticAlgorithm(
        problem,
        UniformCrossover(0.9),
        RandomResettingMutation(0.2),
        population_size=20,
        max_generations=15,
        seed=0,
    )
    result = ga.run()
    tree = problem.build_tree(result.best_individual.chromosome)
    tree.fit(problem.X_train, problem.y_train)
    print(result)
    print("max_depth, min_samples_split, min_samples_leaf =", result.best_genes.tolist())
    print(f"test accuracy = {tree.score(problem.X_test, problem.y_test):.1%}")
