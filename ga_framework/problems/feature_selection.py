"""Feature selection: which columns of a dataset are really useful?

Minimize J(X) = classification_error(X) + lambda * (number of features / n).

No data leakage:
  * the GA only sees the TRAINING set, and the error is a cross-validation error;
  * in each fold, the mean and std used for scaling come from the training part only;
  * the TEST set is used once, at the very end, by ``test_accuracy``.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial.distance import cdist
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ga_framework.chromosomes import BinaryChromosome, Chromosome
from ga_framework.problems.base import Problem

N_NEIGHBORS = 5


class FeatureSelectionProblem(Problem):
    """genes[i] = 1 if the feature number i is kept. The labels y must be 0 or 1."""

    def __init__(
        self,
        X: np.ndarray,
        y: np.ndarray,
        feature_names: list[str] | None = None,
        penalty: float = 0.05,  # this is lambda
        n_folds: int = 5,
        split_seed: int = 0,
    ):
        super().__init__()
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=0.3, stratify=y, random_state=split_seed
        )
        self.n_features = X.shape[1]
        self.feature_names = feature_names or [f"x{i}" for i in range(self.n_features)]
        self.penalty = penalty
        # The folds are fixed: the same mask always gets the same score.
        splitter = StratifiedKFold(n_folds, shuffle=True, random_state=split_seed)
        self.folds = [
            self._scaled_fold(train, validation)
            for train, validation in splitter.split(self.X_train, self.y_train)
        ]
        # The masks already seen are remembered, to avoid computing them again.
        self._known_errors: dict[bytes, float] = {}

    @classmethod
    def breast_cancer(cls, n_noise_features: int = 30, noise_seed: int = 0, **settings):
        """Wisconsin dataset (30 real features) + pure random columns.

        We KNOW that the random columns are useless, so we can check that the GA
        rejects them.
        """
        data = load_breast_cancer()
        noise_rng = np.random.default_rng(noise_seed)
        noise = noise_rng.normal(size=(len(data.data), n_noise_features))
        X = np.hstack([data.data, noise])
        names = list(data.feature_names) + [f"noise_{i}" for i in range(n_noise_features)]
        return cls(X, data.target, names, **settings)

    # ----- Contract of Problem -----

    def create_random_chromosome(self) -> BinaryChromosome:
        return BinaryChromosome.random(self.n_features, self.rng)

    def evaluate(self, chromosome: Chromosome) -> float:
        mask = chromosome.genes.astype(bool)
        return self.classification_error(mask) + self.penalty * mask.mean()

    # ----- Machine learning part: K-nearest neighbours, K = 5 -----

    def _scaled_fold(self, train: np.ndarray, validation: np.ndarray) -> tuple:
        """Prepare one fold: scale both parts with the statistics of the training part.

        The scaling of a column does not depend on the other columns, so it is done
        once here and not again for each mask (the evaluation is 10 times faster).
        """
        mean = self.X_train[train].mean(axis=0)
        std = self.X_train[train].std(axis=0)
        X = (self.X_train - mean) / std
        return X[train], self.y_train[train], X[validation], self.y_train[validation]

    def classification_error(self, mask: np.ndarray) -> float:
        """Cross-validation error on the training set, with the selected features."""
        if not mask.any():
            return 1.0  # infeasible: a classifier needs at least one feature
        key = mask.tobytes()
        if key not in self._known_errors:
            fold_errors = [self._knn_error(mask, *fold) for fold in self.folds]
            self._known_errors[key] = float(np.mean(fold_errors))
        return self._known_errors[key]

    @staticmethod
    def _knn_error(mask, X_train, y_train, X_validation, y_validation) -> float:
        """Each validation sample gets the majority class (0 or 1) of its 5 neighbours."""
        distances = cdist(X_validation[:, mask], X_train[:, mask], "sqeuclidean")
        neighbours = np.argpartition(distances, N_NEIGHBORS, axis=1)[:, :N_NEIGHBORS]
        predictions = y_train[neighbours].mean(axis=1) > 0.5
        return float(np.mean(predictions != y_validation))

    def test_accuracy(self, mask: np.ndarray) -> float:
        """Final exam on data that the GA never saw (with scikit-learn's own KNN)."""
        model = make_pipeline(StandardScaler(), KNeighborsClassifier(N_NEIGHBORS))
        model.fit(self.X_train[:, mask], self.y_train)
        return float(model.score(self.X_test[:, mask], self.y_test))

    def describe(self, chromosome: Chromosome) -> str:
        chosen = np.flatnonzero(chromosome.genes)
        names = ", ".join(self.feature_names[i] for i in chosen)
        return f"{len(chosen)} of {self.n_features} features: {names}"
