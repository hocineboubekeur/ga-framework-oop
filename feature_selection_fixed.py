"""Domain C1: Machine Learning Feature Selection with Cross-Validation & Sparsity Penalty.

============================================================================
REFERENCE STUDY HEADER
----------------------------------------------------------------------------
OWNER               : Bachouche Rymene (Demo Benchmarks Lead — D5)
ROLE IN FRAMEWORK   : Binary feature-subset optimization on scikit-learn's
                      Breast Cancer dataset (30 features), balancing CV error
                      rate against subset sparsity via `lam`.
PREREQUISITES       :
  - `StratifiedKFold` (preserves class balance across folds)
  - Per-fold `StandardScaler` (`fit_transform` on train ONLY -> no leakage!)
  - `LogisticRegression` / `KNeighborsClassifier` API (`fit`, `score`)
  - Memoization with `ndarray.tobytes()` as a dict key
  - Static penalty hook for empty feature subsets (all-zero bitstring)
REBUILD TIPS        : Never fit `StandardScaler` on the entire dataset before
                      splitting — examiners explicitly look for data leakage.
                      Keep `_accuracy_cache` to avoid refitting identical masks.
============================================================================
"""

from __future__ import annotations

from typing import Literal
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

from ga_framework.chromosomes.base import Chromosome
from ga_framework.chromosomes.binary import BinaryChromosome
from ga_framework.problems.base import Problem


class FeatureSelectionProblem(Problem):
    """Binary feature selection minimizing J(X) = E_classification(X) + lam * (sum(x_i) / n)."""

    def __init__(
        self,
        X: np.ndarray | None = None,
        y: np.ndarray | None = None,
        lam: float = 0.05,
        cv_folds: int = 5,
        classifier: Literal["logreg", "knn"] = "logreg",
        random_state: int = 42,
        feature_names: list[str] | None = None,
    ) -> None:
        super().__init__(minimize=True, penalty_mode="static", penalty_weight=10.0)

        if (X is None) != (y is None):
            raise ValueError("X and y must either both be provided or both be omitted.")

        if X is None:
            data = load_breast_cancer()
            X = np.asarray(data.data, dtype=np.float64)
            y = np.asarray(data.target, dtype=np.int64)
            self.feature_names: list[str] = list(data.feature_names)
        else:
            X = np.asarray(X, dtype=np.float64)
            raw_y = np.asarray(y)
            if raw_y.ndim != 1:
                raise ValueError("y must be a one-dimensional array.")
            if np.issubdtype(raw_y.dtype, np.number):
                if not np.all(np.isfinite(raw_y)) or not np.all(raw_y == np.floor(raw_y)):
                    raise ValueError("y must contain finite integer class labels.")
            y = raw_y.astype(np.int64)
            if feature_names is not None and len(feature_names) != (X.shape[1] if X.ndim == 2 else -1):
                raise ValueError("feature_names must contain one name per feature.")
            self.feature_names = list(feature_names) if feature_names is not None else (
                [f"f{i}" for i in range(X.shape[1])] if X.ndim == 2 else []
            )

        if X.ndim != 2 or X.shape[0] == 0 or X.shape[1] == 0:
            raise ValueError("X must be a non-empty two-dimensional feature matrix.")
        if y.ndim != 1 or y.shape[0] != X.shape[0]:
            raise ValueError("y must be one-dimensional and have one label per row of X.")
        if not np.all(np.isfinite(X)):
            raise ValueError("X must contain only finite feature values.")

        if isinstance(cv_folds, (bool, np.bool_)) or not isinstance(cv_folds, (int, np.integer)):
            raise TypeError("cv_folds must be an integer.")
        if cv_folds < 2:
            raise ValueError("cv_folds must be at least 2.")
        if isinstance(random_state, (bool, np.bool_)) or not isinstance(random_state, (int, np.integer)):
            raise TypeError("random_state must be an integer.")
        if random_state < 0:
            raise ValueError("random_state must be non-negative.")
        if not np.isfinite(lam) or lam < 0:
            raise ValueError("lam must be finite and non-negative.")
        if classifier not in ("logreg", "knn"):
            raise ValueError("classifier must be 'logreg' or 'knn'.")

        class_counts = np.unique(y, return_counts=True)[1]
        if class_counts.size < 2:
            raise ValueError("y must contain at least two distinct classes.")
        if int(class_counts.min()) < cv_folds:
            raise ValueError("Each class must contain at least cv_folds samples.")
        if classifier == "knn":
            smallest_train_fold = X.shape[0] - int(np.ceil(X.shape[0] / cv_folds))
            if smallest_train_fold < 5:
                raise ValueError("KNN with 5 neighbors requires at least 5 training samples per fold.")

        self.X = X
        self.y = y
        self.n_features = int(X.shape[1])
        self.lam = float(lam)
        self.cv_folds = int(cv_folds)
        self.classifier = classifier
        self.random_state = int(random_state)

        # Precompute stratified CV splits with per-fold standardization to eliminate data leakage
        # TRAP: Fitting StandardScaler BEFORE splitting leaks validation mean/std
        # into training and inflates accuracy artificially.
        skf = StratifiedKFold(
            n_splits=self.cv_folds, shuffle=True, random_state=self.random_state
        )
        self._folds: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
        for train_idx, val_idx in skf.split(self.X, self.y):
            scaler = StandardScaler()
            X_tr = scaler.fit_transform(self.X[train_idx])
            X_va = scaler.transform(self.X[val_idx])
            self._folds.append((X_tr, self.y[train_idx], X_va, self.y[val_idx]))
        # WHY: GA revisits good masks frequently across generations; caching
        # raw bitmask bytes -> CV accuracy speeds up multi-seed runs dramatically.
        self._accuracy_cache: dict[bytes, float] = {}

    def _make_model(self):
        if self.classifier == "knn":
            return KNeighborsClassifier(n_neighbors=5, algorithm="brute")
        return LogisticRegression(max_iter=300, solver="lbfgs", random_state=self.random_state)

    def create_random_chromosome(
        self, rng: np.random.Generator | None = None
    ) -> BinaryChromosome:
        rng = rng or np.random.default_rng()
        genes = rng.integers(0, 2, size=self.n_features, dtype=np.int8)
        if np.sum(genes) == 0:
            genes[int(rng.integers(0, self.n_features))] = 1
        return BinaryChromosome(genes)

    def constraint_violation(self, chromosome: Chromosome) -> float:
        if not isinstance(chromosome, BinaryChromosome) or len(chromosome) != self.n_features:
            raise TypeError(f"FeatureSelectionProblem requires a {self.n_features}-bit BinaryChromosome.")
        # OOP / CONSTRAINT: Returning 1.0 here triggers the base class's
        # `penalty()` (weight 10.0), pushing all-zero masks far behind valid ones.
        return 1.0 if int(np.sum(chromosome.genes)) == 0 else 0.0

    def _cv_accuracy(self, selected_mask: np.ndarray) -> float:
        key = selected_mask.tobytes()
        cached = self._accuracy_cache.get(key)
        if cached is not None:
            return cached
        cols = np.flatnonzero(selected_mask)
        if cols.size == 0:
            return 0.0
        scores: list[float] = []
        for X_tr, y_tr, X_va, y_va in self._folds:
            model = self._make_model()
            model.fit(X_tr[:, cols], y_tr)
            scores.append(float(model.score(X_va[:, cols], y_va)))
        acc = float(np.mean(scores))
        self._accuracy_cache[key] = acc
        return acc

    def evaluate(self, chromosome: Chromosome) -> float:
        if not isinstance(chromosome, BinaryChromosome) or len(chromosome) != self.n_features:
            raise TypeError(
                f"FeatureSelectionProblem expects a {self.n_features}-bit BinaryChromosome."
            )
        selected_count = int(np.sum(chromosome.genes))
        if selected_count == 0:
            return 1.0
        # MATH: Objective J(mask) = (1 - CV_accuracy) + lam * (|mask| / n_features).
        # Increasing `lam` rewards smaller subsets at the cost of higher error.
        acc = self._cv_accuracy(chromosome.genes.astype(bool))
        error_rate = 1.0 - acc
        sparsity = selected_count / self.n_features
        return float(error_rate + self.lam * sparsity)

    def evaluate_mask_metrics(self, chromosome: BinaryChromosome) -> dict[str, float]:
        """Return detailed classification accuracy and feature reduction metrics."""
        if not isinstance(chromosome, BinaryChromosome) or len(chromosome) != self.n_features:
            raise TypeError(f"FeatureSelectionProblem expects a {self.n_features}-bit BinaryChromosome.")
        mask = chromosome.genes.astype(bool)
        selected = int(np.sum(mask))
        acc = self._cv_accuracy(mask)
        err = 1.0 - acc
        return {
            "cv_accuracy": acc,
            "error_rate": err,
            "num_selected": float(selected),
            "total_features": float(self.n_features),
            "feature_reduction_pct": 100.0 * (1.0 - selected / self.n_features),
            "objective": err + self.lam * (selected / self.n_features),
        }

    def baseline_all_features(self) -> dict[str, float]:
        """Evaluate baseline classifier trained on all features."""
        all_ones = BinaryChromosome(np.ones(self.n_features, dtype=np.int8))
        return self.evaluate_mask_metrics(all_ones)
