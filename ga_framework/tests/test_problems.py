"""Tests of the problems: known optimum, correct formulas."""

import numpy as np
import pytest
from scipy import signal
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ga_framework.chromosomes import BinaryChromosome, PermutationChromosome, RealChromosome
from ga_framework.problems import (
    BinaryRosenbrockProblem,
    FeatureSelectionProblem,
    LanguageModel,
    RosenbrockProblem,
    SubstitutionCipherProblem,
    SystemIdentificationProblem,
    TSPProblem,
)
from ga_framework.problems.substitution_cipher import apply_key, random_key
from ga_framework.problems.system_id import step_response


def test_rosenbrock_formula():
    problem = RosenbrockProblem()
    value = lambda x, y: problem.evaluate(RealChromosome([x, y], problem.lower, problem.upper))  # noqa: E731
    assert value(1, 1) == 0
    assert value(0, 0) == 1
    assert value(2, 3) == (1 - 2) ** 2 + 100 * (3 - 4) ** 2


def test_binary_rosenbrock_decoding():
    problem = BinaryRosenbrockProblem(bits=8)
    assert problem.decode(BinaryChromosome([0] * 16)).tolist() == [-5, -5]
    assert problem.decode(BinaryChromosome([1] * 16)).tolist() == [5, 5]


def test_tsp_counts_the_return_to_the_first_city():
    distances = np.array([[0, 1, 5], [1, 0, 2], [5, 2, 0]])
    assert TSPProblem(distances).evaluate(PermutationChromosome([0, 1, 2])) == 1 + 2 + 5


@pytest.mark.parametrize("zeta", [0.1, 0.5, 1.0, 1.8])
def test_step_response_matches_scipy(zeta):
    gain, omega = 4.0, 2.0
    time = np.linspace(0, 10, 200)
    system = signal.TransferFunction([gain], [1, 2 * zeta * omega, omega**2])
    _, expected = signal.step(system, T=time)
    assert np.allclose(step_response(np.array([gain, zeta, omega]), time), expected, atol=1e-4)


def test_system_identification_error_is_zero_for_the_true_parameters():
    problem = SystemIdentificationProblem.simulated((4.0, 0.3, 2.0))
    truth = RealChromosome([4.0, 0.3, 2.0], problem.lower, problem.upper)
    assert problem.evaluate(truth) == pytest.approx(0)


def test_feature_selection():
    problem = FeatureSelectionProblem.breast_cancer(n_noise_features=5)
    everything = BinaryChromosome(np.ones(35, dtype=int))
    nothing = BinaryChromosome(np.zeros(35, dtype=int))
    assert problem.evaluate(nothing) == 1.0
    error = problem.classification_error(everything.genes.astype(bool))
    assert problem.evaluate(everything) == pytest.approx(error + 0.05)
    assert problem.test_accuracy(everything.genes.astype(bool)) > 0.9


def test_fast_knn_error_equals_scikit_learn():
    """Our cross-validation gives exactly the score of the standard tools."""
    problem = FeatureSelectionProblem.breast_cancer(n_noise_features=10)
    model = make_pipeline(StandardScaler(), KNeighborsClassifier(5))
    folds = StratifiedKFold(5, shuffle=True, random_state=0)
    rng = np.random.default_rng(0)
    for _ in range(5):
        mask = rng.random(40) < 0.5
        scores = cross_val_score(model, problem.X_train[:, mask], problem.y_train, cv=folds)
        assert problem.classification_error(mask) == pytest.approx(1 - scores.mean())


PLAINTEXT = "It was the best of times, it was the worst of times, it was the age of wisdom."


def test_cipher_key_and_its_inverse():
    key = random_key(0)
    assert apply_key(apply_key(PLAINTEXT, key), np.argsort(key)) == PLAINTEXT.upper()


def test_cipher_true_key_beats_random_keys():
    key = random_key(0)
    problem = SubstitutionCipherProblem(apply_key(PLAINTEXT, key), LanguageModel.english())
    truth = PermutationChromosome(np.argsort(key))
    assert problem.accuracy(truth, PLAINTEXT) == 1.0
    problem.set_rng(np.random.default_rng(0))
    random_scores = [problem.evaluate(problem.create_random_chromosome()) for _ in range(200)]
    assert problem.evaluate(truth) > max(random_scores)


def test_cipher_fast_evaluation_equals_the_slow_definition():
    """The n-gram counting trick must give the same value as reading the text."""
    model = LanguageModel.english()
    problem = SubstitutionCipherProblem("HELLOWORLD", model, weights=(0, 0, 1))
    letters = [ord(c) - 65 for c in "HELLOWORLD"]
    slow = np.mean([model.trigram_log[tuple(letters[i : i + 3])] for i in range(8)])
    assert problem.evaluate(PermutationChromosome(np.arange(26))) == pytest.approx(slow)
