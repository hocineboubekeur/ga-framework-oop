"""Tests of the engine, the stopping criteria, the variants and the extensions."""

import inspect

import numpy as np
import pytest

import ga_framework.core.engine as engine_module
from ga_framework import (
    AnyCriterion,
    GeneticAlgorithm,
    MaxEvaluationsCriterion,
    MaxGenerationsCriterion,
    StagnationCriterion,
    TargetFitnessCriterion,
    adaptive_ga,
    elitist_ga,
    hybrid_ga,
    simple_ga,
    steady_state_ga,
)
from ga_framework.chromosomes import BinaryChromosome, IntegerChromosome
from ga_framework.operators import (
    AdaptiveParameters,
    BitFlipMutation,
    ElitistReplacement,
    GaussianHillClimbing,
    GaussianMutation,
    GenerationalReplacement,
    IncompatibleOperatorError,
    OnePointCrossover,
    OrderCrossover,
    ParetoReplacement,
    RandomResettingMutation,
    RouletteWheelSelection,
    SimulatedBinaryCrossover,
    StochasticUniversalSampling,
    SwapMutation,
    TournamentSelection,
    TwoOptSearch,
    UniformCrossover,
)
from ga_framework.problems import (
    DynamicPenalty,
    PenalizedProblem,
    Problem,
    RosenbrockProblem,
    StaticPenalty,
    TSPProblem,
    ZDT1Problem,
)


class OneMax(Problem):
    """Count the ones. Smallest possible problem, useful to test the engine."""

    def __init__(self, length=20):
        super().__init__()
        self.length = length
        self.calls = 0

    def create_random_chromosome(self):
        return BinaryChromosome.random(self.length, self.rng)

    def evaluate(self, chromosome):
        self.calls += 1
        return float(chromosome.genes.sum())


def onemax_ga(**settings):
    defaults = dict(
        problem=OneMax(),
        crossover=OnePointCrossover(0.9),
        mutation=BitFlipMutation(0.05),
        population_size=30,
        max_generations=40,
        minimize=False,
        seed=0,
    )
    return GeneticAlgorithm(**{**defaults, **settings})


def rosenbrock_ga(**settings):
    defaults = dict(
        problem=RosenbrockProblem(),
        crossover=SimulatedBinaryCrossover(),
        mutation=GaussianMutation(0.2),
        population_size=40,
        max_generations=30,
        seed=0,
    )
    return GeneticAlgorithm(**{**defaults, **settings})


# ---------------------------------------------------------------------------
# Correct behaviour of the loop
# ---------------------------------------------------------------------------


def test_engine_maximizes_and_minimizes():
    assert onemax_ga(minimize=False).run().best_fitness == 20
    assert onemax_ga(minimize=True).run().best_fitness == 0


def test_usage_example_of_the_specification():
    """The exact call written in the specification must work."""
    ga = GeneticAlgorithm(
        problem=TSPProblem(TSPProblem.circle(10).distance_matrix),
        population_size=120,
        selection=TournamentSelection(tournament_size=3),
        crossover=OrderCrossover(probability=0.85),
        mutation=SwapMutation(probability=0.05),
        replacement=ElitistReplacement(elitism_rate=0.05),
        stopping_criterion=StagnationCriterion(patience=50, max_generations=500),
        minimize=True,
        seed=42,
    )
    result = ga.run()
    optimum = TSPProblem.circle(10).distance_matrix[0, 1] * 10
    assert result.best_fitness == pytest.approx(optimum)


def test_parameters_required_by_the_specification():
    required = {
        "population_size", "max_generations", "selection", "crossover", "mutation",
        "crossover_prob", "mutation_prob", "replacement", "elitism_rate",
        "stopping_criterion", "minimize", "random_seed",
    }  # fmt: skip
    assert required <= set(inspect.signature(GeneticAlgorithm).parameters)


def test_engine_probabilities_replace_those_of_the_operators():
    ga = onemax_ga(crossover_prob=0.3, mutation_prob=0.01, elitism_rate=0.2)
    assert (ga.crossover_prob, ga.mutation_prob) == (0.3, 0.01)
    assert ga.replacement.elitism_rate == 0.2
    ga = onemax_ga()
    assert (ga.crossover_prob, ga.mutation_prob) == (0.9, 0.05)


def test_elitism_with_generational_replacement_is_refused():
    with pytest.raises(ValueError):
        onemax_ga(replacement=GenerationalReplacement(), elitism_rate=0.1)


def test_engine_does_not_modify_the_replacement_of_the_user():
    replacement = ElitistReplacement(0.05)
    ga = onemax_ga(replacement=replacement, elitism_rate=0.5)
    assert (ga.replacement.elitism_rate, replacement.elitism_rate) == (0.5, 0.05)


def test_nan_fitness_is_refused_with_a_clear_message():
    class Broken(OneMax):
        def evaluate(self, chromosome):
            return float("nan")

    with pytest.raises(ValueError, match="Broken.evaluate returned NaN"):
        onemax_ga(problem=Broken()).run()


@pytest.mark.filterwarnings("error")
@pytest.mark.parametrize("impossible_ones", [4, 100], ids=["some", "all"])
@pytest.mark.parametrize("selection", [RouletteWheelSelection(), StochasticUniversalSampling()])
def test_infinite_fitness_is_supported(selection, impossible_ones):
    """Impossible solutions get inf. The statistics must stay readable."""

    class PartlyImpossible(OneMax):
        def evaluate(self, chromosome):
            ones = chromosome.genes.sum()
            return float("inf") if ones < impossible_ones else float(ones)

    ga = onemax_ga(
        problem=PartlyImpossible(), selection=selection, minimize=True,
        parameter_control=AdaptiveParameters(),
    )  # fmt: skip
    result = ga.run()
    if impossible_ones == 4:
        assert result.best_fitness == 4
        assert np.all(np.isfinite(result.curve("mean")))
    else:
        assert result.best_fitness == float("inf")


def test_same_seed_same_run():
    first, second = rosenbrock_ga(seed=7).run(), rosenbrock_ga(seed=7).run()
    assert np.array_equal(first.best_genes, second.best_genes)
    assert first.history == second.history


def test_running_twice_the_same_object_gives_the_same_result():
    ga = rosenbrock_ga(seed=7)
    assert ga.run().history == ga.run().history


def test_different_seeds_give_different_runs():
    assert rosenbrock_ga(seed=1).run().history != rosenbrock_ga(seed=2).run().history


def test_evaluations_are_counted_exactly():
    problem = OneMax()
    result = onemax_ga(problem=problem).run()
    assert problem.calls == result.evaluations


def test_unchanged_clones_are_not_evaluated_again():
    """No crossover and no mutation: only the initial population is evaluated."""
    problem = OneMax()
    onemax_ga(problem=problem, crossover_prob=0.0, mutation_prob=0.0).run()
    assert problem.calls == 30


def test_population_size_is_constant_even_when_odd():
    ga = onemax_ga(population_size=31)
    sizes = []
    original_replace = ga.replacement.replace

    def spy(parents, offspring):
        population = original_replace(parents, offspring)
        sizes.append(len(population))
        return population

    ga.replacement.replace = spy
    ga.run()
    assert set(sizes) == {31}


def test_history_is_complete():
    result = onemax_ga(max_generations=15).run()
    assert [stats.generation for stats in result.history] == list(range(16))
    assert result.generations == 15
    assert 0 <= result.generations_to_convergence() <= 15


def test_wrong_operator_fails_before_the_first_generation():
    with pytest.raises(IncompatibleOperatorError):
        onemax_ga(crossover=OrderCrossover()).run()


def test_engine_has_no_problem_specific_code():
    """Open/Closed: no concrete chromosome, problem or type test in engine.py."""
    code = inspect.getsource(engine_module)
    forbidden = ["isinstance", "TSP", "Rosenbrock", "Cipher", "FeatureSelection",
                 "BinaryChromosome", "RealChromosome", "PermutationChromosome"]  # fmt: skip
    assert not [word for word in forbidden if word in code]


# ---------------------------------------------------------------------------
# Stopping criteria
# ---------------------------------------------------------------------------


def test_max_generations():
    result = onemax_ga(max_generations=None, stopping_criterion=MaxGenerationsCriterion(12)).run()
    assert result.generations == 12


def test_zero_generations_means_initial_population_only():
    result = onemax_ga(max_generations=0).run()
    assert (result.generations, result.evaluations) == (0, 30)
    with pytest.raises(ValueError):
        onemax_ga(max_generations=-1)


def test_target_fitness():
    ga = onemax_ga(max_generations=500, stopping_criterion=TargetFitnessCriterion(18))
    result = ga.run()
    assert result.best_fitness >= 18
    assert result.generations < 500
    assert result.stop_reason == "TargetFitnessCriterion"


def test_stagnation():
    ga = onemax_ga(
        max_generations=None, stopping_criterion=StagnationCriterion(10), mutation_prob=0,
        crossover_prob=0,
    )  # fmt: skip
    assert ga.run().generations == 10


def test_max_evaluations():
    criterion = AnyCriterion(MaxEvaluationsCriterion(200), MaxGenerationsCriterion(1000))
    result = onemax_ga(max_generations=None, stopping_criterion=criterion).run()
    assert 200 <= result.evaluations <= 230


# ---------------------------------------------------------------------------
# The five variants
# ---------------------------------------------------------------------------


def variant_examples():
    parts = lambda: (RosenbrockProblem(), SimulatedBinaryCrossover(), GaussianMutation(0.2))  # noqa: E731
    common = dict(population_size=40, max_generations=40, seed=3)
    return {
        "simple": simple_ga(*parts(), **common),
        "elitist": elitist_ga(*parts(), **common),
        "steady_state": steady_state_ga(*parts(), **{**common, "max_generations": 600}),
        "adaptive": adaptive_ga(*parts(), **common),
        "hybrid": hybrid_ga(*parts(), local_search=GaussianHillClimbing(1, 20), **common),
    }


@pytest.mark.parametrize("name", variant_examples())
def test_every_variant_uses_the_same_engine_and_improves(name):
    ga = variant_examples()[name]
    assert type(ga) is GeneticAlgorithm  # same class, not a subclass
    result = ga.run()
    assert result.best_fitness < result.history[0].best


@pytest.mark.parametrize("name", ["elitist", "steady_state", "adaptive", "hybrid"])
def test_elitist_variants_never_lose_the_best(name):
    best = variant_examples()[name].run().curve("best")
    assert np.all(np.diff(best) <= 0)


def test_simple_ga_can_lose_the_best():
    best = variant_examples()["simple"].run().curve("best")
    assert np.any(np.diff(best) > 0)


def test_adaptive_ga_changes_its_probabilities():
    result = variant_examples()["adaptive"].run()
    assert len(set(result.curve("mutation_prob"))) > 5
    assert len(set(variant_examples()["elitist"].run().curve("mutation_prob"))) == 1


def test_hybrid_ga_counts_the_local_search_evaluations():
    class CountingRosenbrock(RosenbrockProblem):
        calls = 0

        def evaluate(self, chromosome):
            self.calls += 1
            return super().evaluate(chromosome)

    problem = CountingRosenbrock()
    result = rosenbrock_ga(problem=problem, local_search=GaussianHillClimbing(2, 10)).run()
    assert problem.calls == result.evaluations


def test_two_opt_solves_the_circle():
    problem = TSPProblem.circle(12)
    result = hybrid_ga(
        problem, OrderCrossover(), SwapMutation(0.2), TwoOptSearch(2, 30),
        population_size=40, max_generations=60, seed=0,
    ).run()  # fmt: skip
    assert result.best_fitness == pytest.approx(12 * problem.distance_matrix[0, 1])


# ---------------------------------------------------------------------------
# Extensions: penalties, integer problems, NSGA-II
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("penalty", [StaticPenalty(5.0), DynamicPenalty(0.5, growth=0.5)])
def test_penalty_gives_a_feasible_solution(penalty):
    """OneMax with at most 8 ones: the best feasible value is 8."""
    problem = PenalizedProblem(
        OneMax(), [lambda c: c.genes.sum() - 8], penalty, minimize=False
    )
    result = onemax_ga(problem=problem).run()
    assert problem.is_feasible(result.best_individual.chromosome)
    assert result.best_fitness == 8


def test_integer_problem():
    class CloseToTarget(Problem):
        target = np.array([3, 1, 5, 2, 4])

        def create_random_chromosome(self):
            return IntegerChromosome.random([0] * 5, [9] * 5, self.rng)

        def evaluate(self, chromosome):
            return float(np.abs(chromosome.genes - self.target).sum())

    result = GeneticAlgorithm(
        CloseToTarget(), UniformCrossover(), RandomResettingMutation(0.1), seed=0
    ).run()
    assert result.best_genes.tolist() == [3, 1, 5, 2, 4]


def test_nsga2_finds_the_zdt1_front_without_changing_the_engine():
    problem = ZDT1Problem(dimension=5)
    replacement = ParetoReplacement(problem)
    ga = GeneticAlgorithm(
        problem, SimulatedBinaryCrossover(), GaussianMutation(0.2, sigma=0.05),
        population_size=60, max_generations=150, replacement=replacement,
        selection=TournamentSelection(2), seed=0,
    )  # fmt: skip
    ga.run()
    front = np.array(
        [problem.evaluate_objectives(ind.chromosome) for ind in replacement.pareto_front]
    )
    distance_to_true_front = np.abs(front[:, 1] - (1 - np.sqrt(front[:, 0])))
    assert distance_to_true_front.mean() < 0.05
    assert np.ptp(front[:, 0]) > 0.8  # the whole front is covered
