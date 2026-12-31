"""Tests of selection, crossover, mutation and replacement."""

import numpy as np
import pytest

from ga_framework.chromosomes import (
    BinaryChromosome,
    IntegerChromosome,
    PermutationChromosome,
    RealChromosome,
)
from ga_framework.core.individual import Individual
from ga_framework.core.population import Population
from ga_framework.operators import (
    AdaptiveParameters,
    ArithmeticCrossover,
    BitFlipMutation,
    BlendCrossover,
    ElitistReplacement,
    GaussianMutation,
    GenerationalReplacement,
    IncompatibleOperatorError,
    InsertionMutation,
    OnePointCrossover,
    OrderCrossover,
    PartiallyMappedCrossover,
    PolynomialMutation,
    RandomResettingMutation,
    RankSelection,
    RouletteWheelSelection,
    SimulatedBinaryCrossover,
    SteadyStateReplacement,
    StochasticUniversalSampling,
    SwapMutation,
    TournamentSelection,
    TwoPointCrossover,
    UniformCrossover,
    UniformMutation,
)

LOW, HIGH = np.full(6, -5.0), np.full(6, 5.0)

# One random-chromosome factory per representation.
FACTORIES = {
    "binary": lambda rng: BinaryChromosome.random(8, rng),
    "integer": lambda rng: IntegerChromosome.random([0] * 8, [9] * 8, rng),
    "real": lambda rng: RealChromosome.random(LOW, HIGH, rng),
    "permutation": lambda rng: PermutationChromosome.random(9, rng),
}


def population_with_fitness(values, minimize):
    """Population whose individuals only differ by their fitness."""
    individuals = []
    for value in values:
        individual = Individual(BinaryChromosome([0, 1]))
        individual.fitness = value
        individuals.append(individual)
    return Population(individuals, minimize)


def seeded(operator, seed=0):
    operator.set_rng(np.random.default_rng(seed))
    return operator


def selection_frequencies(operator, population, count=20000):
    selected = [ind.fitness for ind in seeded(operator).select(population, count)]
    return {ind.fitness: selected.count(ind.fitness) / count for ind in population}


# ---------------------------------------------------------------------------
# Selection
# ---------------------------------------------------------------------------

ALL_SELECTIONS = [
    RouletteWheelSelection(),
    StochasticUniversalSampling(),
    RankSelection(),
    TournamentSelection(3),
]


@pytest.mark.parametrize("operator", ALL_SELECTIONS, ids=lambda o: type(o).__name__)
@pytest.mark.parametrize("minimize", [True, False])
def test_selection_prefers_the_best(operator, minimize):
    population = population_with_fitness([1.0, 2.0, 3.0, 4.0], minimize)
    frequencies = selection_frequencies(operator, population)
    best, worst = (1.0, 4.0) if minimize else (4.0, 1.0)
    assert frequencies[best] > frequencies[worst]


def test_roulette_probability_is_f_over_sum():
    population = population_with_fitness([5.0, 10.0, 20.0, 25.0, 40.0], minimize=False)
    frequencies = selection_frequencies(RouletteWheelSelection(), population)
    for fitness, frequency in frequencies.items():
        assert frequency == pytest.approx(fitness / 100, abs=0.015)


def test_sus_has_no_sampling_error():
    """10 pointers on slices of 10, 20, 30, 40 % -> always 1, 2, 3 and 4 copies."""
    population = population_with_fitness([10.0, 20.0, 30.0, 40.0], minimize=False)
    for seed in range(20):
        selected = seeded(StochasticUniversalSampling(), seed).select(population, 10)
        counts = [sum(ind.fitness == f for ind in selected) for f in (10, 20, 30, 40)]
        assert counts == [1, 2, 3, 4]


def test_rank_selection_ignores_the_super_individual():
    """Figure 2: the probabilities are 5/15, 4/15, 3/15, 2/15, 1/15."""
    population = population_with_fitness([1.0, 2.0, 3.0, 4.0, 1e6], minimize=False)
    frequencies = selection_frequencies(RankSelection(), population)
    for rank, fitness in enumerate([1.0, 2.0, 3.0, 4.0, 1e6], start=1):
        assert frequencies[fitness] == pytest.approx(rank / 15, abs=0.015)


def test_bigger_tournament_means_more_pressure():
    population = population_with_fitness([float(i) for i in range(20)], minimize=True)
    means = []
    for size in (1, 2, 5, 10):
        selected = seeded(TournamentSelection(size)).select(population, 5000)
        means.append(np.mean([ind.fitness for ind in selected]))
    assert means == sorted(means, reverse=True)


@pytest.mark.parametrize("operator", ALL_SELECTIONS, ids=lambda o: type(o).__name__)
def test_selection_works_when_everybody_is_equal(operator):
    population = population_with_fitness([7.0] * 5, minimize=True)
    assert len(seeded(operator).select(population, 6)) == 6


@pytest.mark.parametrize("operator", ALL_SELECTIONS, ids=lambda o: type(o).__name__)
def test_selection_accepts_infinite_fitness(operator):
    """inf = impossible solution. Roulette and SUS must never select it here."""
    population = population_with_fitness([1.0, 2.0, 3.0, float("inf")], minimize=True)
    selected = [ind.fitness for ind in seeded(operator).select(population, 1000)]
    assert selected.count(1.0) > selected.count(float("inf"))
    if isinstance(operator, (RouletteWheelSelection, StochasticUniversalSampling)):
        assert float("inf") not in selected


# ---------------------------------------------------------------------------
# Crossover
# ---------------------------------------------------------------------------

ALL_CROSSOVERS = [
    ("binary", OnePointCrossover()),
    ("binary", TwoPointCrossover()),
    ("binary", UniformCrossover()),
    ("integer", OnePointCrossover()),
    ("integer", UniformCrossover()),
    ("real", ArithmeticCrossover()),
    ("real", BlendCrossover()),
    ("real", SimulatedBinaryCrossover(eta=2)),
    ("permutation", OrderCrossover()),
    ("permutation", PartiallyMappedCrossover()),
]


def pair_id(value):
    return value if isinstance(value, str) else type(value).__name__


@pytest.mark.parametrize("kind, operator", ALL_CROSSOVERS, ids=pair_id)
def test_crossover_children_are_valid_and_parents_untouched(kind, operator):
    rng = np.random.default_rng(1)
    operator.set_rng(rng)
    for _ in range(300):
        parent1, parent2 = FACTORIES[kind](rng), FACTORIES[kind](rng)
        before = parent1.genes.copy(), parent2.genes.copy()
        for child in operator.crossover(parent1, parent2):
            assert child.is_valid()
            assert child.genes is not parent1.genes and child.genes is not parent2.genes
        assert np.array_equal(parent1.genes, before[0])
        assert np.array_equal(parent2.genes, before[1])


@pytest.mark.parametrize("kind, operator", ALL_CROSSOVERS, ids=pair_id)
def test_identical_parents_do_not_need_a_new_evaluation(kind, operator):
    """Step 6 of the pipeline: an unchanged clone keeps its fitness."""
    rng = np.random.default_rng(2)
    operator.set_rng(rng)
    parent = FACTORIES[kind](rng)
    if kind == "real":  # exact values, to avoid rounding errors
        parent = parent.with_genes(np.zeros(6))
    parent.fitness = 3.0
    for child in operator.crossover(parent, parent.copy()):
        assert child.fitness == 3.0


def test_one_point_example_of_figure_3():
    """101100 + 010011 with a cut at index 3 -> 101011."""

    class FixedCut:
        def integers(self, low, high):
            return 3

    operator = OnePointCrossover()
    operator.set_rng(FixedCut())
    child1, child2 = operator.crossover(
        BinaryChromosome([1, 0, 1, 1, 0, 0]), BinaryChromosome([0, 1, 0, 0, 1, 1])
    )
    assert child1.genes.tolist() == [1, 0, 1, 0, 1, 1]
    assert child2.genes.tolist() == [0, 1, 0, 1, 0, 0]


def test_order_crossover_example_of_figure_3():
    child = OrderCrossover.make_child([1, 2, 3, 4, 5, 6, 7], [4, 7, 1, 6, 2, 3, 5], 2, 5)
    assert child == [7, 1, 3, 4, 5, 6, 2]


def test_pmx_example_of_the_docstring():
    child = PartiallyMappedCrossover.make_child(
        [1, 2, 3, 4, 5, 6, 7], [4, 7, 1, 6, 2, 3, 5], 2, 5
    )
    assert child == [6, 7, 3, 4, 5, 1, 2]


def test_one_point_crossover_corrupts_permutations():
    """Question Q2.3: this is why OX and PMX exist."""
    a, b = np.array([0, 1, 2, 3, 4]), np.array([4, 3, 2, 1, 0])
    naive_child = np.concatenate([a[:2], b[2:]])
    assert naive_child.tolist() == [0, 1, 2, 1, 0]  # 0 and 1 twice, 3 and 4 lost
    with pytest.raises(ValueError):
        PermutationChromosome(naive_child)


def test_arithmetic_children_stay_between_the_parents():
    rng = np.random.default_rng(3)
    operator = seeded(ArithmeticCrossover())
    for _ in range(100):
        p1, p2 = FACTORIES["real"](rng), FACTORIES["real"](rng)
        low, high = np.minimum(p1.genes, p2.genes), np.maximum(p1.genes, p2.genes)
        for child in operator.crossover(p1, p2):
            assert np.all(child.genes >= low - 1e-12) and np.all(child.genes <= high + 1e-12)


def test_sbx_keeps_the_mean_of_the_parents():
    wide = np.full(3, -1e6), np.full(3, 1e6)  # so wide that nothing is clipped
    p1, p2 = RealChromosome([1, 2, 3], *wide), RealChromosome([4, 0, 9], *wide)
    operator = seeded(SimulatedBinaryCrossover(eta=5))
    for _ in range(50):
        c1, c2 = operator.crossover(p1, p2)
        assert np.allclose(c1.genes + c2.genes, p1.genes + p2.genes)


def test_large_eta_keeps_sbx_children_close_to_the_parents():
    p1, p2 = RealChromosome([-1] * 6, LOW, HIGH), RealChromosome([1] * 6, LOW, HIGH)
    gaps = []
    for eta in (1, 30):
        operator = seeded(SimulatedBinaryCrossover(eta=eta))
        children = [operator.crossover(p1, p2)[0].genes for _ in range(500)]
        gaps.append(np.mean(np.abs(np.abs(children) - 1)))
    assert gaps[1] < gaps[0]


# ---------------------------------------------------------------------------
# Mutation
# ---------------------------------------------------------------------------

ALL_MUTATIONS = [
    ("binary", BitFlipMutation()),
    ("real", GaussianMutation(sigma=0.5)),
    ("real", UniformMutation()),
    ("real", PolynomialMutation(eta=1)),
    ("integer", RandomResettingMutation()),
    ("permutation", SwapMutation()),
    ("permutation", InsertionMutation()),
]


@pytest.mark.parametrize("kind, operator", ALL_MUTATIONS, ids=pair_id)
def test_mutation_keeps_validity_and_manages_the_dirty_flag(kind, operator):
    rng = np.random.default_rng(4)
    operator.set_rng(rng)
    for _ in range(300):
        chromosome = FACTORIES[kind](rng)
        chromosome.fitness = 1.0
        before = chromosome.genes.copy()
        changed = operator.mutate(chromosome, probability=0.5)
        assert chromosome.is_valid()
        assert changed == (not np.array_equal(before, chromosome.genes))
        assert (chromosome.fitness is None) == changed


@pytest.mark.parametrize("kind, operator", ALL_MUTATIONS, ids=pair_id)
def test_zero_probability_changes_nothing(kind, operator):
    rng = np.random.default_rng(5)
    operator.set_rng(rng)
    chromosome = FACTORIES[kind](rng)
    chromosome.fitness = 1.0
    assert operator.mutate(chromosome, probability=0.0) is False
    assert chromosome.fitness == 1.0


def test_bit_flip_with_probability_one_inverts_everything():
    chromosome = BinaryChromosome([1, 0, 1, 1])
    seeded(BitFlipMutation()).mutate(chromosome, probability=1.0)
    assert chromosome.genes.tolist() == [0, 1, 0, 0]


def test_operators_accept_a_single_gene():
    one_bit, one_city = BinaryChromosome([1]), PermutationChromosome([0])
    children = seeded(OnePointCrossover()).crossover(one_bit, BinaryChromosome([0]))
    assert [child.genes.tolist() for child in children] == [[1], [0]]
    assert seeded(SwapMutation()).mutate(one_city, probability=1.0) is False
    assert seeded(InsertionMutation()).mutate(one_city, probability=1.0) is False


def test_swap_changes_exactly_two_positions():
    chromosome = PermutationChromosome([3, 1, 0, 2, 4])
    before = chromosome.genes.copy()
    seeded(SwapMutation()).mutate(chromosome, probability=1.0)
    assert np.sum(chromosome.genes != before) == 2


def test_insertion_moves_one_value_and_keeps_the_order_of_the_others():
    chromosome = PermutationChromosome(np.arange(8))
    seeded(InsertionMutation()).mutate(chromosome, probability=1.0)
    genes = chromosome.genes.tolist()
    # Removing ONE value must give back an increasing sequence.
    assert any(
        [v for v in genes if v != moved] == [v for v in range(8) if v != moved]
        for moved in range(8)
    )


# ---------------------------------------------------------------------------
# Compatibility (question Q3.7)
# ---------------------------------------------------------------------------


def test_incompatible_operator_is_refused_with_a_clear_message():
    with pytest.raises(IncompatibleOperatorError, match="OnePointCrossover cannot be used"):
        OnePointCrossover().check_compatibility(PermutationChromosome([0, 1, 2]))


def test_probability_must_be_between_0_and_1():
    with pytest.raises(ValueError):
        SwapMutation(probability=1.5)


# ---------------------------------------------------------------------------
# Replacement
# ---------------------------------------------------------------------------


def fitness_list(population):
    return sorted(ind.fitness for ind in population)


def test_generational_replacement_keeps_only_the_offspring():
    parents = population_with_fitness([1, 2, 3, 4], True)
    offspring = population_with_fitness([5, 6, 7, 8], True)
    assert fitness_list(GenerationalReplacement().replace(parents, offspring)) == [5, 6, 7, 8]


def test_elitist_replacement_keeps_best_parents_and_best_offspring():
    parents = population_with_fitness([1, 2, 3, 4], True)
    offspring = population_with_fitness([5, 6, 7, 8], True)
    survivors = ElitistReplacement(elitism_rate=0.25).replace(parents, offspring)
    assert fitness_list(survivors) == [1, 5, 6, 7]


def test_elites_are_clones():
    parents = population_with_fitness([1, 2, 3, 4], True)
    offspring = population_with_fitness([5, 6, 7, 8], True)
    elite = ElitistReplacement(0.25).replace(parents, offspring).get_best()
    elite.chromosome.genes[0] = 1
    assert parents.get_best().chromosome.genes[0] == 0


def test_steady_state_replaces_only_the_k_worst():
    parents = population_with_fitness([1, 2, 3, 4], minimize=False)
    operator = SteadyStateReplacement(k=2)
    assert operator.offspring_count(4) == 2
    offspring = population_with_fitness([10, 0], minimize=False)
    assert fitness_list(operator.replace(parents, offspring)) == [0, 3, 4, 10]


# ---------------------------------------------------------------------------
# Adaptive control (variant 4)
# ---------------------------------------------------------------------------


def test_adaptive_control_raises_pm_when_the_variance_drops():
    control = AdaptiveParameters(pc_min=0.6, pc_max=0.9, pm_min=0.1, pm_max=0.4)
    pc, pm = control.probabilities(population_with_fitness([0, 10], True))
    assert (pc, pm) == pytest.approx((0.9, 0.1))
    pc, pm = control.probabilities(population_with_fitness([5, 5], True))
    assert (pc, pm) == pytest.approx((0.6, 0.4))
