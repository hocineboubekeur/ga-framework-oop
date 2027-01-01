"""Tests of the four representations: validity, repair, independent copies."""

import numpy as np
import pytest

from ga_framework.chromosomes import (
    BinaryChromosome,
    Chromosome,
    IntegerChromosome,
    PermutationChromosome,
    RealChromosome,
)

LOW, HIGH = np.array([-1.0, 0.0, 2.0]), np.array([1.0, 5.0, 3.0])


def make_examples():
    """One valid chromosome of each type."""
    return [
        BinaryChromosome([1, 0, 1, 1]),
        RealChromosome([0.5, 2.0, 2.5], LOW, HIGH),
        IntegerChromosome([3, 1, 5], [0, 0, 0], [5, 5, 5]),
        PermutationChromosome([3, 1, 0, 2]),
    ]


def example_id(chromosome):
    return type(chromosome).__name__


def test_abstract_chromosome_cannot_be_created():
    with pytest.raises(TypeError):
        Chromosome(np.array([1, 2]))


@pytest.mark.parametrize("chromosome", make_examples(), ids=example_id)
def test_copy_is_independent(chromosome):
    """The memory trap: changing the copy must not change the original."""
    chromosome.fitness = 12.5
    original_genes = chromosome.genes.copy()
    clone = chromosome.copy()
    assert type(clone) is type(chromosome)
    assert clone.fitness == 12.5
    clone.genes[0] = 0 if clone.genes[0] else 1
    assert np.array_equal(chromosome.genes, original_genes)


@pytest.mark.parametrize(
    "create, genes",
    [
        (BinaryChromosome, np.array([1, 0, 1], dtype=np.int8)),
        (lambda g: RealChromosome(g, LOW, HIGH), np.array([0.5, 2.0, 2.5])),
        (lambda g: IntegerChromosome(g, [0, 0, 0], [5, 5, 5]), np.array([3, 1, 5])),
        (PermutationChromosome, np.array([2, 0, 1])),
    ],
    ids=["binary", "real", "integer", "permutation"],
)
def test_changing_the_input_array_does_not_change_the_chromosome(create, genes):
    """No aliasing: the chromosome owns its genes, with the constructor and with_genes."""
    expected = genes.tolist()
    chromosome = create(genes)
    child = chromosome.with_genes(genes)
    genes[:] = genes[::-1].copy()
    genes[0] = 0
    assert chromosome.genes.tolist() == expected
    assert child.genes.tolist() == expected


def test_changing_the_input_bounds_does_not_change_the_chromosome():
    lower, upper = np.zeros(2), np.full(2, 9.0)
    chromosome = RealChromosome([1.0, 2.0], lower, upper)
    lower[0] = 5.0
    assert chromosome.is_valid()


def test_distance_with_a_constant_gene_is_not_nan():
    """lower == upper for the first gene: no division by zero."""
    a = RealChromosome([1.0, 2.0], [1.0, 0.0], [1.0, 10.0])
    b = RealChromosome([1.0, 7.0], [1.0, 0.0], [1.0, 10.0])
    assert a.distance_to(b) == pytest.approx(0.25)  # mean of 0 and 0.5


@pytest.mark.parametrize("chromosome", make_examples(), ids=example_id)
def test_with_genes_resets_the_fitness(chromosome):
    chromosome.fitness = 12.5
    assert chromosome.with_genes(chromosome.genes.copy()).fitness is None
    assert chromosome.fitness == 12.5


@pytest.mark.parametrize("chromosome", make_examples(), ids=example_id)
def test_distance_to_itself_is_zero(chromosome):
    assert chromosome.distance_to(chromosome.copy()) == 0.0


@pytest.mark.parametrize(
    "create_invalid",
    [
        lambda: BinaryChromosome([0, 1, 2]),
        lambda: RealChromosome([0.0, 9.0, 2.5], LOW, HIGH),
        lambda: IntegerChromosome([1, 7], [0, 0], [5, 5]),
        lambda: IntegerChromosome([1.5, 2], [0, 0], [5, 5]),
        lambda: PermutationChromosome([0, 1, 1, 3]),
        lambda: PermutationChromosome([1, 2, 3, 4]),
    ],
    ids=["binary", "real", "integer-bounds", "integer-float", "duplicate", "bad-values"],
)
def test_invalid_genes_are_refused(create_invalid):
    with pytest.raises(ValueError):
        create_invalid()


def test_random_chromosomes_are_valid():
    rng = np.random.default_rng(0)
    for _ in range(100):
        assert BinaryChromosome.random(10, rng).is_valid()
        assert RealChromosome.random(LOW, HIGH, rng).is_valid()
        assert IntegerChromosome.random([0, 2], [3, 9], rng).is_valid()
        assert PermutationChromosome.random(10, rng).is_valid()


def test_integer_bounds_are_inclusive():
    rng = np.random.default_rng(0)
    values = {int(IntegerChromosome.random([1], [3], rng).genes[0]) for _ in range(200)}
    assert values == {1, 2, 3}


def test_real_repair_clips_to_the_bounds():
    child = RealChromosome([0, 1, 2.5], LOW, HIGH).with_genes(np.array([-9.0, 2.0, 99.0]))
    assert child.genes.tolist() == [-1.0, 2.0, 3.0]


def test_integer_repair_rounds_then_clips():
    child = IntegerChromosome([1, 1], [0, 0], [5, 5]).with_genes(np.array([2.7, 11]))
    assert child.genes.tolist() == [3, 5]


def test_permutation_repair_replaces_duplicates():
    child = PermutationChromosome([0, 1, 2, 3]).with_genes(np.array([2, 2, 0, 0]))
    assert child.is_valid()
    assert child.genes.tolist() == [2, 1, 0, 3]
