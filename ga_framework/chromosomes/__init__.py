"""Chromosome representations (how a solution is encoded)."""

from ga_framework.chromosomes.base import Chromosome
from ga_framework.chromosomes.binary import BinaryChromosome
from ga_framework.chromosomes.integer import IntegerChromosome
from ga_framework.chromosomes.permutation import PermutationChromosome
from ga_framework.chromosomes.real import RealChromosome

__all__ = [
    "Chromosome",
    "BinaryChromosome",
    "IntegerChromosome",
    "PermutationChromosome",
    "RealChromosome",
]
