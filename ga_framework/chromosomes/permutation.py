import numpy as np

from .base import Chromosome


class PermutationChromosome(Chromosome):
    """Chromosome with permutation genes (bijection of 0..n-1).

    Genes must be a strict permutation of 0, 1, ..., n-1 with no duplicates
    and no missing values.
    """

    def validate(self, genes: np.ndarray) -> np.ndarray:
        """Validate that genes form a strict permutation of 0..n-1.

        Raises:
            ValueError: If genes contain duplicates, are out of range,
                        or are missing any value from 0 to n-1.
        """
        genes = np.asarray(genes, dtype=int)
        n = genes.shape[0] if genes.ndim == 1 else genes.size

        # Check range: all values must be in [0, n-1] FIRST
        if np.any(genes < 0) or np.any(genes >= n):
            out_of_range = genes[(genes < 0) | (genes >= n)]
            raise ValueError(
                f"PermutationChromosome genes must be in range [0, {n-1}], "
                f"but found out-of-range values: {out_of_range}"
            )

        # Check for duplicates
        unique_vals = np.unique(genes)
        if len(unique_vals) != n:
            # Find which values are duplicated
            counts = np.bincount(genes.astype(int))
            dup_vals = np.where(counts > 1)[0]
            raise ValueError(
                f"PermutationChromosome has duplicate genes: {dup_vals.tolist()}, "
                f"but expected exactly one of each value in 0..{n-1}"
            )

        # Check no missing values (bijection) - verify all 0..n-1 are present
        expected = set(range(n))
        actual = set(genes.tolist())
        if expected != actual:
            missing = sorted(expected - actual)
            extra = sorted(actual - expected)
            if extra:
                raise ValueError(
                    f"PermutationChromosome is not a bijection. "
                    f"Missing values: {missing}, extra values: {extra}"
                )
            else:
                raise ValueError(
                    f"PermutationChromosome is not a bijection. "
                    f"Missing values: {missing}"
                )

        return genes.astype(int)