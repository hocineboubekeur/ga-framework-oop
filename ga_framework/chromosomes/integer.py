import numpy as np

from .base import Chromosome


class IntegerChromosome(Chromosome):
    """Chromosome with discrete integer genes within per-gene bounds.

    Genes are validated to be integers (not floats or booleans) within
    [lower_bounds, upper_bounds].
    """

    def __init__(
        self,
        genes: np.ndarray,
        lower_bounds: np.ndarray,
        upper_bounds: np.ndarray,
        fitness: float | None = None,
    ) -> None:
        # Set bounds BEFORE calling super, so validate() can access them
        self.lower_bounds = lower_bounds
        self.upper_bounds = upper_bounds
        super().__init__(genes, fitness)

    def validate(self, genes: np.ndarray) -> np.ndarray:
        """Validate that genes are discrete integers within bounds.

        Raises:
            ValueError: If any gene is a float (non-integer), out of bounds.
            TypeError: If genes contain boolean dtype.
        """
        genes = np.asarray(genes)
        # Explicitly reject booleans (bool is subclass of int, but we reject it)
        if genes.dtype == bool:
            raise TypeError(
                f"IntegerChromosome explicitly rejects boolean genes, got dtype: {genes.dtype}"
            )
        # Check that all values are integers (no fractional part)
        # For float dtypes, check fractional part; for int dtypes, skip
        needs_fractional_check = genes.dtype.kind == 'f'
        if needs_fractional_check:
            rounded = np.round(genes)
            fractional = np.abs(genes - rounded)
            if np.any(fractional > 1e-10):
                invalid_mask = fractional > 1e-10
                invalid_vals = genes[invalid_mask]
                raise ValueError(
                    f"IntegerChromosome genes must be discrete integers, "
                    f"but found non-integer values: {invalid_vals}"
                )
        # Cast to int for the rest of validation
        genes_int = genes.astype(int)
        # Check bounds
        lower = np.asarray(self.lower_bounds)
        upper = np.asarray(self.upper_bounds)
        if lower.shape != genes_int.shape:
            lower = np.broadcast_to(lower, genes_int.shape)
        if upper.shape != genes_int.shape:
            upper = np.broadcast_to(upper, genes_int.shape)
        too_low = genes_int < lower
        too_high = genes_int > upper
        if np.any(too_low) or np.any(too_high):
            invalid_vals = genes_int[(too_low | too_high)]
            raise ValueError(
                f"IntegerChromosome genes out of bounds: min={int(genes_int.min())}, "
                f"max={int(genes_int.max())}, bounds=[{int(lower.min())}, {int(upper.max())}]"
            )
        return genes_int