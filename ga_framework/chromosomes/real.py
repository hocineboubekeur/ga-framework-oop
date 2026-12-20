import numpy as np

from .base import Chromosome


class RealChromosome(Chromosome):
    """Chromosome with real-valued genes within per-gene bounds.

    Genes are validated to be finite and within [lower_bounds, upper_bounds].
    The clip_to_bounds() method can be used to clip genes to bounds.
    """

    def __init__(
        self,
        genes: np.ndarray,
        lower_bounds: np.ndarray,
        upper_bounds: np.ndarray,
        fitness: float | None = None,
    ) -> None:
        # Set bounds BEFORE calling super, so validate() can access them
        # but validate() will only check finite-ness, not bounds (bounds handled by clip_to_bounds)
        self.lower_bounds = lower_bounds
        self.upper_bounds = upper_bounds
        super().__init__(genes, fitness)

    def validate(self, genes: np.ndarray) -> np.ndarray:
        """Validate that genes are finite and within per-gene bounds.

        Raises:
            ValueError: If any gene is not finite or out of bounds.
        """
        genes = np.asarray(genes)
        # Check finite values
        if not np.all(np.isfinite(genes)):
            non_finite = genes[~np.isfinite(genes)]
            raise ValueError(
                f"RealChromosome genes must be finite, but found non-finite values: {non_finite}"
            )
        # Check bounds
        lower = np.asarray(self.lower_bounds)
        upper = np.asarray(self.upper_bounds)
        # Broadcast bounds to genes shape if needed
        if lower.shape != genes.shape:
            lower = np.broadcast_to(lower, genes.shape)
        if upper.shape != genes.shape:
            upper = np.broadcast_to(upper, genes.shape)
        too_low = genes < lower
        too_high = genes > upper
        if np.any(too_low) or np.any(too_high):
            invalid_vals = genes[(too_low | too_high)]
            raise ValueError(
                f"RealChromosome genes out of bounds: min={genes.min()}, max={genes.max()}, "
                f"bounds=[{lower.tolist()}, {upper.tolist()}]"
            )
        return genes

    def clip_to_bounds(self) -> "RealChromosome":
        """Clip genes to [lower_bounds, upper_bounds] and return self.

        Returns:
            RealChromosome: self with genes clipped and fitness invalidated.
        """
        clipped = np.clip(self._genes, self.lower_bounds, self.upper_bounds)
        if np.any(clipped != self._genes):
            self._genes = clipped
            self._fitness = None  # invalidate since genes changed
        return self