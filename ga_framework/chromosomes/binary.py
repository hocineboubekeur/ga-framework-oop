from typing import Any
import numpy as np

from .base import Chromosome


class BinaryChromosome(Chromosome):
    """Chromosome with binary genes (strictly 0 or 1).

    Genes are validated to contain only 0s and 1s during initialization.
    """

    def validate(self, genes: Any) -> Any:
        """Validate that genes contain only binary values {0, 1}.

        Raises:
            ValueError: If any gene is not 0 or 1.
        """
        genes = np.asarray(genes)
        # Check that all values are either 0 or 1
        if not np.all(np.isin(genes, [0, 1])):
            invalid_mask = ~np.isin(genes, [0, 1])
            invalid_vals = genes[invalid_mask]
            raise ValueError(
                f"BinaryChromosome genes must be 0 or 1, but found invalid values: {invalid_vals}"
            )
        return genes