from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np


class BaseOptimizer(ABC):
    """
    Abstract base class for portfolio optimizers.

    Takes BL posterior estimates and produces final asset weights.

    To implement:
        1. Subclass this class.
        2. Implement `optimize`.
        3. Register with @register(OPTIMIZER_REGISTRY, "your_method_name").
        4. Set optimizer.method: your_method_name in configs/base.yaml.
    """

    @abstractmethod
    def optimize(
        self,
        mu_bl: np.ndarray,
        cov_bl: np.ndarray,
    ) -> np.ndarray:
        """
        Compute optimal portfolio weights from posterior estimates.

        Parameters
        ----------
        mu_bl : np.ndarray
            shape = (n_assets,)
            BL posterior expected return vector.

        cov_bl : np.ndarray
            shape = (n_assets, n_assets)
            BL posterior covariance matrix.

        Returns
        -------
        weights : np.ndarray
            shape = (n_assets,)
            Portfolio weights. Convention: weights.sum() == 1.0
            (long-only unless the implementation permits shorting).
        """
