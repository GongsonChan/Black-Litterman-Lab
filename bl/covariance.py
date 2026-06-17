from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np


class BaseCovarianceEstimator(ABC):
    """
    Abstract base class for all covariance estimation methods.

    To implement:
        1. Subclass this class.
        2. Implement `estimate`.
        3. Register in bl/registry.py with @register(COVARIANCE_REGISTRY, "your_method_name").
        4. Set covariance.method: your_method_name in configs/base.yaml.
    """

    @abstractmethod
    def estimate(
        self,
        returns: np.ndarray,
    ) -> np.ndarray:
        """
        Estimate the covariance matrix from return data.

        Parameters
        ----------
        returns : np.ndarray
            shape = (n_samples, n_assets)
            Each row is one observation period, each column is one asset.

        Returns
        -------
        Sigma : np.ndarray
            shape = (n_assets, n_assets)
            Symmetric positive (semi-)definite covariance matrix.
        """
