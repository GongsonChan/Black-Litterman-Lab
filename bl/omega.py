from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np


class BaseOmegaEstimator(ABC):
    """
    Abstract base class for view uncertainty (Omega) estimation.

    Omega is the covariance matrix of view errors.
    A larger Omega means less confidence in the views.

    To implement:
        1. Subclass this class.
        2. Implement `estimate`.
        3. Register with @register(OMEGA_REGISTRY, "your_method_name").
        4. Set omega.method: your_method_name in configs/base.yaml.
    """

    @abstractmethod
    def estimate(
        self,
        Sigma: np.ndarray,
        P: np.ndarray,
        q: np.ndarray,
    ) -> np.ndarray:
        """
        Estimate the view uncertainty matrix Omega.

        Parameters
        ----------
        Sigma : np.ndarray
            shape = (n_assets, n_assets)
            Asset covariance matrix from the covariance stage.

        P : np.ndarray
            shape = (n_views, n_assets)
            View pick matrix from the views stage.

        q : np.ndarray
            shape = (n_views,)
            View return vector from the views stage.

        Returns
        -------
        Omega : np.ndarray
            shape = (n_views, n_views)
            Diagonal or full symmetric positive definite matrix.
            Each diagonal element represents the variance of a view's error.
        """
