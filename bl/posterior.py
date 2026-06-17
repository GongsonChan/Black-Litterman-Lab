from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np


class BasePosteriorEstimator(ABC):
    """
    Abstract base class for computing the BL posterior.

    The posterior blends the prior Pi with the investor views (P, q)
    weighted by view uncertainty Omega to produce updated return
    estimates mu_bl and covariance cov_bl.

    To implement:
        1. Subclass this class.
        2. Implement `estimate`.
        3. Register with @register(POSTERIOR_REGISTRY, "your_method_name").
        4. Set posterior.method: your_method_name in configs/base.yaml.
    """

    @abstractmethod
    def estimate(
        self,
        Pi: np.ndarray,
        Sigma: np.ndarray,
        P: np.ndarray,
        q: np.ndarray,
        Omega: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Compute the Black-Litterman posterior return and covariance.

        Parameters
        ----------
        Pi : np.ndarray
            shape = (n_assets,)
            Prior equilibrium return vector.

        Sigma : np.ndarray
            shape = (n_assets, n_assets)
            Asset covariance matrix.

        P : np.ndarray
            shape = (n_views, n_assets)
            View pick matrix.

        q : np.ndarray
            shape = (n_views,)
            View return vector.

        Omega : np.ndarray
            shape = (n_views, n_views)
            View uncertainty matrix.

        Returns
        -------
        mu_bl : np.ndarray
            shape = (n_assets,)
            Posterior (BL-blended) expected return vector.

        cov_bl : np.ndarray
            shape = (n_assets, n_assets)
            Posterior covariance matrix incorporating view uncertainty.
        """
