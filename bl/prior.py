from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np


class BasePriorEstimator(ABC):
    """
    Abstract base class for BL prior (equilibrium) return estimation.

    The prior represents the market-implied expected return vector Pi
    before any views are incorporated.

    To implement:
        1. Subclass this class.
        2. Implement `estimate`.
        3. Register with @register(PRIOR_REGISTRY, "your_method_name").
        4. Set prior.method: your_method_name in configs/base.yaml.
    """

    @abstractmethod
    def estimate(
        self,
        market_weights: np.ndarray,
        Sigma: np.ndarray,
        returns: np.ndarray,
        asset_names: list[str],
    ) -> np.ndarray:
        """
        Compute the prior equilibrium return vector.

        Parameters
        ----------
        market_weights : np.ndarray
            shape = (n_assets,)
            Market-cap weights, must sum to 1.

        Sigma : np.ndarray
            shape = (n_assets, n_assets)
            Estimated covariance matrix from the covariance stage.

        returns : np.ndarray
            shape = (n_samples, n_assets)
            Return matrix — use to compute market return from benchmark ticker.

        asset_names : list[str]
            length = n_assets
            Ticker strings aligned to columns of returns.
            e.g. ["SPY", "069500", "AAPL", ...]

        Returns
        -------
        Pi : np.ndarray
            shape = (n_assets,)
            Implied equilibrium excess return vector.
        """
