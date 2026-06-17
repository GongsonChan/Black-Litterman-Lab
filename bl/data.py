from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np


class BaseDataLoader(ABC):
    """
    Abstract base class for loading return data and market weights.

    To implement:
        1. Subclass this class.
        2. Implement `load`.
        3. Register with @register(DATA_REGISTRY, "your_source_name").
        4. Set data.source: your_source_name in configs/base.yaml.
    """

    @abstractmethod
    def load(
        self,
        **kwargs,
    ) -> tuple[np.ndarray, np.ndarray, list[str]]:
        """
        Load return data, market-cap weights, and asset names.

        Parameters
        ----------
        **kwargs
            Source-specific parameters passed from config data.params.

        Returns
        -------
        returns : np.ndarray
            shape = (n_samples, n_assets)
            Periodic return matrix (e.g. daily, monthly).

        market_weights : np.ndarray
            shape = (n_assets,)
            Market-cap weights at the start of the evaluation window.
            Must sum to 1.0.

        asset_names : list[str]
            length = n_assets
            Ticker strings aligned to the columns of returns.
        """
