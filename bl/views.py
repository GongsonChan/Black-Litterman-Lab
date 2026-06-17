from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np


class BaseViewBuilder(ABC):
    """
    Abstract base class for constructing investor views.

    Views express beliefs about expected asset returns:
        P @ mu = q  (approximately, with uncertainty Omega)

    To implement:
        1. Subclass this class.
        2. Implement `build`.
        3. Register with @register(VIEW_REGISTRY, "your_method_name").
        4. Set views.method: your_method_name in configs/base.yaml.
    """

    @abstractmethod
    def build(
        self,
        returns: np.ndarray,
        asset_names: list[str],
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Construct the view pick matrix P and view return vector q.

        Parameters
        ----------
        returns : np.ndarray
            shape = (n_samples, n_assets)

        asset_names : list[str]
            length = n_assets
            Ticker strings aligned to columns of returns.

        Returns
        -------
        P : np.ndarray
            shape = (n_views, n_assets)
            Absolute view  : one row with a single 1.
            Relative view  : one row with +1 (long) and -1 (short).

        q : np.ndarray
            shape = (n_views,)
            Expected daily return for each view portfolio.
        """
