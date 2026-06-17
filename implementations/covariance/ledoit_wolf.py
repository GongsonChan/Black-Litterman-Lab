import numpy as np
import pandas as pd
from pypfopt import risk_models

from bl.covariance import BaseCovarianceEstimator
from bl.registry import COVARIANCE_REGISTRY, register


@register(COVARIANCE_REGISTRY, "ledoit_wolf")
class LedoitWolfCovarianceEstimator(BaseCovarianceEstimator):
    """
    Ledoit-Wolf Shrinkage 공분산 — pypfopt CovarianceShrinkage 사용.
    frequency=1 로 일별 공분산 반환.

    Parameters
    ----------
    assume_centered : bool  (하위 호환용, 미사용)
    """

    def __init__(self, assume_centered: bool = False):
        self.assume_centered = assume_centered

    def estimate(self, returns: np.ndarray) -> np.ndarray:
        df = pd.DataFrame(returns)
        return risk_models.CovarianceShrinkage(
            df, returns_data=True, frequency=1
        ).ledoit_wolf().values
