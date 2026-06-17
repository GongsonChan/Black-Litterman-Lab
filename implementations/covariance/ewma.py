import numpy as np

from bl.covariance import BaseCovarianceEstimator
from bl.registry import COVARIANCE_REGISTRY, register


@register(COVARIANCE_REGISTRY, "ewma")
class EWMACovarianceEstimator(BaseCovarianceEstimator):
    """
    EWMA(Exponentially Weighted Moving Average) 공분산 추정.
    pypfopt exp_cov 의 pandas 호환성 문제로 커스텀 구현 유지.

    Parameters
    ----------
    lam : float
        decay factor (0 < lam < 1). 기본 0.94.
    """

    def __init__(self, lam: float = 0.94):
        if not (0 < lam < 1):
            raise ValueError(f"lam은 0~1 사이여야 합니다. 입력값: {lam}")
        self.lam = lam

    def estimate(self, returns: np.ndarray) -> np.ndarray:
        T = returns.shape[0]
        powers  = np.arange(T - 1, -1, -1)
        weights = (1 - self.lam) * (self.lam ** powers)
        weights /= weights.sum()

        mu     = (weights[:, np.newaxis] * returns).sum(axis=0)
        excess = returns - mu
        return (excess * weights[:, np.newaxis]).T @ excess