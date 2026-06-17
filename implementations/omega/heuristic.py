import numpy as np

from bl.omega import BaseOmegaEstimator
from bl.registry import OMEGA_REGISTRY, register


@register(OMEGA_REGISTRY, "heuristic")
class HeuristicOmegaEstimator(BaseOmegaEstimator):
    """
    모든 view에 동일한 고정 분산을 부여.

    학습용 베이스라인 — view 수에 관계없이 Omega = diag(variance).

    Parameters
    ----------
    variance : float
        각 view에 부여할 고정 분산. 기본 0.0001 (연환산 기준 1% 표준편차).

    Config 예시
    -----------
    omega:
      method: heuristic
      params:
        variance: 0.0001
    """

    def __init__(self, variance: float = 0.0001):
        self.variance = variance

    def estimate(
        self,
        Sigma: np.ndarray,
        P: np.ndarray,
        q: np.ndarray,
    ) -> np.ndarray:
        n_views = P.shape[0]
        return np.eye(n_views) * self.variance