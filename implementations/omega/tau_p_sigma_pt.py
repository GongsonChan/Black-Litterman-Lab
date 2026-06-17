import numpy as np

from bl.omega import BaseOmegaEstimator
from bl.registry import OMEGA_REGISTRY, register


@register(OMEGA_REGISTRY, "proportional")
class TauPSigmaPTOmegaEstimator(BaseOmegaEstimator):
    """
    He-Litterman 표준 방법: Omega = diag(tau * P @ Sigma @ P.T)

    view 포트폴리오(P)가 Sigma 상에서 갖는 분산에 비례해 불확실성을 설정.
    즉, 변동성이 큰 자산으로 구성된 view일수록 신뢰도가 낮다고 가정.

    수식
    ----
    Omega = diag( tau * P @ Sigma @ P.T )

    - tau : prior 수익률의 불확실성 스케일. 보통 1/T (T=샘플 수) 또는 0.05
    - P @ Sigma @ P.T : (n_views, n_views) — view 포트폴리오 공분산

    Parameters
    ----------
    tau : float
        prior 불확실성 스케일. 기본 0.05.

    Config 예시
    -----------
    omega:
      method: proportional
      params:
        tau: 0.05
    """

    def __init__(self, tau: float = 0.05):
        self.tau = tau

    def estimate(
        self,
        Sigma: np.ndarray,
        P: np.ndarray,
        q: np.ndarray,
    ) -> np.ndarray:
        # P @ Sigma @ P.T : (n_views, n_views)
        view_cov = P @ Sigma @ P.T
        return np.diag(np.diag(view_cov) * self.tau)