import numpy as np
import pandas as pd
from pypfopt.black_litterman import BlackLittermanModel

from bl.posterior import BasePosteriorEstimator
from bl.registry import POSTERIOR_REGISTRY, register


@register(POSTERIOR_REGISTRY, "black_litterman")
class BlackLittermanPosteriorEstimator(BasePosteriorEstimator):
    """
    Black-Litterman posterior — pypfopt BlackLittermanModel 사용.

    일별 단위 입력 → 내부 ×252 → pypfopt (연환산) → /252 → 일별 반환.
    pypfopt는 내부적으로 Woodbury 공식을 사용해 수치적으로 안정.

    Parameters
    ----------
    tau : float
        prior 불확실성 스케일. 기본 0.05.
    """

    def __init__(self, tau: float = 0.05):
        self.tau = tau

    def estimate(
        self,
        Pi: np.ndarray,
        Sigma: np.ndarray,
        P: np.ndarray,
        q: np.ndarray,
        Omega: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        n   = len(Pi)
        idx = [str(i) for i in range(n)]
 
        Sigma_a = Sigma * 252
        Pi_a    = Pi    * 252
        q_a     = q     * 252
        Omega_a = Omega * 252

        bl = BlackLittermanModel(
            pd.DataFrame(Sigma_a, index=idx, columns=idx),
            pi=pd.Series(Pi_a, index=idx),
            Q=q_a,
            P=P,
            omega=Omega_a,
            tau=self.tau,
        )

        mu_bl  = bl.bl_returns().values / 252
        cov_bl = bl.bl_cov().values    / 252
        cov_bl = (cov_bl + cov_bl.T) / 2

        return mu_bl, cov_bl
