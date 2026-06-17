import numpy as np
import pandas as pd
from pypfopt import EfficientFrontier

from bl.optimizer import BaseOptimizer
from bl.registry import OPTIMIZER_REGISTRY, register


@register(OPTIMIZER_REGISTRY, "mean_variance")
class MeanVarianceOptimizer(BaseOptimizer):
    """
    평균-분산 최적화 — pypfopt EfficientFrontier 사용.

    max  wᵀμ - (λ/2) wᵀΣw  (max_quadratic_utility)
    s.t. sum(w) = 1,  w ≥ 0

    일별 mu/cov → ×252 연환산 후 최적화 → 동일한 가중치 반환.

    Parameters
    ----------
    risk_aversion : float
        위험 회피 계수 λ. 기본 2.5.
    """

    def __init__(self, risk_aversion: float = 2.5):
        self.risk_aversion = risk_aversion

    def optimize(
        self,
        mu_bl: np.ndarray,
        cov_bl: np.ndarray,
    ) -> np.ndarray:
        n     = len(mu_bl)
        idx   = [str(i) for i in range(n)]
        mu_a  = pd.Series(mu_bl * 252, index=idx)
        cov_a = pd.DataFrame(cov_bl * 252, index=idx, columns=idx)

        ef = EfficientFrontier(mu_a, cov_a, weight_bounds=(0, 1))
        ef.max_quadratic_utility(risk_aversion=self.risk_aversion)
        cleaned = ef.clean_weights()
        w = np.array([cleaned[k] for k in idx])
        return w / w.sum()  # clean_weights 반올림 오차 보정
