import numpy as np
import pandas as pd
from pypfopt import EfficientFrontier

from bl.optimizer import BaseOptimizer
from bl.registry import OPTIMIZER_REGISTRY, register


@register(OPTIMIZER_REGISTRY, "min_variance")
class MinVarianceOptimizer(BaseOptimizer):
    """
    최소 분산 포트폴리오 — pypfopt EfficientFrontier 사용.

    min  wᵀΣw
    s.t. sum(w) = 1,  w ≥ 0

    (스케일 무관: ×252 해도 min_volatility 결과는 동일)
    """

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
        ef.min_volatility()
        cleaned = ef.clean_weights()
        w = np.array([cleaned[k] for k in idx])
        return w / w.sum()  # clean_weights 반올림 오차 보정
