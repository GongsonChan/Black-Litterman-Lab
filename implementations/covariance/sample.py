import numpy as np
import pandas as pd
from pypfopt import risk_models

from bl.covariance import BaseCovarianceEstimator
from bl.registry import COVARIANCE_REGISTRY, register


@register(COVARIANCE_REGISTRY, "sample")
class SampleCovarianceEstimator(BaseCovarianceEstimator):
    """
    표본 공분산 행렬 — pypfopt risk_models.sample_cov 사용.
    frequency=1 로 일별 공분산 반환.

    Parameters
    ----------
    ddof : int  (하위 호환용, 미사용)
    """

    def __init__(self, ddof: int = 1):
        self.ddof = ddof

    def estimate(self, returns: np.ndarray) -> np.ndarray:
        df = pd.DataFrame(returns)
        return risk_models.sample_cov(
            df,
            returns_data=True,   # True = 입력이 수익률, False = 입력이 가격(내부에서 수익률 계산)
            frequency=1,         # 연환산 배수. 1 = 일별 그대로, 252 = 연간 공분산으로 변환
        ).values                 # pypfopt는 DataFrame 반환 → 파이프라인용 numpy array로 변환
