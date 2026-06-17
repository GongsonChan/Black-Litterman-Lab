import numpy as np

from bl.views import BaseViewBuilder
from bl.registry import VIEW_REGISTRY, register


@register(VIEW_REGISTRY, "momentum")
class MomentumViewBuilder(BaseViewBuilder):
    """
    최근 수익률 상위 종목에 긍정적 절대 view 생성.

    lookback일 기준 누적 수익률로 종목 랭크 →
    상위 n_views개에 절대 view 부여.

    q = 과거 일평균 수익률 * decay_factor
    (과거 수익률이 미래에 그대로 지속되지 않는다고 보수적으로 가정)

    Parameters
    ----------
    lookback     : int   모멘텀 계산 기간 (거래일). 기본 252 (1년)
    n_views      : int   view를 부여할 상위 종목 수. 기본 5
    decay_factor : float 과거 수익률을 미래 기대수익률로 변환하는 축소 비율.
                         1.0이면 과거 수익률 그대로, 0.3이면 30%만 기대.
    """

    def __init__(
        self,
        lookback:     int   = 252,
        n_views:      int   = 5,
        decay_factor: float = 0.3,
    ):
        self.lookback     = lookback
        self.n_views      = n_views
        self.decay_factor = decay_factor

    def build(
        self,
        returns: np.ndarray,
        asset_names: list[str],
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Input:
            returns     : (n_samples, n_assets)
            asset_names : list[str]

        Output:
            P : (n_views, n_assets)
            q : (n_views,)  — 일별 기대수익률
        """
        n_assets = len(asset_names)
        lookback = min(self.lookback, len(returns))

        # lookback일 누적 수익률
        momentum = (1 + returns[-lookback:]).prod(axis=0) - 1   # (n_assets,)

        # 상위 n_views 종목 인덱스 (높은 순)
        top_idx = np.argsort(momentum)[::-1][:self.n_views]

        P = np.zeros((self.n_views, n_assets))
        q = np.zeros(self.n_views)

        for i, idx in enumerate(top_idx):
            P[i, idx] = 1.0
            # 일평균 수익률 * decay_factor
            q[i] = (momentum[idx] / lookback) * self.decay_factor

        return P, q