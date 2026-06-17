import numpy as np

from bl.views import BaseViewBuilder
from bl.registry import VIEW_REGISTRY, register


@register(VIEW_REGISTRY, "manual")
class ManualViewBuilder(BaseViewBuilder):
    """
    config에 직접 뷰를 입력하는 뷰 빌더.

    BL 수식 구조 학습용 — P, q가 어떻게 생겼는지 직접 확인할 때 사용.

    Parameters
    ----------
    views : list of dict
        각 뷰는 아래 형식 중 하나:

        Absolute view (특정 자산이 X% 수익을 낼 것):
            {type: absolute, ticker: "AAPL", expected_annual_return: 0.15}

        Relative view (A가 B를 X% 아웃퍼폼할 것):
            {type: relative, long: "NVDA", short: "INTC", expected_annual_return: 0.05}

    trading_days : int
        연환산 기준 거래일 수. expected_annual_return을 일별로 변환할 때 사용.

    Config 예시
    -----------
    views:
      method: manual
      params:
        trading_days: 252
        views:
          - type: absolute
            ticker: "AAPL"
            expected_annual_return: 0.15
          - type: relative
            long: "NVDA"
            short: "INTC"
            expected_annual_return: 0.05
    """

    def __init__(self, views: list, trading_days: int = 252):
        self.views_config = views
        self.trading_days = trading_days

    def build(
        self,
        returns: np.ndarray,
        asset_names: list[str],
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Input:
            returns     : (n_samples, n_assets)  — 미사용 (manual이라 불필요)
            asset_names : list[str]

        Output:
            P : (n_views, n_assets)
            q : (n_views,)           — 일별 기대수익률
        """
        n_assets = len(asset_names)
        P_rows, q_vals = [], []

        for v in self.views_config:
            row = np.zeros(n_assets)
            vtype = v.get("type")

            if vtype == "absolute":
                ticker = v["ticker"]
                if ticker not in asset_names:
                    raise ValueError(f"ticker '{ticker}' 이 asset_names에 없습니다.")
                row[asset_names.index(ticker)] = 1.0
                q_vals.append(v["expected_annual_return"] / self.trading_days)

            elif vtype == "relative":
                long_t, short_t = v["long"], v["short"]
                for t in (long_t, short_t):
                    if t not in asset_names:
                        raise ValueError(f"ticker '{t}' 이 asset_names에 없습니다.")
                row[asset_names.index(long_t)]  =  1.0
                row[asset_names.index(short_t)] = -1.0
                q_vals.append(v["expected_annual_return"] / self.trading_days)

            else:
                raise ValueError(f"view type은 'absolute' 또는 'relative' 여야 합니다. 입력: {vtype}")

            P_rows.append(row)

        return np.array(P_rows), np.array(q_vals)