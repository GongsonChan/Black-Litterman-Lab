from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from bl.views import BaseViewBuilder
from bl.registry import VIEW_REGISTRY, register

_DEFAULT_SECTOR_VIEWS = {
    "Financials":             {"bias": 0, "size": 0.0},
    "Energy":                 {"bias": 0, "size": 0.0},
    "Utilities":              {"bias": 0, "size": 0.0},
    "Real Estate":            {"bias": 0, "size": 0.0},
    "Consumer Discretionary": {"bias": 0, "size": 0.0},
    "Information Technology": {"bias": 0, "size": 0.0},
    "Health Care":            {"bias": 0, "size": 0.0},
    "Consumer Staples":       {"bias": 0, "size": 0.0},
    "Industrials":            {"bias": 0, "size": 0.0},
    "Materials":              {"bias": 0, "size": 0.0},
    "Communication Services": {"bias": 0, "size": 0.0},
}


@register(VIEW_REGISTRY, "macro")
class MacroViewBuilder(BaseViewBuilder):
    """
    금리 변화 방향으로 섹터별 절대 view 생성.

    최근 short_window일 평균 금리 vs long_window일 평균 금리를 비교해
    금리 상승/하락 방향을 판단 → sector_views의 bias와 곱해 sign 결정.

    Parameters
    ----------
    macro_path    : str   macro.csv 경로
    assets_path   : str   Assets.csv 경로 (섹터 정보)
    rate_series   : str   사용할 금리 시리즈. 기본 "us_10y"
    short_window  : int   단기 평균 window (거래일). 기본 20
    long_window   : int   장기 평균 window (거래일). 기본 60
    trading_days  : int   연환산 기준 거래일 수. 기본 252
    sector_views  : dict  섹터별 {bias, size} 매핑.
                          bias: +1 금리상승 유리 / -1 불리 / 0 무관
                          size: 연환산 view 크기 (e.g. 0.02 = 2%)
                          없으면 _DEFAULT_SECTOR_VIEWS 사용.

    Config 예시
    -----------
    views:
      method: macro
      params:
        macro_path:  "../Data_collector/data/final/macro.csv"
        assets_path: "../Data_collector/data/final/Assets.csv"
        rate_series:  "us_10y"
        short_window: 20
        long_window:  60
        trading_days: 252
        sector_views:
          Financials:             {bias:  1, size: 0.03}
          Energy:                 {bias:  1, size: 0.02}
          Utilities:              {bias: -1, size: 0.02}
          Real Estate:            {bias: -1, size: 0.015}
          Consumer Discretionary: {bias: -1, size: 0.02}
          Information Technology: {bias: -1, size: 0.025}
          Health Care:            {bias:  0, size: 0.0}
          Consumer Staples:       {bias:  0, size: 0.0}
          Industrials:            {bias:  0, size: 0.0}
          Materials:              {bias:  0, size: 0.0}
          Communication Services: {bias:  0, size: 0.0}
    """

    def __init__(
        self,
        macro_path:   str   = "",
        assets_path:  str   = "",
        rate_series:  str   = "us_10y",
        short_window: int   = 20,
        long_window:  int   = 60,
        trading_days: int   = 252,
        sector_views: dict  = None,
    ):
        self.macro_path   = Path(macro_path)
        self.assets_path  = Path(assets_path)
        self.rate_series  = rate_series
        self.short_window = short_window
        self.long_window  = long_window
        self.trading_days = trading_days
        self.sector_views = sector_views or _DEFAULT_SECTOR_VIEWS

    def build(
        self,
        returns: np.ndarray,
        asset_names: list[str],
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Input:
            returns     : (n_samples, n_assets)  — 미사용
            asset_names : list[str]

        Output:
            P : (n_views, n_assets)
            q : (n_views,)  — 일별 기대수익률
        """
        rate_direction = self._rate_direction()
        assets = pd.read_csv(self.assets_path)

        P_rows, q_vals = [], []

        for sector, cfg in self.sector_views.items():
            bias = cfg.get("bias", 0)
            size = cfg.get("size", 0.0)

            if bias == 0 or size == 0.0:
                continue

            sign = bias * rate_direction   # +1 or -1 or 0
            if sign == 0:
                continue

            sector_tickers = assets.loc[
                (assets["sector"] == sector) & (assets["is_active"] == True),
                "ticker"
            ].tolist()
            sector_idx = [i for i, t in enumerate(asset_names) if t in sector_tickers]

            if not sector_idx:
                continue

            sector_mcap = assets.set_index("ticker").loc[
                [asset_names[i] for i in sector_idx], "market_cap"
            ].fillna(0).values.astype(float)

            if sector_mcap.sum() == 0:
                continue

            row = np.zeros(len(asset_names))
            row[sector_idx] = sector_mcap / sector_mcap.sum()
            if sign < 0:
                row = -row

            P_rows.append(row)
            q_vals.append(sign * size / self.trading_days)

        if not P_rows:
            return np.zeros((0, len(asset_names))), np.zeros(0)

        return np.array(P_rows), np.array(q_vals)

    def _rate_direction(self) -> int:
        """
        단기 평균 > 장기 평균 → 상승 (+1)
        단기 평균 < 장기 평균 → 하락 (-1)
        """
        macro = pd.read_csv(self.macro_path, parse_dates=["date"])
        rates = macro[self.rate_series].dropna()

        if len(rates) < self.long_window:
            return 0

        short_avg = rates.iloc[-self.short_window:].mean()
        long_avg  = rates.iloc[-self.long_window:].mean()

        return 1 if short_avg > long_avg else -1