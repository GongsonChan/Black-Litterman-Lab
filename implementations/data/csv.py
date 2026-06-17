from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from bl.data import BaseDataLoader
from bl.registry import DATA_REGISTRY, register


@register(DATA_REGISTRY, "csv")
class CsvDataLoader(BaseDataLoader):
    """
    Data_collector 출력 CSV를 읽어 BL pipeline 입력 형태로 변환.

    Parameters
    ----------
    prices_path        : Prices.csv 경로 (wide: date × ticker)
    assets_path        : Assets.csv 경로
    start_date         : 수익률 계산 시작일 (inclusive), e.g. "2022-01-01"
    end_date           : 수익률 계산 종료일 (inclusive), e.g. "2026-06-01"
    returns_type       : "simple" | "log"  (기본: simple)
    min_valid_ratio    : 해당 비율 미만으로 유효한 날이 있는 티커 제거 (기본: 0.95)
    """

    def __init__(
        self,
        prices_path: str,
        assets_path: str,
        start_date: str = "",
        end_date: str = "",
        returns_type: str = "simple",
        min_valid_ratio: float = 0.95,
    ):
        self.prices_path     = Path(prices_path)
        self.assets_path     = Path(assets_path)
        self.start_date      = start_date or None
        self.end_date        = end_date   or None
        self.returns_type    = returns_type
        self.min_valid_ratio = min_valid_ratio

    def load(self) -> tuple[np.ndarray, np.ndarray, list[str]]:
        """
        Returns
        -------
        returns        : (n_samples, n_assets)  — 일별 수익률
        market_weights : (n_assets,)            — 시총 비중 (합 = 1)
        asset_names    : list[str]              — 티커 리스트 (returns 컬럼 순서와 일치)
        """
        prices, assets = self._read_files()
        prices = self._filter_dates(prices)
        tickers = self._active_tickers(assets, prices)

        prices = prices[tickers]
        prices = self._drop_sparse(prices)
        tickers = prices.columns.tolist()

        returns = self._compute_returns(prices)   # (n_samples, n_assets)
        weights = self._market_weights(assets, tickers)

        return returns.values, weights, tickers

    # ------------------------------------------------------------------

    def _read_files(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        prices = pd.read_csv(self.prices_path, index_col=0, parse_dates=True)
        prices.index.name = "date"
        assets = pd.read_csv(self.assets_path)
        return prices, assets

    def _filter_dates(self, prices: pd.DataFrame) -> pd.DataFrame:
        if self.start_date:
            prices = prices.loc[prices.index >= self.start_date]
        if self.end_date:
            prices = prices.loc[prices.index <= self.end_date]
        return prices

    def _active_tickers(self, assets: pd.DataFrame, prices: pd.DataFrame) -> list[str]:
        active = assets.loc[assets["is_active"] == True, "ticker"].tolist()
        return [t for t in active if t in prices.columns]

    def _drop_sparse(self, prices: pd.DataFrame) -> pd.DataFrame:
        threshold = int(len(prices) * self.min_valid_ratio)
        return prices.dropna(axis=1, thresh=threshold)

    def _compute_returns(self, prices: pd.DataFrame) -> pd.DataFrame:
        if self.returns_type == "log":
            ret = np.log(prices / prices.shift(1)).dropna()
        else:
            ret = prices.pct_change().dropna()
        return ret

    def _market_weights(self, assets: pd.DataFrame, tickers: list[str]) -> np.ndarray:
        mcap = (
            assets.set_index("ticker")
            .loc[tickers, "market_cap"]
            .fillna(0)
            .values.astype(float)
        )
        total = mcap.sum()
        if total == 0:
            raise ValueError("market_cap 합계가 0입니다. Assets.csv를 확인하세요.")
        return mcap / total