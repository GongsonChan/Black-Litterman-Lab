from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from bl.config import PipelineConfig
from bl.pipeline import run_stages


@dataclass
class BacktestResult:
    dates: list
    portfolio_values: np.ndarray
    rebalance_dates: list
    weights_history: list
    periods: list          # 회전별 요약: [{rebalance_date, end_date, period_return, weights}]


class BacktestEngine:
    """
    Rolling-window Black-Litterman 백테스트.

    각 rebalancing 시점마다:
      - 과거 lookback일 returns로 pipeline 실행 → weights
      - 다음 rebalancing까지 그 weights로 포트폴리오 운용
    """

    def __init__(self, cfg: PipelineConfig):
        self.cfg = cfg

    def _load_data(self) -> tuple:
        params    = self.cfg.data.params
        bt        = self.cfg.backtest
        prices    = pd.read_csv(params["prices_path"], index_col=0, parse_dates=True)
        assets_df = pd.read_csv(params["assets_path"])

        active     = set(assets_df[assets_df["is_active"] == True]["ticker"].tolist())
        valid_cols = [c for c in prices.columns if c in active]
        prices     = prices[valid_cols].loc[: pd.Timestamp(bt.end_date)]

        if params.get("returns_type", "simple") == "log":
            returns_df = np.log(prices / prices.shift(1)).dropna(how="all")
        else:
            returns_df = prices.pct_change().dropna(how="all")

        min_valid  = params.get("min_valid_ratio", 0.95)
        valid      = returns_df.columns[returns_df.notna().mean() >= min_valid].tolist()
        returns_df = returns_df[valid].fillna(0)

        mcap = (
            assets_df.set_index("ticker")
            .reindex(valid)["market_cap"]
            .fillna(0)
            .values.astype(float)
        )
        market_weights = (
            mcap / mcap.sum() if mcap.sum() > 0 else np.ones(len(valid)) / len(valid)
        )
        return returns_df, market_weights, valid

    def _resolve_lookback(self, returns_df: pd.DataFrame) -> int:
        bt = self.cfg.backtest
        if bt.lookback and bt.lookback > 0:
            return bt.lookback
        # lookback: 0 → data config 기간과 자동 동기화
        data_start = pd.Timestamp(self.cfg.data.params.get("start_date", ""))
        data_end   = pd.Timestamp(self.cfg.data.params.get("end_date", ""))
        return int(((returns_df.index >= data_start) & (returns_df.index <= data_end)).sum())

    def _rebal_dates(self, returns_df: pd.DataFrame, lookback: int) -> list:
        bt       = self.cfg.backtest
        freq_map = {"monthly": "ME", "quarterly": "QE", "weekly": "W"}
        resample = freq_map.get(bt.rebalance_freq, "ME")

        bt_start   = pd.Timestamp(bt.start_date) if bt.start_date else returns_df.index[0]
        bt_end     = pd.Timestamp(bt.end_date)
        candidates = returns_df.loc[bt_start:bt_end].resample(resample).last().index

        return [
            d for d in candidates
            if d <= bt_end and returns_df.index.searchsorted(d) >= lookback
        ]

    def run(self) -> BacktestResult:
        returns_df, market_weights, asset_names = self._load_data()
        bt       = self.cfg.backtest
        lookback = self._resolve_lookback(returns_df)
        rebal_dates = self._rebal_dates(returns_df, lookback)

        if not rebal_dates:
            raise ValueError(
                "유효한 rebalancing 날짜가 없습니다. lookback 또는 백테스트 기간을 확인하세요."
            )

        print(f"  rebalancing {len(rebal_dates)}회 실행 중...")
        portfolio_dates   = []
        portfolio_values  = []
        weights_history   = []
        valid_rebal_dates = []
        periods           = []
        current_weights   = None
        current_value     = 1.0

        for i, rebal_date in enumerate(rebal_dates):
            pos           = returns_df.index.searchsorted(rebal_date)
            returns_slice = returns_df.iloc[pos - lookback : pos].values

            try:
                out             = run_stages(self.cfg, returns_slice, market_weights, asset_names)
                current_weights = out.weights
            except Exception as e:
                print(f"    [{rebal_date.date()}] 추정 실패, 이전 weights 유지: {e}")
                if current_weights is None:
                    continue

            weights_history.append(current_weights.copy())
            valid_rebal_dates.append(rebal_date)

            next_date   = rebal_dates[i + 1] if i + 1 < len(rebal_dates) else pd.Timestamp(bt.end_date)
            mask        = (returns_df.index > rebal_date) & (returns_df.index <= next_date)
            period_rets = returns_df.loc[mask]

            value_before = current_value
            for date, row in period_rets.iterrows():
                current_value *= 1 + current_weights @ row.values
                portfolio_dates.append(date)
                portfolio_values.append(current_value)

            periods.append({
                "rebalance_date": rebal_date,
                "end_date":       next_date,
                "period_return":  float(current_value / value_before - 1),
                "weights":        current_weights.copy(),
            })

        return BacktestResult(
            dates            = portfolio_dates,
            portfolio_values = np.array(portfolio_values),
            rebalance_dates  = valid_rebal_dates,
            weights_history  = weights_history,
            periods          = periods,
        )