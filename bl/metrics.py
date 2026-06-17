from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from bl.backtest import BacktestResult


@dataclass
class MetricsResult:
    total_return:   float
    cagr:           float
    volatility:     float
    sharpe:         float
    sortino:        float
    max_drawdown:   float
    calmar:         float
    num_rebalances: int
    start_date:     str
    end_date:       str


def compute_metrics(
    result: BacktestResult,
    risk_free_rate: float = 0.0,
) -> MetricsResult:
    pv    = result.portfolio_values
    dates = result.dates

    if len(pv) < 2:
        raise ValueError("포트폴리오 데이터가 너무 짧습니다.") 

    daily_rets   = np.diff(pv) / pv[:-1]
    n_years      = (dates[-1] - dates[0]).days / 365.25
    total_return = float(pv[-1] / pv[0] - 1)
    cagr         = float((pv[-1] / pv[0]) ** (1 / n_years) - 1) if n_years > 0 else 0.0
    volatility   = float(np.std(daily_rets, ddof=1) * np.sqrt(252))

    # Sharpe: 연환산 초과수익 / 연환산 변동성
    rf_daily = risk_free_rate / 252
    excess   = daily_rets - rf_daily
    sharpe   = float(np.mean(excess) / np.std(excess, ddof=1) * np.sqrt(252)) if np.std(excess) > 0 else 0.0

    # Sortino: (cagr - rf) / 하방 변동성
    downside = np.minimum(excess, 0)
    down_vol = float(np.sqrt(np.mean(downside ** 2)) * np.sqrt(252))
    sortino  = float((cagr - risk_free_rate) / down_vol) if down_vol > 1e-10 else 0.0

    # Max drawdown
    running_max  = np.maximum.accumulate(pv)
    max_drawdown = float(np.min(pv / running_max - 1))

    # Calmar: cagr / |max_drawdown|
    calmar = float(cagr / abs(max_drawdown)) if abs(max_drawdown) > 1e-10 else 0.0

    def _fmt(d) -> str:
        return str(d.date()) if hasattr(d, "date") else str(d)[:10]

    return MetricsResult(
        total_return   = total_return,
        cagr           = cagr,
        volatility     = volatility,
        sharpe         = sharpe,
        sortino        = sortino,
        max_drawdown   = max_drawdown,
        calmar         = calmar,
        num_rebalances = len(result.rebalance_dates),
        start_date     = _fmt(dates[0]),
        end_date       = _fmt(dates[-1]),
    )