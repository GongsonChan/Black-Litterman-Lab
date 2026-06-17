from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from pypfopt.black_litterman import market_implied_prior_returns

from bl.prior import BasePriorEstimator
from bl.registry import PRIOR_REGISTRY, register


@register(PRIOR_REGISTRY, "market_implied")
class MarketImpliedPriorEstimator(BasePriorEstimator):
    """
    시장 균형 수익률(Pi) — pypfopt market_implied_prior_returns 사용.

    delta = (market_return - rf) / (w.T @ Sigma_annual @ w)
    Pi_annual = delta * Sigma_annual @ w + rf  (pypfopt 반환값)
    → 일별 반환: Pi = Pi_annual / trading_days

    Parameters
    ----------
    market_ticker   : str
    macro_path      : str
    risk_free_rate  : float
    trading_days    : int
    """

    def __init__(
        self,
        market_ticker:  str   = "SPY",
        macro_path:     str   = "",
        risk_free_rate: float = 0.04,
        trading_days:   int   = 252,
    ):
        self.market_ticker  = market_ticker
        self.macro_path     = Path(macro_path) if macro_path else None
        self.risk_free_rate = risk_free_rate
        self.trading_days   = trading_days

    def _get_risk_free_rate(self) -> float:
        if self.macro_path and self.macro_path.exists():
            macro = pd.read_csv(self.macro_path)
            latest = macro["fed_funds_rate"].dropna().iloc[-1]
            return latest / 100
        return self.risk_free_rate

    def estimate(
        self,
        market_weights: np.ndarray,
        Sigma: np.ndarray,
        returns: np.ndarray,
        asset_names: list[str],
    ) -> np.ndarray:
        if self.market_ticker not in asset_names:
            raise ValueError(
                f"market_ticker '{self.market_ticker}' 이 asset_names에 없습니다.\n"
                f"사용 가능한 티커 일부: {asset_names[:10]}"
            )

        idx           = asset_names.index(self.market_ticker)
        rf            = self._get_risk_free_rate()
        market_return = returns[:, idx].mean() * self.trading_days
        Sigma_annual  = Sigma * self.trading_days

        market_var = market_weights @ Sigma_annual @ market_weights
        delta      = (market_return - rf) / market_var

        mw        = pd.Series(market_weights, index=asset_names)
        cov_df    = pd.DataFrame(Sigma_annual, index=asset_names, columns=asset_names)
        # pypfopt 인수 순서: (market_caps, risk_aversion, cov_matrix)
        pi_annual = market_implied_prior_returns(mw, delta, cov_df, risk_free_rate=rf)

        return pi_annual.values / self.trading_days
