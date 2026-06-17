"""
Black-Litterman Lab — Pipeline Entry Point
==========================================

Usage:
    python run.py                   # 최신 데이터로 현재 weights 출력
    python run.py --backtest        # rolling backtest 실행

Do NOT add math logic here.
Math belongs inside the module class implementations.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from bl.backtest import BacktestEngine, BacktestResult
from bl.config import load_config
from bl.metrics import compute_metrics
from bl.pipeline import run_stages
from bl.registry import resolve, DATA_REGISTRY
from bl.types import PipelineOutput
from bl.validators import validate_pipeline_input

# ---------------------------------------------------------------------------
# Import implementation modules so their @register decorators fire.
# ---------------------------------------------------------------------------
import implementations.data.csv                          # noqa: F401
import implementations.covariance.sample                 # noqa: F401
import implementations.covariance.ledoit_wolf            # noqa: F401
import implementations.covariance.ewma                   # noqa: F401
import implementations.prior.market_implied              # noqa: F401
import implementations.views.manual                      # noqa: F401
import implementations.views.momentum                    # noqa: F401
import implementations.views.macro                       # noqa: F401
import implementations.omega.heuristic                   # noqa: F401
import implementations.omega.tau_p_sigma_pt              # noqa: F401
import implementations.omega.idzorek                     # noqa: F401
import implementations.posterior.black_litterman         # noqa: F401
import implementations.posterior.black_litterman_alt     # noqa: F401
import implementations.optimizer.mean_variance           # noqa: F401
import implementations.optimizer.min_variance            # noqa: F401
import implementations.optimizer.risk_parity             # noqa: F401


# ---------------------------------------------------------------------------
# Single-run helpers
# ---------------------------------------------------------------------------

def build_pipeline(config_path: str | Path) -> PipelineOutput:
    cfg    = load_config(config_path)
    loader = resolve(DATA_REGISTRY, cfg.data.source)(**cfg.data.params)
    returns, market_weights, asset_names = loader.load()
    validate_pipeline_input(returns, market_weights)
    return run_stages(cfg, returns, market_weights, asset_names)


def _print_results(result: PipelineOutput, top_n: int) -> None:
    names   = result.asset_names or [str(i) for i in range(len(result.weights))]
    weights = result.weights
    mu_bl   = result.mu_bl
    idx     = np.argsort(weights)[::-1][:top_n]

    print(f"\n{'─'*52}")
    print(f"  Top {top_n} Holdings")
    print(f"{'─'*52}")
    print(f"  {'Ticker':<10} {'Weight':>8}   {'mu_bl (ann%)':>12}")
    print(f"{'─'*52}")
    for i in idx:
        print(f"  {names[i]:<10} {weights[i]:>8.2%}   {mu_bl[i] * 252:>11.2%}")
    print(f"{'─'*52}")
    print(f"  합계        {weights[idx].sum():>8.2%}")
    print(f"{'─'*52}\n")


# ---------------------------------------------------------------------------
# Backtest helpers
# ---------------------------------------------------------------------------

def _print_backtest(result: BacktestResult, risk_free_rate: float = 0.0) -> None:
    if len(result.portfolio_values) < 2:
        print("백테스트 결과가 부족합니다.")
        return

    m = compute_metrics(result, risk_free_rate=risk_free_rate)

    print(f"\n{'─'*52}")
    print(f"  Backtest Result")
    print(f"{'─'*52}")
    print(f"  기간       : {m.start_date} ~ {m.end_date}")
    print(f"  총 수익률  : {m.total_return:>8.2%}")
    print(f"  CAGR       : {m.cagr:>8.2%}")
    print(f"  변동성     : {m.volatility:>8.2%}")
    print(f"  Sharpe     : {m.sharpe:>8.2f}")
    print(f"  Sortino    : {m.sortino:>8.2f}")
    print(f"  최대 낙폭  : {m.max_drawdown:>8.2%}")
    print(f"  Calmar     : {m.calmar:>8.2f}")
    print(f"  리밸런싱   : {m.num_rebalances}회")
    print(f"{'─'*52}\n")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Run BL pipeline")
    parser.add_argument("--config",   type=str, default="configs/base.yaml")
    parser.add_argument("--backtest", action="store_true", help="rolling backtest 실행")
    args = parser.parse_args()

    config_path = Path(args.config)
    if not config_path.exists():
        print(f"Config file not found: {config_path}", file=sys.stderr)
        sys.exit(1)

    cfg = load_config(config_path)

    if args.backtest:
        print("Backtest 실행 중...")
        engine = BacktestEngine(cfg)
        result = engine.run()
        macro_path = Path(cfg.prior.params.get("macro_path", ""))
        if macro_path.exists():
            rf = float(pd.read_csv(macro_path)["fed_funds_rate"].dropna().iloc[-1]) / 100
        else:
            rf = float(cfg.prior.params.get("risk_free_rate", 0.0))
        _print_backtest(result, risk_free_rate=rf)
    else:
        result = build_pipeline(config_path)
        _print_results(result, cfg.output.top_n)


if __name__ == "__main__":
    main()