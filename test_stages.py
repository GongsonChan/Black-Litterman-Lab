"""
Stage 옵션 전체 테스트 스크립트.

Usage:
    python -u test_stages.py
    python -u test_stages.py --config configs/base.yaml

각 stage의 모든 method를 순서대로 실행하고 통과/실패를 리포트.
한 stage만 바꾸고 나머지는 base.yaml 기본값 유지.
"""

from __future__ import annotations

import argparse
import copy
import sys
import time
import traceback
from pathlib import Path

import numpy as np

# 구현체 등록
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

from bl.config import load_config, ModuleConfig
from bl.pipeline import run_stages
from bl.registry import resolve, DATA_REGISTRY
from bl.validators import validate_pipeline_input


def p(*args, **kwargs):
    print(*args, **kwargs, flush=True)


def _load_data(cfg):
    loader = resolve(DATA_REGISTRY, cfg.data.source)(**cfg.data.params)
    returns, market_weights, asset_names = loader.load()
    validate_pipeline_input(returns, market_weights)
    return returns, market_weights, asset_names


def _run_case(cfg, returns, market_weights, asset_names, stage, method, params):
    cfg2 = copy.deepcopy(cfg)
    setattr(cfg2, stage, ModuleConfig(method=method, params=params))
    return run_stages(cfg2, returns, market_weights, asset_names)


def _print_top5(out, asset_names, name_map):
    idx = np.argsort(out.weights)[::-1][:5]
    for i in idx:
        t    = asset_names[i]
        name = str(name_map.get(t, ""))[:18]
        p(f"       {t:<8} {name:<19} {out.weights[i]:>7.2%}")


def _load_name_map(assets_path):
    import pandas as pd
    path = Path(assets_path)
    if not path.exists():
        return {}
    df = pd.read_csv(path, usecols=["ticker", "name"], dtype=str)
    return df.set_index("ticker")["name"].to_dict()


def _build_test_cases(cfg):
    macro_path  = cfg.data.params.get("macro_path",  "../Data_collector/data/final/macro.csv")
    assets_path = cfg.data.params.get("assets_path", "../Data_collector/data/final/Assets.csv")

    return [
        ("covariance", "sample",       {}),
        ("covariance", "ledoit_wolf",  {}),
        ("covariance", "ewma",         {"lam": 0.94}),

        ("views", "manual",    cfg.views.params),
        ("views", "momentum",  {"lookback": 252, "n_views": 5, "decay_factor": 0.3}),
        ("views", "macro",     {
            "macro_path":   macro_path,
            "assets_path":  assets_path,
            "rate_series":  "us_10y",
            "short_window": 20,
            "long_window":  60,
            "trading_days": 252,
            "sector_views": {
                "Financials":             {"bias":  1, "size": 0.02},
                "Information Technology": {"bias": -1, "size": 0.02},
            },
        }),

        ("omega", "proportional", {"tau": 0.05}),
        ("omega", "heuristic",    {"variance": 0.0001}),
        ("omega", "idzorek",      {"tau": 0.05, "confidences": [0.7, 0.5]}),

        ("posterior", "black_litterman",     {"tau": 0.05}),
        ("posterior", "black_litterman_alt", {"tau": 0.05}),

        ("optimizer", "mean_variance", {"risk_aversion": 2.5}),
        ("optimizer", "min_variance",  {}),
        ("optimizer", "risk_parity",   {}),
    ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/base.yaml")
    args = parser.parse_args()

    config_path = Path(args.config)
    if not config_path.exists():
        p(f"Config 파일 없음: {config_path}", file=sys.stderr)
        sys.exit(1)

    cfg = load_config(config_path)

    p("\n데이터 로딩 중...")
    t0 = time.time()
    returns, market_weights, asset_names = _load_data(cfg)
    p(f"  자산: {len(asset_names)}개 | 기간: {returns.shape[0]}일 | {time.time()-t0:.1f}s\n")

    assets_path = cfg.data.params.get("assets_path", "")
    name_map    = _load_name_map(assets_path)

    test_cases = _build_test_cases(cfg)
    total      = len(test_cases)
    results: list[tuple[str, str, bool, str, float]] = []

    W = 60
    for n, (stage, method, params) in enumerate(test_cases, 1):
        p(f"{'─'*W}")
        p(f"  [{n:2d}/{total}] {stage}  →  {method}")
        p(f"{'─'*W}")
        t1 = time.time()
        try:
            out     = _run_case(cfg, returns, market_weights, asset_names, stage, method, params)
            elapsed = time.time() - t1
            results.append((stage, method, True, "", elapsed))
            p(f"  OK  ({elapsed:.1f}s)   top 5:")
            _print_top5(out, asset_names, name_map)
        except Exception as e:
            elapsed = time.time() - t1
            msg = str(e).split("\n")[0][:50]
            results.append((stage, method, False, msg, elapsed))
            p(f"  FAIL ({elapsed:.1f}s): {msg}")

    p(f"\n{'═'*W}")
    p(f"  최종 결과")
    p(f"{'═'*W}")
    p(f"  {'':6} {'Stage':<14} {'Method':<22} {'결과':<6} {'소요'}")
    p(f"{'─'*W}")
    for n, (stage, method, ok, err, elapsed) in enumerate(results, 1):
        status = "OK  " if ok else "FAIL"
        p(f"  [{n:2d}/{total}] {stage:<14} {method:<22} {status}  {elapsed:.1f}s")

    passed     = sum(1 for *_, ok, _, _ in results if ok)
    total_time = sum(e for *_, e in results)
    p(f"{'─'*W}")
    p(f"  통과: {passed}/{total}   총 소요: {total_time:.1f}s\n")

    failed = [(s, m, e) for s, m, ok, e, _ in results if not ok]
    if failed:
        p("  ── 실패 traceback ──────────────────────────────")
        for stage, method, params in test_cases:
            if any(s == stage and m == method for s, m, ok, _, _ in results if not ok):
                try:
                    _run_case(cfg, returns, market_weights, asset_names, stage, method, params)
                except Exception:
                    p(f"\n  [{stage}] {method}:")
                    traceback.print_exc()
    else:
        p("  전체 통과!")


if __name__ == "__main__":
    main()