from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class ModuleConfig:
    """Config block for a single pipeline module."""
    method: str
    params: dict[str, Any] = field(default_factory=dict)


@dataclass
class DataConfig:
    source: str = "csv"
    params: dict[str, Any] = field(default_factory=dict)


@dataclass
class BacktestConfig:
    start_date: str = ""
    end_date: str = ""
    rebalance_freq: str = "monthly"
    lookback: int = 252
    params: dict[str, Any] = field(default_factory=dict)


@dataclass
class OutputConfig:
    top_n: int = 20


@dataclass
class PipelineConfig:
    covariance: ModuleConfig
    prior:      ModuleConfig
    views:      ModuleConfig
    omega:      ModuleConfig
    posterior:  ModuleConfig
    optimizer:  ModuleConfig
    data:       DataConfig      = field(default_factory=DataConfig)
    backtest:   BacktestConfig  = field(default_factory=BacktestConfig)
    output:     OutputConfig    = field(default_factory=OutputConfig)


# ---------------------------------------------------------------------------
# Loader
# ---------------------------------------------------------------------------

def _parse_module(raw: dict) -> ModuleConfig:
    return ModuleConfig(
        method=raw["method"],
        params=raw.get("params") or {},
    )


def load_config(path: str | Path) -> PipelineConfig:
    """
    Load a YAML config file and return a PipelineConfig dataclass.

    Parameters
    ----------
    path : path to configs/base.yaml (or any override config)

    Returns
    -------
    PipelineConfig
    """
    with open(path, encoding="utf-8") as f:
        raw: dict = yaml.safe_load(f)

    data_raw     = raw.get("data", {})
    backtest_raw = raw.get("backtest", {})

    return PipelineConfig(
        covariance=_parse_module(raw["covariance"]),
        prior=     _parse_module(raw["prior"]),
        views=     _parse_module(raw["views"]),
        omega=     _parse_module(raw["omega"]),
        posterior= _parse_module(raw["posterior"]),
        optimizer= _parse_module(raw["optimizer"]),
        data=DataConfig(
            source=data_raw.get("source", "csv"),
            params=data_raw.get("params") or {},
        ),
        backtest=BacktestConfig(
            start_date=    backtest_raw.get("start_date", ""),
            end_date=      backtest_raw.get("end_date", ""),
            rebalance_freq=backtest_raw.get("rebalance_freq", "monthly"),
            lookback=      backtest_raw.get("lookback", 252),
            params=        backtest_raw.get("params") or {},
        ),
        output=OutputConfig(
            top_n=raw.get("output", {}).get("top_n", 20),
        ),
    )
