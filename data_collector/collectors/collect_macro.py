"""
Phase 3b — Macro / interest rate data → macro.csv

FRED API를 통해 금리/스프레드 시계열 수집.
  DFF          - Federal Funds Rate (일별)
  DGS2         - 미국 2년 국채 수익률
  DGS10        - 미국 10년 국채 수익률
  DGS30        - 미국 30년 국채 수익률
  BAMLH0A0HYM2 - ICE BofA HY Index OAS (HYG 수익률 proxy)
  BAMLC0A0CM   - ICE BofA IG Index OAS (LQD 수익률 proxy)

채권 ETF의 bond_yield 업데이트:
  수집 후 TLT/IEF → DGS 시리즈, LQD → ig_spread, HYG → hy_spread 를
  Fundamentals.csv 의 bond_yield 컬럼에 back-fill.

.env 키: FRED
"""

import logging
import os
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from tqdm import tqdm

from collectors.checkpoint import Checkpoint
from config.universe import START_DATE, END_DATE, FRED_SERIES

load_dotenv()
log   = logging.getLogger(__name__)
_ROOT = Path(__file__).parent.parent
FINAL = _ROOT / "data" / "final"

# bond ETF → FRED series 매핑
_ETF_TO_FRED = {
    "TLT": "us_30y",
    "IEF": "us_10y",
    "LQD": "ig_spread",
    "HYG": "hy_spread",
}


def _fetch_fred(series_id: str, api_key: str, start: str, end: str) -> pd.Series:
    from fredapi import Fred
    fred = Fred(api_key=api_key)
    s = fred.get_series(series_id, observation_start=start, observation_end=end)
    s.index = pd.to_datetime(s.index)
    s.name = series_id
    return s


def _update_bond_yield(macro: pd.DataFrame): 
    """Fundamentals.csv 의 bond_yield 컬럼을 macro 시계열로 채움."""
    funda_path = FINAL / "Fundamentals.csv"
    if not funda_path.exists():
        log.warning("Fundamentals.csv 없음 — bond_yield 업데이트 생략")
        return

    funda = pd.read_csv(funda_path, parse_dates=["date"])
    macro_idx = macro.copy()
    macro_idx.index = pd.to_datetime(macro_idx.index)

    for etf, col in _ETF_TO_FRED.items():
        if col not in macro.columns:
            continue
        mask = funda["ticker"] == etf
        if not mask.any():
            continue
        dates = funda.loc[mask, "date"]
        filled = dates.map(lambda d: (
            macro_idx[col].asof(d) if d in macro_idx.index or d >= macro_idx.index.min()
            else None
        ))
        funda.loc[mask, "bond_yield"] = filled.values

    funda.to_csv(funda_path, index=False, encoding="utf-8-sig")
    log.info("Fundamentals.csv bond_yield 업데이트 완료")


def run(ckpt: Checkpoint):
    phase = "phase_3_macro"
    if ckpt.is_done(phase):
        log.info("Phase 3b 이미 완료 — 건너뜀")
        return

    ckpt.mark_in_progress(phase)
    FINAL.mkdir(parents=True, exist_ok=True)

    api_key = os.getenv("FRED", "").strip()
    if not api_key:
        log.warning("FRED API 키 없음 — macro.csv 생략 (대시보드 금리 분석 기능 제한됨)")
        ckpt.mark_done(phase)
        return

    frames: dict[str, pd.Series] = {}
    items = list(FRED_SERIES.items())
    with tqdm(
        items, desc="Phase 3b | FRED 금리",
        unit="series", colour="yellow",
        bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} ({percentage:.0f}%) [{elapsed}<{remaining}]",
    ) as pbar:
        for col_name, series_id in pbar:
            pbar.set_postfix(series=series_id, refresh=False)
            try:
                s = _fetch_fred(series_id, api_key, START_DATE, END_DATE)
                frames[col_name] = s
            except Exception as e:
                log.warning(f"  FRED {series_id} 실패: {e}")

    if not frames:
        log.error("FRED 데이터 전체 실패 — API 키와 네트워크 확인")
        return

    macro = pd.DataFrame(frames)
    macro.index.name = "date"
    macro = macro.ffill()

    macro.to_csv(FINAL / "macro.csv", encoding="utf-8-sig")
    log.info(f"macro.csv 저장: {macro.shape}")

    _update_bond_yield(macro)

    ckpt.mark_done(phase)


# ── Incremental update ─────────────────────────────────────────────────────────

def run_update(update_start: str, update_end: str):
    """macro.csv에 update_start 이후 신규 FRED 데이터 append."""
    api_key = os.getenv("FRED", "").strip()
    if not api_key:
        log.warning("FRED API 키 없음 — macro 업데이트 생략")
        return

    macro_path = FINAL / "macro.csv"
    existing   = pd.read_csv(macro_path, index_col=0, parse_dates=True) if macro_path.exists() else pd.DataFrame()

    frames: dict[str, pd.Series] = {}
    for col_name, series_id in tqdm(FRED_SERIES.items(), desc="FRED 금리 업데이트", colour="yellow"):
        try:
            s = _fetch_fred(series_id, api_key, update_start, update_end)
            frames[col_name] = s
        except Exception as e:
            log.warning(f"  FRED {series_id} 업데이트 실패: {e}")

    if not frames:
        log.warning("새 FRED 데이터 없음 — macro.csv 변경 없음")
        return

    new_data = pd.DataFrame(frames)
    if not existing.empty:
        macro = pd.concat([existing, new_data])
        macro = macro[~macro.index.duplicated(keep="last")].sort_index()
    else:
        macro = new_data

    macro.index.name = "date"
    macro = macro.ffill()
    macro.to_csv(macro_path, encoding="utf-8-sig")
    log.info(f"macro.csv 업데이트 완료: {macro.shape}")

    _update_bond_yield(macro)
