"""
Phase 2 — Daily OHLCV collection → Prices.csv, Volume.csv

Strategy:
  - US (yfinance): 티커별 raw CSV를 data/raw/prices_us/ 에 저장
  - KR (pykrx)  : 티커별 raw CSV를 data/raw/prices_kr/ 에 저장
  - 재시작 시 raw 파일이 있는 티커는 다운로드 생략 (resume)
  - 최종 Prices.csv / Volume.csv 는 wide format (date × ticker)
  - 거래일 불일치(US/KR 공휴일) → ffill 처리, 거래량 NaN → 0

Output:
  data/final/Prices.csv  — 종가(adj close), date × ticker
  data/final/Volume.csv  — 거래량,          date × ticker
"""

import logging
import time
from pathlib import Path

import pandas as pd
import yfinance as yf
import FinanceDataReader as fdr
from tqdm import tqdm

from collectors.checkpoint import Checkpoint
from config.universe import START_DATE, END_DATE, YFINANCE_DELAY, PYKRX_DELAY

log = logging.getLogger(__name__)

_ROOT  = Path(__file__).parent.parent
RAW_US = _ROOT / "data" / "raw" / "prices_us"
RAW_KR = _ROOT / "data" / "raw" / "prices_kr"
FINAL  = _ROOT / "data" / "final"


# ── Collectors ────────────────────────────────────────────────────────────────

def _collect_us(ticker: str, start: str = None, end: str = None) -> tuple[pd.Series, pd.Series]:
    df = yf.download(
        ticker, start=start or START_DATE, end=end or END_DATE,
        auto_adjust=True, progress=False,
    )
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    if df.empty:
        return pd.Series(dtype=float, name=ticker), pd.Series(dtype=float, name=ticker)
    return df["Close"].rename(ticker), df["Volume"].rename(ticker)


def _collect_kr(ticker: str, start: str = None, end: str = None) -> tuple[pd.Series, pd.Series]:
    # pykrx → FinanceDataReader 대체 (KRX API 정책 변경으로 pykrx 사용 불가)
    df = fdr.DataReader(ticker, start=start or START_DATE, end=end or END_DATE)
    if df.empty:
        return pd.Series(dtype=float, name=ticker), pd.Series(dtype=float, name=ticker)
    close  = df["Close"].rename(ticker)
    volume = df["Volume"].rename(ticker)
    close.index  = pd.to_datetime(close.index)
    volume.index = pd.to_datetime(volume.index)
    return close, volume


# ── Raw file I/O ──────────────────────────────────────────────────────────────

def _save_raw(path: Path, close: pd.Series, volume: pd.Series):
    pd.DataFrame({"close": close, "volume": volume}).to_csv(path, encoding="utf-8-sig")


def _load_raw(path: Path) -> tuple[pd.Series, pd.Series]:
    df = pd.read_csv(path, index_col=0, parse_dates=True)
    ticker = path.stem
    return df["close"].rename(ticker), df["volume"].rename(ticker)


# ── Download loop (with resume) ───────────────────────────────────────────────

def _download_batch(
    tickers: list[str],
    raw_dir: Path,
    done_set: set,
    collector_fn,
    delay: float,
    ckpt: Checkpoint,
    ckpt_group: str,
) -> tuple[dict, dict]:
    closes, volumes = {}, {}

    # 캐시된 것 먼저 로드
    for t in tickers:
        raw_path = raw_dir / f"{t}.csv"
        if t in done_set and raw_path.exists():
            c, v = _load_raw(raw_path)
            closes[t] = c
            volumes[t] = v

    remaining = [t for t in tickers if t not in done_set]
    log.info(f"  캐시: {len(done_set)}개 | 신규 다운로드: {len(remaining)}개")

    market = "US" if "us" in ckpt_group else "KR"
    with tqdm(
        remaining, desc=f"Phase 2 | {market} 가격",
        unit="ticker", colour="green" if market == "US" else "cyan",
        bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} ({percentage:.0f}%) [{elapsed}<{remaining}]",
    ) as pbar:
        for t in pbar:
            pbar.set_postfix(ticker=t, refresh=False)
            try:
                close, volume = collector_fn(t)
                if not close.empty:
                    _save_raw(raw_dir / f"{t}.csv", close, volume)
                    closes[t]  = close
                    volumes[t] = volume
                ckpt.add_ticker(ckpt_group, t)
            except Exception as e:
                log.warning(f"  {t} 실패: {e}")
            time.sleep(delay)

    return closes, volumes


# ── Entry point ────────────────────────────────────────────────────────────────

def run(ckpt: Checkpoint):
    phase = "phase_2_prices"
    if ckpt.is_done(phase):
        log.info("Phase 2 이미 완료 — 건너뜀")
        return

    ckpt.mark_in_progress(phase)
    RAW_US.mkdir(parents=True, exist_ok=True)
    RAW_KR.mkdir(parents=True, exist_ok=True)
    FINAL.mkdir(parents=True, exist_ok=True)

    assets    = pd.read_csv(FINAL / "Assets.csv")
    us_tickers = assets[assets["market"] == "US"]["ticker"].tolist()
    kr_tickers = assets[assets["market"] == "KR"]["ticker"].tolist()

    log.info(f"=== US 가격 수집 ({len(us_tickers)}개) ===")
    close_us, vol_us = _download_batch(
        us_tickers, RAW_US,
        ckpt.get_done_tickers("prices_us"),
        _collect_us, YFINANCE_DELAY, ckpt, "prices_us",
    )

    log.info(f"=== KR 가격 수집 ({len(kr_tickers)}개) ===")
    close_kr, vol_kr = _download_batch(
        kr_tickers, RAW_KR,
        ckpt.get_done_tickers("prices_kr"),
        _collect_kr, PYKRX_DELAY, ckpt, "prices_kr",
    )

    # ── 병합 및 저장 ──────────────────────────────────────────────────────────
    log.info("Prices.csv / Volume.csv 생성 중...")

    prices_df = pd.DataFrame({**close_us, **close_kr}).sort_index()
    volume_df = pd.DataFrame({**vol_us,   **vol_kr  }).sort_index()

    prices_df = prices_df.ffill()      # 공휴일 갭 채우기
    volume_df = volume_df.fillna(0)    # 거래 없는 날 → 0

    prices_df.index.name = "date"
    volume_df.index.name = "date"

    prices_df.to_csv(FINAL / "Prices.csv",  encoding="utf-8-sig")
    volume_df.to_csv(FINAL / "Volume.csv",  encoding="utf-8-sig")
    log.info(f"Prices.csv {prices_df.shape} / Volume.csv {volume_df.shape} 저장 완료")

    ckpt.mark_done(phase)


# ── Incremental update ─────────────────────────────────────────────────────────

def _append_raw(path: Path, new_close: pd.Series, new_volume: pd.Series):
    """기존 raw CSV에 새 데이터를 append하고 중복 제거."""
    if path.exists():
        old_c, old_v = _load_raw(path)
        new_close  = pd.concat([old_c,  new_close ]).loc[lambda s: ~s.index.duplicated(keep="last")].sort_index()
        new_volume = pd.concat([old_v,  new_volume]).loc[lambda s: ~s.index.duplicated(keep="last")].sort_index()
    _save_raw(path, new_close, new_volume)


def run_update(update_start: str, update_end: str):
    """
    update_start ~ update_end 기간 데이터만 다운로드해서
    raw CSV에 append → Prices.csv / Volume.csv 재생성.
    """
    assets     = pd.read_csv(FINAL / "Assets.csv")
    us_tickers = assets[assets["market"] == "US"]["ticker"].tolist()
    kr_tickers = assets[assets["market"] == "KR"]["ticker"].tolist()

    log.info(f"=== US 가격 업데이트 ({update_start} ~ {update_end}, {len(us_tickers)}개) ===")
    for t in tqdm(us_tickers, desc="US 가격 업데이트", colour="green"):
        try:
            c, v = _collect_us(t, start=update_start, end=update_end)
            if not c.empty:
                _append_raw(RAW_US / f"{t}.csv", c, v)
        except Exception as e:
            log.warning(f"  {t} 업데이트 실패: {e}")
        time.sleep(YFINANCE_DELAY)

    log.info(f"=== KR 가격 업데이트 ({update_start} ~ {update_end}, {len(kr_tickers)}개) ===")
    for t in tqdm(kr_tickers, desc="KR 가격 업데이트", colour="cyan"):
        try:
            c, v = _collect_kr(t, start=update_start, end=update_end)
            if not c.empty:
                _append_raw(RAW_KR / f"{t}.csv", c, v)
        except Exception as e:
            log.warning(f"  {t} 업데이트 실패: {e}")
        time.sleep(PYKRX_DELAY)

    # raw CSV 전체를 다시 merge → Prices.csv / Volume.csv 재생성
    log.info("Prices.csv / Volume.csv 재생성 중...")
    closes, volumes = {}, {}
    for t in us_tickers:
        p = RAW_US / f"{t}.csv"
        if p.exists():
            c, v = _load_raw(p)
            closes[t]  = c
            volumes[t] = v
    for t in kr_tickers:
        p = RAW_KR / f"{t}.csv"
        if p.exists():
            c, v = _load_raw(p)
            closes[t]  = c
            volumes[t] = v

    prices_df = pd.DataFrame(closes).sort_index().ffill()
    volume_df = pd.DataFrame(volumes).sort_index().fillna(0)
    prices_df.index.name = "date"
    volume_df.index.name = "date"
    prices_df.to_csv(FINAL / "Prices.csv",  encoding="utf-8-sig")
    volume_df.to_csv(FINAL / "Volume.csv",  encoding="utf-8-sig")
    log.info(f"Prices.csv {prices_df.shape} / Volume.csv {volume_df.shape} 재생성 완료")
