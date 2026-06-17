"""
Phase 1 — Universe construction → Assets.csv

Steps:
  1. S&P500: Wikipedia 구성종목 → yfinance 시총 조회 → 섹터별 상/중/하 3개 선택
  2. KOSPI200: pykrx 구성종목 → 시총 조회 → 섹터별 상위 3개 선택
  3. Fixed ETF/Bond/Index 자산 추가
  4. 통합 Assets.csv 저장

Output columns:
  ticker, name, asset_type, sector, industry, market,
  is_active, benchmark, market_cap, bond_yield, duration
"""

import json
import logging
import time
from pathlib import Path

import pandas as pd
import yfinance as yf
from pykrx import stock as krx
from tqdm import tqdm

from collectors.checkpoint import Checkpoint
from config.universe import ( 
    BOND_ETFS, BOND_META, COMMODITY_ETFS, INDEX_ETFS_KR,
    INDEX_ETFS_US, KOSPI_SELECT, SP500_SELECT, YFINANCE_DELAY, PYKRX_DELAY,
)

log = logging.getLogger(__name__)

_ROOT      = Path(__file__).parent.parent
FINAL      = _ROOT / "data" / "final"
_MCAP_CACHE = _ROOT / "data" / "raw" / "mcap_cache.json"  # 중간 저장용


# ── S&P 500 ───────────────────────────────────────────────────────────────────

def _fetch_sp500_wiki() -> pd.DataFrame:
    log.info("Wikipedia에서 S&P500 구성종목 수집 중...")
    # pandas 기본 User-Agent는 Wikipedia에서 403 차단 → 브라우저로 위장
    import requests, io
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/124.0 Safari/537.36"}
    resp = requests.get("https://en.wikipedia.org/wiki/List_of_S%26P_500_companies", headers=headers, timeout=20)
    resp.raise_for_status()
    tables = pd.read_html(io.StringIO(resp.text), attrs={"id": "constituents"})
    df = tables[0][["Symbol", "Security", "GICS Sector", "GICS Sub-Industry"]].copy()
    df.columns = ["ticker", "name", "sector", "industry"]
    df["ticker"] = df["ticker"].str.replace(".", "-", regex=False)
    return df


def _fetch_market_caps_us(tickers: list[str]) -> dict[str, float]:
    # 중간 저장 캐시 로드 (재시작 시 이어서 진행)
    _MCAP_CACHE.parent.mkdir(parents=True, exist_ok=True)
    caps: dict[str, float] = {}
    if _MCAP_CACHE.exists():
        caps = json.loads(_MCAP_CACHE.read_text(encoding="utf-8"))
        log.info(f"시총 캐시 로드: {len(caps)}개 (총 {len(tickers)}개 중)")

    remaining = [t for t in tickers if t not in caps]
    if not remaining:
        return {t: caps.get(t, 0) for t in tickers}

    with tqdm(
        remaining,
        desc="Phase 1 | S&P500 시총 조회",
        unit="ticker",
        colour="green",
        bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} ({percentage:.0f}%) [{elapsed}<{remaining}]",
    ) as pbar:
        for i, t in enumerate(pbar, 1):
            pbar.set_postfix(ticker=t, refresh=False)
            try:
                info = yf.Ticker(t).fast_info
                caps[t] = getattr(info, "market_cap", 0) or 0
            except Exception:
                caps[t] = 0
            # 10개마다 중간 저장
            if i % 10 == 0:
                _MCAP_CACHE.write_text(json.dumps(caps), encoding="utf-8")
            time.sleep(YFINANCE_DELAY)

    _MCAP_CACHE.write_text(json.dumps(caps), encoding="utf-8")
    return caps


def _select_sp500(df: pd.DataFrame, caps: dict, cfg: dict) -> pd.DataFrame:
    """섹터별 상/중/하 N개 선택 (시총 기준)."""
    df = df.copy()
    df["market_cap"] = df["ticker"].map(caps).fillna(0) 
    result = [] 
    for sector, grp in df.groupby("sector"):
        g = grp.sort_values("market_cap", ascending=False).reset_index(drop=True)
        n = len(g)
        top_n, mid_n, bot_n = cfg["top"], cfg["mid"], cfg["bottom"]

        idx = set(range(min(top_n, n)))                              # 상위
        idx.update(range(max(0, n - bot_n), n))                      # 하위
        mid_c = n // 2
        idx.update(range(max(0, mid_c - mid_n // 2),
                         min(n, mid_c - mid_n // 2 + mid_n)))         # 중위

        selected = g.iloc[sorted(idx)].copy()

        def _tier(i: int) -> str:
            if i < top_n:
                return "top"
            if i >= n - bot_n:
                return "bottom"
            return "mid"

        selected["rank_tier"] = [_tier(i) for i in selected.index]
        result.append(selected)
    return pd.concat(result, ignore_index=True)


# ── KOSPI 200 ──────────────────────────────────────────────────────────────────

def _fetch_kospi200() -> pd.DataFrame:
    """Wikipedia KOSPI200 구성종목(섹터 포함) + FinanceDataReader 시총 결합.
    S&P500과 동일한 방식 — Wikipedia 테이블 인덱스 2번이 200개 종목 리스트."""
    import FinanceDataReader as fdr, io
    import requests as _req

    # ① Wikipedia에서 종목 + GICS 섹터
    log.info("Wikipedia에서 KOSPI200 구성종목 수집 중...")
    headers = {"User-Agent": "Mozilla/5.0"}
    resp = _req.get("https://en.wikipedia.org/wiki/KOSPI_200", headers=headers, timeout=20)
    resp.raise_for_status()
    tables = pd.read_html(io.StringIO(resp.text))
    wiki = tables[2][["Company", "Symbol", "GICS Sector"]].copy()
    wiki.columns = ["name", "ticker", "sector"]
    wiki["ticker"]   = wiki["ticker"].astype(str).str.zfill(6)   # 6자리 코드로 통일
    wiki["industry"] = wiki["sector"]

    # ② FinanceDataReader에서 시총
    log.info("FinanceDataReader에서 KOSPI 시총 수집 중...")
    fdr_df = fdr.StockListing("KOSPI")
    fdr_df = fdr_df.rename(columns={"Code": "ticker", "Marcap": "market_cap"})
    fdr_df["market_cap"] = pd.to_numeric(fdr_df["market_cap"], errors="coerce").fillna(0)
    cap_map = fdr_df.set_index("ticker")["market_cap"].to_dict()

    wiki["market_cap"] = wiki["ticker"].map(cap_map).fillna(0)
    log.info(f"KOSPI200 수집: {len(wiki)}개 / {wiki['sector'].nunique()}개 섹터")
    return wiki[["ticker", "name", "sector", "industry", "market_cap"]]


def _select_kospi200(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    result = []
    for sector, grp in df.groupby("sector"):
        g = grp.sort_values("market_cap", ascending=False)
        selected = g.head(cfg["top"]).copy()
        selected["rank_tier"] = "top"
        result.append(selected)
    return pd.concat(result, ignore_index=True)


# ── Fixed assets ───────────────────────────────────────────────────────────────

def _fixed_assets() -> list[dict]:
    rows: list[dict] = []

    for t in COMMODITY_ETFS:
        rows.append(dict(ticker=t, name=t, asset_type="etf",
                         sector="Commodities", industry="Commodities",
                         market="US", is_active=True, benchmark="SPY",
                         market_cap=None, bond_yield=None, duration=None))

    for t in BOND_ETFS:
        meta = BOND_META.get(t, {})
        rows.append(dict(ticker=t, name=t, asset_type="bond_proxy",
                         sector="Fixed Income", industry=meta.get("category", "Bond"),
                         market="US", is_active=True, benchmark="IEF",
                         market_cap=None, bond_yield=None,
                         duration=meta.get("duration")))

    for t in INDEX_ETFS_US:
        rows.append(dict(ticker=t, name=t, asset_type="etf",
                         sector="Index", industry="Broad Market",
                         market="US", is_active=True, benchmark="SPY",
                         market_cap=None, bond_yield=None, duration=None))

    for t in INDEX_ETFS_KR:
        rows.append(dict(ticker=t, name="KODEX 200", asset_type="etf",
                         sector="Index", industry="Broad Market",
                         market="KR", is_active=True, benchmark="069500",
                         market_cap=None, bond_yield=None, duration=None))

    return rows


# ── Entry point ────────────────────────────────────────────────────────────────

def run(ckpt: Checkpoint):
    phase = "phase_1_assets"
    if ckpt.is_done(phase):
        log.info("Phase 1 이미 완료 — 건너뜀")
        return

    ckpt.mark_in_progress(phase)
    FINAL.mkdir(parents=True, exist_ok=True)

    # S&P500
    sp500_raw = _fetch_sp500_wiki()
    log.info(f"S&P500 raw: {len(sp500_raw)}개 / {sp500_raw['sector'].nunique()}개 섹터")

    log.info("S&P500 시총 조회 중 (약 5-10분 소요)...")
    caps = _fetch_market_caps_us(sp500_raw["ticker"].tolist())

    sp500_sel = _select_sp500(sp500_raw, caps, SP500_SELECT)
    log.info(f"S&P500 선택: {len(sp500_sel)}개")

    us_stocks = [
        dict(ticker=r["ticker"], name=r["name"], asset_type="stock",
             sector=r["sector"], industry=r["industry"], market="US",
             is_active=True, benchmark="SPY",
             market_cap=r["market_cap"], bond_yield=None, duration=None)
        for _, r in sp500_sel.iterrows()
    ]

    # KOSPI200
    kr_raw  = _fetch_kospi200()
    log.info(f"KOSPI200 raw: {len(kr_raw)}개")
    kr_sel  = _select_kospi200(kr_raw, KOSPI_SELECT)
    log.info(f"KOSPI200 선택: {len(kr_sel)}개")

    kr_stocks = [
        dict(ticker=r["ticker"], name=r["name"], asset_type="stock",
             sector=r["sector"], industry=r["industry"], market="KR",
             is_active=True, benchmark="069500",
             market_cap=r["market_cap"], bond_yield=None, duration=None)
        for _, r in kr_sel.iterrows()
    ]

    # 통합
    all_rows = us_stocks + kr_stocks + _fixed_assets()
    df = pd.DataFrame(all_rows).drop_duplicates(subset="ticker")

    out = FINAL / "Assets.csv"
    df.to_csv(out, index=False, encoding="utf-8-sig")
    log.info(f"Assets.csv 저장: {len(df)}개 자산 → {out}")

    ckpt.mark_done(phase)
