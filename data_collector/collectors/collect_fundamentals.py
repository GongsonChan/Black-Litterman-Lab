"""
Phase 3 — Fundamentals collection → Fundamentals.csv

소스별 역할:
  US stocks  : yfinance.info(스냅샷) + quarterly_income_stmt/balance_sheet(분기)
  KR stocks  : pykrx(PER·PBR·EPS·DIV·시총) + DART(매출·순이익·자본·부채 → ROE·성장률·D/E)
  Bond ETFs  : yfinance(AUM, 배당수익률, SEC yield) + BOND_META(duration)
  ETFs       : yfinance(AUM, 배당수익률)

최종 컬럼 (US·KR 완전 정렬):
  date, ticker, market_cap, pe_ratio, pb_ratio, roe,
  dividend_yield, eps, revenue_growth, debt_to_equity,
  bond_yield, duration
"""

import logging
import os
import time
from pathlib import Path

import pandas as pd
import yfinance as yf
import FinanceDataReader as fdr
from dotenv import load_dotenv
from tqdm import tqdm

from collectors.checkpoint import Checkpoint
from collectors.collect_dart import DartClient
from config.universe import (
    BOND_ETFS, BOND_META, QUARTERLY_DATES,
    YFINANCE_DELAY, PYKRX_DELAY,
)

load_dotenv()
log   = logging.getLogger(__name__)
_ROOT = Path(__file__).parent.parent
FINAL = _ROOT / "data" / "final"

_FINAL_COLS = [
    "date",             # 기준일 (스냅샷 날짜 or 분기말)
    "ticker",           # 종목 코드
    "market_cap",       # 시가총액
    "pe_ratio",         # 주가수익비율 (Price/EPS)
    "pb_ratio",         # 주가순자산비율 (Price/BPS)
    "roe",              # 자기자본이익률 (순이익/자기자본)
    "dividend_yield",   # 배당수익률
    "eps",              # 주당순이익
    "revenue_growth",   # 매출 성장률 (전분기 대비)
    "debt_to_equity",   # 부채비율 (총부채/자기자본)
    "bond_yield",       # 채권 ETF 전용 — 30-day SEC yield (주식은 NaN)
    "duration",         # 채권 ETF 전용 — 듀레이션 단위: 년 (주식은 NaN)
]

_TQDM_FMT = "{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]"


# ── US stocks ─────────────────────────────────────────────────────────────────

def _us_snapshot(ticker: str) -> dict:
    """yfinance trailing-12M 스냅샷 → 단일 row."""
    try:
        fi   = yf.Ticker(ticker).info
        fast = yf.Ticker(ticker).fast_info
        return {
            "date":             pd.Timestamp.today().normalize(),
            "ticker":           ticker,
            "market_cap":       getattr(fast, "market_cap", None),
            "pe_ratio":         fi.get("trailingPE"),
            "pb_ratio":         fi.get("priceToBook"),
            "roe":              fi.get("returnOnEquity"),
            "dividend_yield":   fi.get("dividendYield"),
            "eps":              fi.get("trailingEps"),
            "revenue_growth":   fi.get("revenueGrowth"),
            "debt_to_equity":   fi.get("debtToEquity"),
            "bond_yield":       None,
            "duration":         None,
        }
    except Exception as e:
        log.debug(f"  {ticker} snapshot 실패: {e}")
        return _null_row(ticker)


def _us_quarterly_rows(ticker: str) -> list[dict]:
    """yfinance 분기 재무제표 → 여러 row. 실패해도 스냅샷은 유지."""
    rows: list[dict] = []
    try:
        t       = yf.Ticker(ticker)
        income  = t.quarterly_income_stmt   # rows=지표, cols=날짜
        balance = t.quarterly_balance_sheet

        if income is None or income.empty:
            return rows

        def _get(df, *names):
            for name in names:
                if df is not None and name in df.index:
                    return df.loc[name]
            return None

        rev_s  = _get(income,  "Total Revenue")                              # 매출액
        ni_s   = _get(income,  "Net Income")                                 # 당기순이익
        eps_s  = _get(income,  "Diluted EPS", "Basic EPS")                   # 주당순이익 (희석 우선, 없으면 기본)
        eq_s   = _get(balance, "Stockholders Equity", "Total Equity Gross Minority Interest")  # 자기자본
        debt_s = _get(balance, "Total Debt", "Long Term Debt")               # 총부채 (없으면 장기부채)

        dates = income.columns.sort_values()   # 오래된 것 → 최신 순 정렬
        for i, col in enumerate(dates):
            rev  = float(rev_s[col])  if rev_s  is not None and not pd.isna(rev_s[col])  else None
            ni   = float(ni_s[col])   if ni_s   is not None and not pd.isna(ni_s[col])   else None
            eps  = float(eps_s[col])  if eps_s  is not None and not pd.isna(eps_s[col])  else None
            eq   = float(eq_s[col])   if eq_s   is not None and not pd.isna(eq_s[col])   else None
            debt = float(debt_s[col]) if debt_s is not None and not pd.isna(debt_s[col]) else None

            # 전분기 대비 매출 성장률
            rev_prev = None
            if rev_s is not None and i > 0:
                prev_col = dates[i - 1]
                if not pd.isna(rev_s[prev_col]):
                    rev_prev = float(rev_s[prev_col])
            rev_growth = (
                (rev - rev_prev) / abs(rev_prev)
                if rev and rev_prev and rev_prev != 0 else None
            )

            roe = (ni / eq   if ni and eq   and eq   != 0 else None)
            de  = (debt / eq if debt and eq and eq != 0 else None)

            rows.append({
                "date":             pd.Timestamp(col).normalize(),
                "ticker":           ticker,
                "market_cap":       None,
                "pe_ratio":         None,
                "pb_ratio":         None,
                "roe":              roe,
                "dividend_yield":   None,
                "eps":              eps,
                "revenue_growth":   rev_growth,
                "debt_to_equity":   de,
                "bond_yield":       None,
                "duration":         None,
            })
    except Exception as e:
        log.debug(f"  {ticker} 분기 재무 실패: {e}")
    return rows


def _collect_us_stocks(tickers: list[str], done: set, ckpt: Checkpoint) -> list[dict]:
    rows: list[dict] = []
    remaining = [t for t in tickers if t not in done]
    log.info(f"US stocks: 캐시 {len(done)}개 | 신규 {len(remaining)}개")

    with tqdm(
        remaining, desc="Phase 3 | US stocks",
        unit="ticker", colour="green", bar_format=_TQDM_FMT,
    ) as pbar:
        for t in pbar:
            pbar.set_postfix(ticker=t, refresh=False)
            rows.append(_us_snapshot(t))
            rows.extend(_us_quarterly_rows(t))
            ckpt.add_ticker("funda_us", t)
            time.sleep(YFINANCE_DELAY)

    return rows


# ── Bond ETFs ─────────────────────────────────────────────────────────────────

def _collect_bonds(tickers: list[str], done: set, ckpt: Checkpoint) -> list[dict]:
    rows: list[dict] = []
    remaining = [t for t in tickers if t not in done]

    with tqdm(
        remaining, desc="Phase 3 | Bond ETFs",
        unit="ticker", colour="yellow", bar_format=_TQDM_FMT,
    ) as pbar:
        for t in pbar:
            pbar.set_postfix(ticker=t, refresh=False)
            try:
                fi   = yf.Ticker(t).info
                meta = BOND_META.get(t, {})
                bond_yield = fi.get("yield") or fi.get("dividendYield")
                rows.append({
                    "date":             pd.Timestamp.today().normalize(),
                    "ticker":           t,
                    "market_cap":       fi.get("totalAssets"),
                    "pe_ratio":         None,
                    "pb_ratio":         None,
                    "roe":              None,
                    "dividend_yield":   fi.get("dividendYield"),
                    "eps":              None,
                    "revenue_growth":   None,
                    "debt_to_equity":   None,
                    "bond_yield":       bond_yield,
                    "duration":         meta.get("duration"),
                })
            except Exception as e:
                log.warning(f"  {t} bond 실패: {e}")
            ckpt.add_ticker("funda_us", t)
            time.sleep(YFINANCE_DELAY)

    return rows


# ── Other ETFs (commodity / index) ────────────────────────────────────────────

def _collect_etfs(tickers: list[str], done: set, ckpt: Checkpoint) -> list[dict]:
    rows: list[dict] = []
    remaining = [t for t in tickers if t not in done]

    with tqdm(
        remaining, desc="Phase 3 | ETFs",
        unit="ticker", colour="blue", bar_format=_TQDM_FMT,
    ) as pbar:
        for t in pbar:
            pbar.set_postfix(ticker=t, refresh=False)
            try:
                fi = yf.Ticker(t).info
                rows.append({
                    "date":             pd.Timestamp.today().normalize(),
                    "ticker":           t,
                    "market_cap":       fi.get("totalAssets"),
                    "pe_ratio":         None,
                    "pb_ratio":         None,
                    "roe":              None,
                    "dividend_yield":   fi.get("dividendYield"),
                    "eps":              None,
                    "revenue_growth":   None,
                    "debt_to_equity":   None,
                    "bond_yield":       None,
                    "duration":         None,
                })
            except Exception as e:
                log.warning(f"  {t} ETF 실패: {e}")
            ckpt.add_ticker("funda_us", t)
            time.sleep(YFINANCE_DELAY)

    return rows


# ── KR stocks : fdr 시총 스냅샷 + DART 재무 ─────────────────────────────────
# pykrx API 정책 변경으로 사용 불가 → FinanceDataReader로 현재 시총만 수집
# pe_ratio / pb_ratio / dividend_yield 는 DART에서 직접 제공하지 않아 NaN

def _kr_cap_snapshot(tickers: list[str]) -> dict[str, float]:
    """FinanceDataReader로 현재 KOSPI 시총 스냅샷."""
    try:
        df = fdr.StockListing("KOSPI")
        df = df.rename(columns={"Code": "ticker", "Marcap": "market_cap"})
        df["market_cap"] = pd.to_numeric(df["market_cap"], errors="coerce").fillna(0)
        return df.set_index("ticker")["market_cap"].to_dict()
    except Exception as e:
        log.warning(f"fdr 시총 조회 실패: {e}")
        return {}


def _merge_kr(dart_rows: list[dict], cap_snap: dict) -> list[dict]:
    """DART 재무지표 + Prices.csv 종가 → PE / PB / EPS / 배당수익률 계산.

    DART fnlttSinglAcnt API는 분기 EPS를 반환하지 않으므로 아래 방식으로 계산:
      shares_approx  = current_market_cap / current_price  (현재 발행주식수 근사)
      EPS            = quarterly_net_income / shares_approx
      BPS            = quarterly_equity    / shares_approx
      PE             = quarter_end_price   / EPS   (= market_cap_q / net_income)
      PB             = quarter_end_price   / BPS   (= market_cap_q / equity)
      DIV            = annual_DPS          / quarter_end_price  (12월 분기만)
    """
    if not dart_rows:
        return []

    # Prices.csv 로드
    prices = pd.DataFrame()
    prices_path = FINAL / "Prices.csv"
    if prices_path.exists():
        prices = pd.read_csv(prices_path, index_col=0, parse_dates=True)

    dart_df = pd.DataFrame(dart_rows).assign(date=lambda d: pd.to_datetime(d["date"]))
    result: list[dict] = []

    for ticker, grp in dart_df.groupby("ticker"):
        grp = grp.sort_values("date")

        # ── 현재 발행주식수 근사 (시총 / 현재가) ──────────────────────────────
        current_mcap  = _to_float(cap_snap.get(ticker))
        shares_approx = None
        if not prices.empty and ticker in prices.columns:
            latest_price = _to_float(prices[ticker].dropna().iloc[-1])
            if current_mcap and latest_price and latest_price != 0:
                shares_approx = current_mcap / latest_price

        for _, d in grp.iterrows():
            date = d["date"]

            # ── 분기말 종가 ────────────────────────────────────────────────
            price = None
            if not prices.empty and ticker in prices.columns:
                col = prices[ticker].dropna()
                if not col.empty and date >= col.index.min():
                    v = col.asof(date)
                    price = float(v) if pd.notna(v) else None

            ni     = _to_float(d.get("net_income"))
            equity = _to_float(d.get("total_equity"))

            # ── EPS = 순이익 / 발행주식수 ──────────────────────────────────
            eps = (ni / shares_approx
                   if ni and shares_approx and shares_approx > 0 else None)

            # ── PE = 종가 / EPS ─────────────────────────────────────────────
            pe_ratio = (price / eps if price and eps and eps != 0 else None)

            # ── PB = 종가 / BPS ─────────────────────────────────────────────
            bps      = (equity / shares_approx
                        if equity and shares_approx and shares_approx > 0 else None)
            pb_ratio = (price / bps if price and bps and bps != 0 else None)

            # ── 배당수익률 = DPS / 종가  (12월 연간만) ─────────────────────
            dps = _to_float(d.get("dps"))
            dividend_yield = (dps / price if dps and price and price != 0 else None)

            # ── 매출 성장률 ─────────────────────────────────────────────────
            prev = grp[grp["date"] < date]
            rev_growth = None
            rv   = _to_float(d.get("revenue"))
            rv_p = _to_float(prev.iloc[-1].get("revenue")) if not prev.empty else None
            if rv and rv_p and rv_p != 0:
                rev_growth = (rv - rv_p) / abs(rv_p)

            result.append({
                "date":             date,
                "ticker":           ticker,
                "market_cap":       current_mcap,
                "pe_ratio":         pe_ratio,
                "pb_ratio":         pb_ratio,
                "roe":              _to_float(d.get("roe")),
                "dividend_yield":   dividend_yield,
                "eps":              eps,
                "revenue_growth":   rev_growth,
                "debt_to_equity":   _to_float(d.get("debt_to_equity")),
                "bond_yield":       None,
                "duration":         None,
            })
    return result


def _to_float(v) -> float | None:
    try:
        return float(v) if v is not None and not (isinstance(v, float) and pd.isna(v)) else None
    except (TypeError, ValueError):
        return None


# ── Entry point ────────────────────────────────────────────────────────────────

def run(ckpt: Checkpoint):
    phase = "phase_3_fundamentals"
    if ckpt.is_done(phase):
        log.info("Phase 3 이미 완료 — 건너뜀")
        return

    ckpt.mark_in_progress(phase)
    FINAL.mkdir(parents=True, exist_ok=True)

    assets     = pd.read_csv(FINAL / "Assets.csv")
    all_rows: list[dict] = []

    done_us = ckpt.get_done_tickers("funda_us")
    done_kr = ckpt.get_done_tickers("funda_kr")

    # ── US ────────────────────────────────────────────────────────────────────
    us_assets = assets[assets["market"] == "US"]
    us_stocks = us_assets[us_assets["asset_type"] == "stock"]["ticker"].tolist()
    us_bonds  = us_assets[us_assets["asset_type"] == "bond_proxy"]["ticker"].tolist()
    us_etfs   = us_assets[us_assets["asset_type"] == "etf"]["ticker"].tolist()

    all_rows.extend(_collect_us_stocks(us_stocks, done_us, ckpt))
    all_rows.extend(_collect_bonds(us_bonds, done_us, ckpt))
    all_rows.extend(_collect_etfs(us_etfs, done_us, ckpt))

    # ── KR : 시총 스냅샷 (fdr) + 재무 (DART) ─────────────────────────────────
    kr_tickers = assets[assets["market"] == "KR"]["ticker"].tolist()
    cap_snap   = _kr_cap_snapshot(kr_tickers)

    dart_rows: list[dict] = []
    dart_key = os.getenv("DART", "").strip()
    if dart_key:
        client   = DartClient(dart_key)
        corp_map = client.build_corp_map(kr_tickers)
        dart_rows = client.collect_all(
            corp_map, QUARTERLY_DATES,
            done_tickers=done_kr,
            add_ticker_fn=lambda t: ckpt.add_ticker("funda_kr", t),
        )
    else:
        log.warning("DART API 키 없음 — KR roe/revenue_growth/debt_to_equity = NaN")

    # ── KR 병합 ────────────────────────────────────────────────────────────────
    all_rows.extend(_merge_kr(dart_rows, cap_snap))

    # ── 저장 ──────────────────────────────────────────────────────────────────
    df = (
        pd.DataFrame(all_rows, columns=_FINAL_COLS)
        .assign(date=lambda d: pd.to_datetime(d["date"]))
        .sort_values(["ticker", "date"])
        .reset_index(drop=True)
    )

    # ── PE ratio 후처리: Prices.csv 종가 / EPS (US·KR 공통) ──────────────────
    prices_path = FINAL / "Prices.csv"
    if prices_path.exists():
        log.info("Prices.csv 로드 → pe_ratio 보완 중...")
        prices = pd.read_csv(prices_path, index_col=0, parse_dates=True)
        pe_missing = df["pe_ratio"].isna() & df["eps"].notna() & (df["eps"] != 0)
        filled = 0
        for idx in df[pe_missing].index:
            ticker = df.at[idx, "ticker"]
            date   = df.at[idx, "date"]
            eps    = df.at[idx, "eps"]
            if ticker not in prices.columns:
                continue
            col = prices[ticker].dropna()
            if col.empty or date < col.index.min():
                continue
            price = col.asof(date)
            if pd.notna(price) and float(eps) != 0:
                df.at[idx, "pe_ratio"] = float(price) / float(eps)
                filled += 1
        log.info(f"pe_ratio 보완: {filled}개 행")
    else:
        log.warning("Prices.csv 없음 — pe_ratio 후처리 생략")

    # ── PB ratio 후처리: PB = PE × ROE (항등식, prices 불필요) ──────────────
    pb_missing = df["pb_ratio"].isna() & df["pe_ratio"].notna() & df["roe"].notna() & (df["roe"] != 0)
    df.loc[pb_missing, "pb_ratio"] = df.loc[pb_missing, "pe_ratio"] * df.loc[pb_missing, "roe"]
    log.info(f"pb_ratio 보완: {pb_missing.sum()}개 행 (PE × ROE)")

    out = FINAL / "Fundamentals.csv"
    df.to_csv(out, index=False, encoding="utf-8-sig")
    log.info(f"Fundamentals.csv 저장: {len(df)} rows, 컬럼={list(df.columns)}")

    ckpt.mark_done(phase)


# ── Incremental update ─────────────────────────────────────────────────────────

def run_update():
    """
    6개월 미만이면 건너뜀.
    이후: US 분기 재무 신규분 + Bond/ETF 스냅샷 + KR DART 신규 분기 수집.
    """
    funda_path = FINAL / "Fundamentals.csv"

    # ── 6개월 컷 ──────────────────────────────────────────────────────────────
    if funda_path.exists():
        last_date    = pd.to_datetime(pd.read_csv(funda_path)["date"].max())
        months_since = (pd.Timestamp.today() - last_date).days / 30
        if months_since < 6:
            log.info(
                f"Fundamentals 마지막 분기: {last_date.date()} "
                f"({months_since:.1f}개월 전) — 6개월 미만, 건너뜀"
            )
            return

    existing = pd.read_csv(funda_path, parse_dates=["date"]) if funda_path.exists() else pd.DataFrame()
    cutoff   = existing["date"].max() if not existing.empty else pd.Timestamp("2000-01-01")

    assets    = pd.read_csv(FINAL / "Assets.csv")
    us_assets = assets[assets["market"] == "US"]
    us_stocks = us_assets[us_assets["asset_type"] == "stock"]["ticker"].tolist()
    us_bonds  = us_assets[us_assets["asset_type"] == "bond_proxy"]["ticker"].tolist()
    us_etfs   = us_assets[us_assets["asset_type"] == "etf"]["ticker"].tolist()
    kr_tickers= assets[assets["market"] == "KR"]["ticker"].tolist()

    all_new_rows: list[dict] = []

    # ── US stocks: cutoff 이후 분기 재무만 ────────────────────────────────────
    log.info(f"=== US stocks 분기 업데이트 ({len(us_stocks)}개) ===")
    for t in tqdm(us_stocks, desc="US stocks 업데이트", colour="green"):
        rows = _us_quarterly_rows(t)
        all_new_rows.extend(r for r in rows if r["date"] > cutoff)
        time.sleep(YFINANCE_DELAY)

    # ── Bond/ETF: 오늘 스냅샷 (항상 최신 1 row 추가) ─────────────────────────
    log.info(f"=== Bond/ETF 스냅샷 업데이트 ({len(us_bonds) + len(us_etfs)}개) ===")
    for t in tqdm(us_bonds + us_etfs, desc="Bond/ETF 업데이트", colour="yellow"):
        try:
            fi   = yf.Ticker(t).info
            meta = BOND_META.get(t, {})
            all_new_rows.append({
                "date":           pd.Timestamp.today().normalize(),
                "ticker":         t,
                "market_cap":     fi.get("totalAssets"),
                "pe_ratio":       None,
                "pb_ratio":       None,
                "roe":            None,
                "dividend_yield": fi.get("dividendYield"),
                "eps":            None,
                "revenue_growth": None,
                "debt_to_equity": None,
                "bond_yield":     fi.get("yield") or fi.get("dividendYield") if t in us_bonds else None,
                "duration":       meta.get("duration"),
            })
        except Exception as e:
            log.warning(f"  {t} 업데이트 실패: {e}")
        time.sleep(YFINANCE_DELAY)

    # ── KR: cutoff 이후 신규 분기만 DART 수집 ────────────────────────────────
    new_q_dates = [
        d for d in QUARTERLY_DATES
        if pd.Timestamp(d) > cutoff and pd.Timestamp(d) <= pd.Timestamp.today()
    ]
    if new_q_dates:
        log.info(f"=== KR DART 업데이트 (신규 분기: {new_q_dates}) ===")
        cap_snap = _kr_cap_snapshot(kr_tickers)
        dart_key = os.getenv("DART", "").strip()
        if dart_key:
            client    = DartClient(dart_key)
            corp_map  = client.build_corp_map(kr_tickers)
            dart_rows = client.collect_all(
                corp_map, new_q_dates,
                done_tickers=set(), add_ticker_fn=lambda _: None,
            )
            all_new_rows.extend(_merge_kr(dart_rows, cap_snap))
        else:
            log.warning("DART API 키 없음 — KR 분기 업데이트 생략")

    if not all_new_rows:
        log.info("신규 데이터 없음 — Fundamentals.csv 변경 없음")
        return

    # ── PE/PB 후처리 ──────────────────────────────────────────────────────────
    new_df = (
        pd.DataFrame(all_new_rows, columns=_FINAL_COLS)
        .assign(date=lambda d: pd.to_datetime(d["date"]))
    )

    prices_path = FINAL / "Prices.csv"
    if prices_path.exists():
        prices     = pd.read_csv(prices_path, index_col=0, parse_dates=True)
        pe_missing = new_df["pe_ratio"].isna() & new_df["eps"].notna() & (new_df["eps"] != 0)
        for idx in new_df[pe_missing].index:
            t, d, eps = new_df.at[idx, "ticker"], new_df.at[idx, "date"], new_df.at[idx, "eps"]
            if t not in prices.columns:
                continue
            col = prices[t].dropna()
            if col.empty or d < col.index.min():
                continue
            price = col.asof(d)
            if pd.notna(price) and float(eps) != 0:
                new_df.at[idx, "pe_ratio"] = float(price) / float(eps)

    pb_missing = new_df["pb_ratio"].isna() & new_df["pe_ratio"].notna() & new_df["roe"].notna() & (new_df["roe"] != 0)
    new_df.loc[pb_missing, "pb_ratio"] = new_df.loc[pb_missing, "pe_ratio"] * new_df.loc[pb_missing, "roe"]

    # ── 기존 데이터에 append + 중복 제거 ─────────────────────────────────────
    combined = pd.concat([existing, new_df]) if not existing.empty else new_df
    combined = (
        combined
        .assign(date=lambda d: pd.to_datetime(d["date"]))
        .sort_values(["ticker", "date"])
        .drop_duplicates(subset=["date", "ticker"], keep="last")
        .reset_index(drop=True)
    )
    combined.to_csv(funda_path, index=False, encoding="utf-8-sig")
    log.info(f"Fundamentals.csv 업데이트 완료: {len(combined)} rows (+{len(new_df)}행)")


# ── 헬퍼 ──────────────────────────────────────────────────────────────────────

def _null_row(ticker: str) -> dict:
    return {c: (ticker if c == "ticker" else
                pd.Timestamp.today().normalize() if c == "date" else None)
            for c in _FINAL_COLS}


def _safe(row, col: str) -> float | None:
    try:
        v = row[col]
        return float(v) if pd.notna(v) else None
    except Exception:
        return None
