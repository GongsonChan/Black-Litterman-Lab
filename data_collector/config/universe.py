"""
Universe configuration — all asset definitions and collection parameters.
"""

# ── Fixed ETF universe ─────────────────────────────────────────────────────────
COMMODITY_ETFS = ["GLD", "SLV", "CPER", "USO"]
BOND_ETFS      = ["TLT", "IEF", "LQD", "HYG"]
INDEX_ETFS_US  = ["SPY", "QQQ"]
INDEX_ETFS_KR  = ["069500"]  # KODEX 200

FIXED_US_TICKERS = COMMODITY_ETFS + BOND_ETFS + INDEX_ETFS_US

# ── Bond static metadata (duration in years, approximate) ─────────────────────
BOND_META = {
    "TLT": {"duration": 17.4, "category": "US_20Y_Treasury"},
    "IEF": {"duration":  7.8, "category": "US_7_10Y_Treasury"},
    "LQD": {"duration":  8.5, "category": "IG_Corp"},
    "HYG": {"duration":  3.8, "category": "HY_Corp"},
}

# ── Universe selection strategy ────────────────────────────────────────────────
# S&P500: top N / mid N / bottom N per GICS sector (ranked by market cap)
SP500_SELECT = {"top": 30, "mid": 0, "bottom": 0}

# KOSPI200: top N per KRX sector (ranked by market cap)
KOSPI_SELECT = {"top": 15}

# ── Near-dedup threshold ───────────────────────────────────────────────────────
# Pairs with return correlation >= this value → smaller-cap asset deactivated
CORR_THRESHOLD = 0.95

# ── Collection window ──────────────────────────────────────────────────────────
START_DATE = "2021-04-22"
END_DATE   = "2026-06-02"

# Quarterly dates used for fundamental snapshots
import pandas as pd
QUARTERLY_DATES = pd.date_range(start=START_DATE, end=END_DATE, freq="QE").strftime("%Y%m%d").tolist()

# ── Rate limits ────────────────────────────────────────────────────────────────
YFINANCE_DELAY = 0.5   # seconds between yfinance requests
PYKRX_DELAY    = 0.3   # seconds between pykrx requests

# ── FRED macro series ──────────────────────────────────────────────────────────
FRED_SERIES = {
    "fed_funds_rate": "DFF",
    "us_2y":          "DGS2",
    "us_10y":         "DGS10",
    "us_30y":         "DGS30",
    "hy_spread":      "BAMLH0A0HYM2",  # ICE BofA HY Index OAS → HYG 근사
    "ig_spread":      "BAMLC0A0CM",    # ICE BofA IG Index OAS → LQD 근사
}
