"""
DART API 클라이언트 — 한국 상장사 분기별 재무제표 수집

흐름:
  1. 기업코드 XML(ZIP) 다운로드 → ticker(6자리) ↔ corp_code(8자리) 매핑
  2. fnlttSinglAcnt API로 분기/연간 재무제표 조회
  3. 매출액·당기순이익·자본총계·부채총계 추출
  4. ROE / revenue_growth / debt_to_equity 계산

분기 코드:
  1분기 (03월 말) → 11013
  반기   (06월 말) → 11012
  3분기 (09월 말) → 11014
  연간   (12월 말) → 11011

DART OpenAPI 문서: https://opendart.fss.or.kr/guide/detail.do?apiGrpCd=DS001
"""

import io
import logging
import time
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path

import requests
import pandas as pd
from tqdm import tqdm

log = logging.getLogger(__name__)

_DART_URL   = "https://opendart.fss.or.kr/api"
_CORP_XML   = f"{_DART_URL}/corpCode.xml"
_FINDA_URL  = f"{_DART_URL}/fnlttSinglAcnt.json"
_ALOT_URL   = f"{_DART_URL}/alotMatter.json"       # 배당 정보
_CACHE_DIR  = Path(__file__).parent.parent / "data" / "raw" / "dart"

# 분기 마지막 월 → DART reprt_code
_QUARTER_CODE = {"03": "11013", "06": "11012", "09": "11014", "12": "11011"}

# 시도할 계정과목명 (회사마다 표현이 다름 — IFRS/K-GAAP 혼용)
_ACCOUNT_CANDIDATES = {
    "revenue":    ["매출액", "수익(매출액)", "영업수익", "매출", "영업수익(매출액)"],
    "net_income": ["당기순이익", "당기순이익(손실)", "분기순이익", "반기순이익",
                   "연결당기순이익", "당기순이익(지배기업 소유주 지분)"],
    "equity":     ["자본총계", "자본  합계", "자본합계"],
    "debt":       ["부채총계", "부채  합계", "부채합계"],
    "eps":        ["기본주당순이익", "기본주당순이익(손실)", "주당순이익",
                   "기본주당이익", "보통주기본주당이익", "보통주 기본주당이익",
                   "희석주당순이익", "주당순이익(손실)", "기본주당순손익(원)",
                   "기본주당순손익", "주당이익"],
}

_REQUEST_DELAY = 0.4   # DART API rate limit


class DartClient:
    def __init__(self, api_key: str):
        self._key     = api_key
        self._corp_map: dict[str, str] = {}   # ticker → corp_code
        _CACHE_DIR.mkdir(parents=True, exist_ok=True)

    # ── 기업코드 매핑 ────────────────────────────────────────────────────────

    def build_corp_map(self, tickers: list[str]) -> dict[str, str]: 
        """ticker 리스트에 대한 corp_code 매핑 반환. 캐시 우선."""
        cache_path = _CACHE_DIR / "corp_map.csv"
        if cache_path.exists():
            df = pd.read_csv(cache_path, dtype=str)
            self._corp_map = dict(zip(df["ticker"], df["corp_code"]))
            log.info(f"corp_map 캐시 로드: {len(self._corp_map)}개")
        else:
            self._corp_map = self._download_corp_map()
            pd.DataFrame(
                list(self._corp_map.items()), columns=["ticker", "corp_code"]
            ).to_csv(cache_path, index=False, encoding="utf-8-sig")

        missing = [t for t in tickers if t not in self._corp_map]
        if missing:
            log.warning(f"corp_code 미발견 티커: {missing}")
        return {t: self._corp_map[t] for t in tickers if t in self._corp_map}

    def _download_corp_map(self) -> dict[str, str]:
        log.info("DART 기업코드 XML 다운로드 중...")
        resp = requests.get(_CORP_XML, params={"crtfc_key": self._key}, timeout=30)
        resp.raise_for_status()
        with zipfile.ZipFile(io.BytesIO(resp.content)) as z:
            xml_bytes = z.read("CORPCODE.xml")
        root = ET.fromstring(xml_bytes)
        corp_map: dict[str, str] = {}
        for item in root.findall("list"):
            stock_code = (item.findtext("stock_code") or "").strip()
            corp_code  = (item.findtext("corp_code")  or "").strip()
            if stock_code and corp_code:
                corp_map[stock_code] = corp_code
        log.info(f"기업코드 매핑 완료: {len(corp_map)}개 상장사")
        return corp_map

    # ── 분기 재무제표 조회 ────────────────────────────────────────────────────

    def get_quarterly_financials(
        self, corp_code: str, year: int, month: str
    ) -> dict[str, float | None]:
        """연도 + 분기월('03'/'06'/'09'/'12')로 재무 지표 반환."""
        reprt_code = _QUARTER_CODE.get(month)
        if reprt_code is None:
            return _empty_row()

        # 연결 우선, 실패 시 개별
        for fs_div in ("CFS", "OFS"):
            data = self._fetch_statement(corp_code, str(year), reprt_code, fs_div)
            if data:
                return self._parse_financials(data)
        return _empty_row()

    def get_annual_dps(self, corp_code: str, year: int) -> float | None:
        """연간 주당 현금배당금(DPS) 조회. 12월 결산 행에만 사용."""
        params = {
            "crtfc_key":  self._key,
            "corp_code":  corp_code,
            "bsns_year":  str(year),
            "reprt_code": "11011",  # 사업보고서(연간)
        }
        try:
            resp = requests.get(_ALOT_URL, params=params, timeout=20)
            resp.raise_for_status()
            body = resp.json()
            if body.get("status") != "000" or not body.get("list"):
                return None
            for item in body["list"]:
                se = (item.get("se") or "").strip()
                if "주당" in se and ("배당" in se or "현금" in se):
                    # thstrm = 당기 금액 (DART alotMatter 실제 필드명)
                    for field in ("thstrm", "stock_dvdnd", "frmtrm"):
                        val = (item.get(field) or "").replace(",", "").strip()
                        if val and val not in ("-", "", "0"):
                            try:
                                return float(val)
                            except ValueError:
                                continue
        except Exception as e:
            log.debug(f"  DART 배당 {corp_code} {year}: {e}")
        return None

    def _fetch_statement(
        self, corp_code: str, bsns_year: str, reprt_code: str, fs_div: str
    ) -> list[dict] | None:
        params = {
            "crtfc_key":  self._key,
            "corp_code":  corp_code,
            "bsns_year":  bsns_year,
            "reprt_code": reprt_code,
            "fs_div":     fs_div,
        }
        try:
            resp = requests.get(_FINDA_URL, params=params, timeout=20)
            resp.raise_for_status()
            body = resp.json()
            if body.get("status") == "000" and body.get("list"):
                return body["list"]
        except Exception as e:
            log.debug(f"  DART {corp_code} {bsns_year}-{reprt_code} {fs_div}: {e}")
        return None

    def _parse_financials(self, rows: list[dict]) -> dict[str, float | None]:
        """재무제표 row 리스트에서 핵심 지표 추출."""
        account_values: dict[str, float | None] = {}
        for row in rows:
            account_nm = (row.get("account_nm") or "").strip()
            amount_str = (row.get("thstrm_amount") or "").replace(",", "").strip()
            for key, candidates in _ACCOUNT_CANDIDATES.items():
                if account_nm in candidates and key not in account_values:
                    try:
                        account_values[key] = float(amount_str) if amount_str else None
                    except ValueError:
                        account_values[key] = None

        rev    = account_values.get("revenue")
        ni     = account_values.get("net_income")
        equity = account_values.get("equity")
        debt   = account_values.get("debt")
        eps    = account_values.get("eps")

        roe = (ni / equity if ni and equity and equity != 0 else None)
        de  = (debt / equity if debt and equity and equity != 0 else None)

        return {
            "revenue":         rev,
            "net_income":      ni,
            "total_equity":    equity,
            "total_debt":      debt,
            "eps_dart":        eps,
            "roe":             roe, 
            "debt_to_equity":  de,
        }

    # ── 전체 티커 × 기간 수집 ─────────────────────────────────────────────────

    def collect_all(
        self,
        ticker_corp_map: dict[str, str],
        quarterly_dates: list[str],
        done_tickers: set[str],
        add_ticker_fn,
    ) -> list[dict]:
        """
        모든 티커 × 분기 날짜 조합을 수집하여 row 리스트 반환.
        done_tickers 에 있는 티커는 캐시 파일에서 로드.
        """
        rows: list[dict] = []

        # 캐시 로드
        for ticker in list(done_tickers):
            cache = _CACHE_DIR / f"{ticker}.csv"
            if cache.exists():
                df = pd.read_csv(cache, parse_dates=["date"])
                rows.extend(df.to_dict("records"))

        remaining = [t for t in ticker_corp_map if t not in done_tickers]
        log.info(f"DART: 캐시 {len(done_tickers)}개 | 신규 {len(remaining)}개")

        with tqdm(
            remaining, desc="Phase 3 | DART (KR 재무)",
            unit="ticker", colour="cyan",
            bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]",
        ) as pbar:
            for ticker in pbar:
                corp_code = ticker_corp_map[ticker]
                ticker_rows: list[dict] = []
                pbar.set_postfix(ticker=ticker, refresh=False)

                for date_str in quarterly_dates:
                    ts   = pd.Timestamp(date_str)
                    year = ts.year
                    mon  = f"{ts.month:02d}"
                    fin  = self.get_quarterly_financials(corp_code, year, mon)
                    fin["date"]   = ts
                    fin["ticker"] = ticker
                    # 12월(연간) 분기에만 배당금 조회
                    if mon == "12":
                        fin["dps"] = self.get_annual_dps(corp_code, year)
                        time.sleep(_REQUEST_DELAY)
                    else:
                        fin["dps"] = None
                    ticker_rows.append(fin)
                    time.sleep(_REQUEST_DELAY)

                # 티커 캐시 저장
                pd.DataFrame(ticker_rows).to_csv(
                    _CACHE_DIR / f"{ticker}.csv", index=False, encoding="utf-8-sig"
                )
                rows.extend(ticker_rows)
                add_ticker_fn(ticker)

        return rows


def _empty_row() -> dict:
    return {
        "revenue": None, "net_income": None, "total_equity": None,
        "total_debt": None, "eps_dart": None, "roe": None, "debt_to_equity": None,
        "dps": None,
    }
