# Data Collector — Rule-Based Quant Dashboard

**Rule-Based Investment Dashboard with Interactive Quant Control** 프로젝트의 데이터 수집 파이프라인.  
yfinance, pykrx, FRED API를 통해 다자산 5년치 일별 데이터를 수집하고, Near-Deduplication 기반 유니버스 필터링까지 자동 처리한다.

---

## 수집 데이터 목록

| 파일 | 내용 | 형태 |
|------|------|------|
| `Assets.csv` | 자산 메타데이터 (유니버스 정의) | long (asset × attr) |
| `Prices.csv` | 일별 수정 종가 (5년) | wide (date × ticker) |
| `Volume.csv` | 일별 거래량 (5년) | wide (date × ticker) |
| `Fundamentals.csv` | 분기별 재무/밸류에이션 스냅샷 | long (date-ticker × metric) |
| `macro.csv` | 미국 금리/스프레드 시계열 (FRED) | wide (date × series) |
| `correlation_matrix.csv` | 자산 간 수익률 상관계수 행렬 | wide |

### Assets.csv 컬럼

```
ticker, name, asset_type, sector, industry, market,
is_active, benchmark, market_cap, bond_yield, duration
```

- `asset_type`: `stock` / `etf` / `bond_proxy`
- `market`: `US` / `KR`
- `is_active`: Phase 4 Near-Dedup 이후 갱신됨
- `bond_yield`: 채권 ETF만 채워짐 (30-day SEC yield 또는 배당수익률 근사)
- `duration`: 채권 ETF 듀레이션(년), 정적 값

### Fundamentals.csv 컬럼

```
date, ticker, market_cap, pe_ratio, pb_ratio, roe,
dividend_yield, eps, revenue_growth, debt_to_equity,
bond_yield, duration
```

- **주식**: pe/pb/roe/eps/revenue_growth/debt_to_equity 모두 채워짐
- **채권 ETF**: bond_yield + duration 채워짐, 나머지 NaN
- **원자재/지수 ETF**: dividend_yield만 채워짐
- KR 종목의 revenue_growth/debt_to_equity는 DART 연동 전까지 NaN

### macro.csv 컬럼

```
date, fed_funds_rate, us_2y, us_10y, us_30y, hy_spread, ig_spread
```

- `hy_spread`: ICE BofA HY Index OAS (HYG proxy)
- `ig_spread`: ICE BofA IG Index OAS (LQD proxy)
- TLT/IEF/LQD/HYG 의 `bond_yield`는 이 시계열로 back-fill됨

---

## 수집 자산 유니버스

| 자산군 | 방법 | 예상 수 |
|--------|------|---------|
| S&P500 개별주 | 시총 상위 30개 | ~30개 |
| KOSPI200 개별주 | 시총 상위 15개 | ~15개 |
| 원자재 ETF | GLD, SLV, CPER, USO | 4개 |
| 채권 ETF | TLT, IEF, LQD, HYG | 4개 |
| 지수 ETF | SPY, QQQ, KODEX200(069500) | 3개 |

유니버스 설정은 `config/universe.py` 의 `SP500_SELECT`, `KOSPI_SELECT` 값으로 조정.  
Near-Dedup 이후 동일 그룹 내 상관계수 ≥ 0.95인 자산은 시총이 작은 쪽이 비활성화됨.

---

## 파이프라인 구조

```
전략 선택 → 파라미터 조절 → Skills.md 규칙 적용 → 결과 생성
              ↑
        이 레포가 제공하는 데이터

Phase 1  build_assets.py        Phase 2  collect_prices.py
   │  Wikipedia S&P500 목록          │  yfinance → US Prices/Volume
   │  pykrx KOSPI200 목록            │  pykrx   → KR Prices/Volume
   │  시총 조회 & 섹터별 선택         │  ticker별 raw CSV 저장 (resume용)
   ▼                                 ▼
 Assets.csv                    Prices.csv / Volume.csv

Phase 3  collect_fundamentals.py  Phase 3b  collect_macro.py
   │  US: yfinance.info + 분기 재무     │  FRED API
   │  KR: pykrx 분기 PER/PBR/DIV       │  금리/스프레드 시계열
   │  Bond: SEC yield + duration        │  bond_yield back-fill
   ▼                                    ▼
 Fundamentals.csv                   macro.csv

Phase 4  near_dedup.py
   │  수익률 상관계수 행렬 계산
   │  corr ≥ 0.95 → 소시총 자산 비활성화
   ▼
 Assets.csv (is_active 갱신) + correlation_matrix.csv
```

### 체크포인트 / Resume 시스템

중단 후 재실행하면 완료된 단계와 티커를 자동으로 건너뜁니다.

```
checkpoints/pipeline_state.json
{
  "phase_1_assets":         "done",
  "phase_2_prices":         "in_progress",
  "phase_3_fundamentals":   "pending",
  ...
  "completed_tickers_prices_us": ["AAPL", "MSFT", ...],
  "completed_tickers_prices_kr": ["005930", ...],
  "last_updated": "2026-04-22T15:30:00"
}
```

- Phase 단위 resume: 이미 `done` 상태인 단계는 완전히 건너뜀
- Ticker 단위 resume: `in_progress` 단계는 완료된 티커만 캐시에서 로드, 나머지만 다운로드
- raw 파일 캐시: `data/raw/prices_us/{ticker}.csv` 형태로 저장 → 재시작 시 파일 존재하면 API 호출 생략

---

## 설치

```bash
pip install -r requirements.txt
```

### 데이터 원천 별 추가 설정

| 원천 | 필요 사항 |
|------|-----------|
| yfinance | 별도 설정 없음 |
| pykrx | 별도 설정 없음 |
| FRED | [api.stlouisfed.org](https://api.stlouisfed.org) 에서 무료 키 발급 |
| DART | [opendart.fss.or.kr](https://opendart.fss.or.kr) 에서 무료 키 발급 (현재 미사용, KR 재무 확장 시 필요) |

---

## 환경 변수 (.env)

프로젝트 루트에 `.env` 파일을 직접 생성합니다 (git에 포함되지 않음).

```bash
# Data_collector/ 폴더 안에 .env 파일 생성
```

```env
FRED_API_KEY=your_fred_api_key_here
DART_API_KEY=your_dart_api_key_here
```

| 변수 | 용도 | 발급처 | 없을 경우 |
|------|------|--------|-----------|
| `FRED_API_KEY` | 미국 금리/스프레드 시계열 수집 (Phase 3b) | [api.stlouisfed.org/api_key.html](https://api.stlouisfed.org/api_key.html) — 무료 | `macro.csv` 생성 생략, 나머지 정상 동작 |
| `DART_API_KEY` | 한국 상장기업 재무제표 수집 (Phase 3 KR) | [opendart.fss.or.kr](https://opendart.fss.or.kr/intro/main.do) — 무료 | KR 종목 재무 데이터 NaN 처리 |

> FRED 키는 이메일 인증만으로 즉시 발급됩니다. DART 키는 회원가입 후 1영업일 내 승인됩니다.

---

## 실행 방법

> Windows 터미널 한국어 깨짐 방지를 위해 `-X utf8` 플래그를 사용합니다.

```bash
# 처음 실행 / 중단 후 재개 — 같은 명령
python -X utf8 run_all.py

# 현재 진행 상황 확인 (단계별 완료 여부 + 완료 티커 수)
python -X utf8 run_all.py --status

# 처음부터 전체 재실행 (모든 체크포인트 초기화)
python -X utf8 run_all.py --reset
```

### config 변경 후 해당 단계만 재수집

`config/universe.py` 값을 바꾼 뒤 `--phase` 로 그 단계만 강제 재실행합니다.  
`--phase` 는 체크포인트가 `done` 이어도 **항상 강제 실행**합니다.

| 바꾸고 싶은 것 | 수정 위치 | 재실행 명령 |
|--------------|----------|------------|
| 수집 기간 (5년 → 3년 등) | `START_DATE`, `END_DATE` | `--phase 2` + `--phase 3` |
| S&P500 섹터당 종목 수 | `SP500_SELECT` | `--phase 1` |
| KOSPI200 섹터당 종목 수 | `KOSPI_SELECT` | `--phase 1` |
| Dedup 상관계수 기준 | `CORR_THRESHOLD` | `--phase 4` |
| FRED 금리 시리즈 추가/제거 | `FRED_SERIES` | `--phase 3b` |

```bash
# 예: CORR_THRESHOLD 를 0.95 → 0.90 으로 바꾼 후
python -X utf8 run_all.py --phase 4

# 예: 수집 기간을 3년으로 줄인 후 가격·재무 재수집
#     (raw 캐시도 지워야 새 기간으로 재다운로드됨)
python -X utf8 run_all.py --phase 2
python -X utf8 run_all.py --phase 3
```

> **기간 변경 시 주의**: `data/raw/prices_us/`, `data/raw/prices_kr/` 의 기존 raw CSV를  
> 삭제해야 새 기간으로 재다운로드됩니다. 삭제 안 하면 기존 데이터를 그대로 씁니다.

---

## 디렉토리 구조

```
Data_collector/
├── .env                          # API 키 (git 제외)
├── README.md
├── requirements.txt
├── run_all.py                    # 파이프라인 진입점
│
├── config/
│   └── universe.py               # 자산 목록, 날짜 범위, 임계값 설정
│
├── collectors/
│   ├── checkpoint.py             # 체크포인트 저장/로드 유틸
│   ├── build_assets.py           # Phase 1: Assets.csv 생성
│   ├── collect_prices.py         # Phase 2: Prices.csv, Volume.csv
│   ├── collect_fundamentals.py   # Phase 3: Fundamentals.csv
│   ├── collect_macro.py          # Phase 3b: macro.csv
│   └── near_dedup.py             # Phase 4: 상관관계 기반 dedup
│
├── data/
│   ├── raw/
│   │   ├── prices_us/            # US 티커별 raw CSV (resume 캐시)
│   │   ├── prices_kr/            # KR 티커별 raw CSV (resume 캐시)
│   │   └── funda/                # (확장용)
│   └── final/                    # 최종 출력 CSV
│
└── checkpoints/
    └── pipeline_state.json       # 자동 생성, git 제외
```

---

## 예상 소요 시간

| 단계 | 소요 시간 (예상) | 비고 |
|------|----------------|------|
| Phase 1 | 10~15분 | S&P500 500개 시총 조회 |
| Phase 2 | 20~40분 | US ~140개 + KR ~30개 일별 5년치 |
| Phase 3 | 15~30분 | 분기별 재무 스냅샷 |
| Phase 3b | 1분 미만 | FRED 6개 시리즈 |
| Phase 4 | 1분 미만 | 상관계수 계산 |

중단 후 재실행하면 완료된 티커는 캐시에서 즉시 로드되므로 추가 시간 없음.

---

## 주의사항

- yfinance / pykrx rate limit: 각 요청 사이 delay 적용 (설정: `config/universe.py`)
- KOSPI200 섹터 분류는 pykrx API 버전에 따라 컬럼명이 다를 수 있음 → 실패 시 `기타`로 fallback
- KR 가격은 KRW 기준 원화 그대로 저장 (대시보드에서 수익률 기준 정규화 권장)
- `data/final/Assets.csv` 의 `market_cap` 컬럼은 Phase 1 수집 시점 기준 스냅샷
