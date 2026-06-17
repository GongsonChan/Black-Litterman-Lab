# Black-Litterman Lab

Black-Litterman 포트폴리오 최적화 파이프라인을 단계별로 조합하고 백테스트할 수 있는 Streamlit 웹 앱.

![Python](https://img.shields.io/badge/Python-3.10+-blue) ![Streamlit](https://img.shields.io/badge/Streamlit-1.32+-red) ![Plotly](https://img.shields.io/badge/Plotly-5.20+-purple)

---

## 실행 방법

```bash
# 1. 의존성 설치
pip install -r requirements.txt

# 2. 앱 실행
streamlit run app.py
```

브라우저에서 `http://localhost:8501` 자동 접속됩니다.

---

## 주요 기능

- **6단계 파이프라인 구성** — 각 단계의 방법론을 UI에서 클릭 한 번으로 교체
- **파라미터 실시간 조정** — τ, λ, lookback 등 슬라이더로 조정, LaTeX 수식 설명 제공
- **Top N 홀딩스** — 결과 가중치를 100% 재조정해서 테이블 + 차트로 표시
- **백테스트** — 기간·리밸런싱 주기 설정, Sharpe·Sortino·MDD 등 지표 출력
- **데이터 자동 업데이트** — S&P 500 + KRX 456개 종목 가격/매크로/펀더멘털 증분 업데이트

---

## BL 파이프라인 구조

```
Data
 └─► [Stage 1] Covariance   returns → Σ
       └─► [Stage 2] Prior   (market_weights, Σ) → π
             └─► [Stage 3] Views   returns → (P, q)
                   └─► [Stage 4] Omega   (Σ, P, q) → Ω
                         └─► [Stage 5] Posterior   (π, Σ, P, q, Ω) → μ_BL
                               └─► [Stage 6] Optimizer   (μ_BL, Σ_BL) → weights
```

| Stage | 선택 가능한 방법 |
|---|---|
| Covariance | Sample · Ledoit-Wolf · EWMA |
| Prior | Market-Implied (CAPM) |
| Views | Manual · Momentum · Macro |
| Omega | Proportional · Heuristic · Idzorek |
| Posterior | Black-Litterman · Black-Litterman (Woodbury) |
| Optimizer | Mean-Variance · Min-Variance · Risk Parity |

---

## 데이터 수집

앱 내 **데이터 업데이트** 버튼을 누르면 마지막 날짜 이후 데이터만 증분 업데이트됩니다.  
수동으로 실행하려면:

```bash
cd data_collector
python run_all.py          # 전체 초기 수집 (최초 1회)
python run_all.py --update # 증분 업데이트
```

> **주의:** 초기 수집은 456개 종목 × API 딜레이로 수십 분 소요됩니다.

---

## 프로젝트 구조

```
black_litterman_app/
├── app.py                  # Streamlit 앱 진입점
├── requirements.txt
│
├── bl/                     # 파이프라인 코어 (interface + registry)
├── implementations/        # 각 단계 구현체
├── configs/
│   └── base.yaml           # 기본 설정 (백테스트 기간, 데이터 경로 등)
│
└── data_collector/         # 데이터 수집 모듈
    ├── collectors/         # 가격 / 매크로 / 펀더멘털 수집기
    ├── config/             # 유니버스 정의 (456개 종목)
    └── data/final/         # 수집된 CSV (gitignore 됨)
```

---

## 의존성

- `streamlit >= 1.32`
- `plotly >= 5.20`
- `pypfopt`, `cvxpy`, `ecos`
- `pandas`, `numpy`, `scipy`
- `yfinance`, `pykrx`
