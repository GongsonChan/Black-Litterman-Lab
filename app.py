"""Black-Litterman Lab — Streamlit Web App"""
from __future__ import annotations

import copy
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

# ── Bootstrap ──────────────────────────────────────────────────────────────────
ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "data_collector"))  # data_collector 내부 모듈 import용

import implementations.data.csv                       # noqa: F401,E402
import implementations.covariance.sample              # noqa: F401,E402
import implementations.covariance.ledoit_wolf         # noqa: F401,E402
import implementations.covariance.ewma                # noqa: F401,E402
import implementations.prior.market_implied           # noqa: F401,E402
import implementations.views.manual                   # noqa: F401,E402
import implementations.views.momentum                 # noqa: F401,E402
import implementations.views.macro                    # noqa: F401,E402
import implementations.omega.heuristic                # noqa: F401,E402
import implementations.omega.tau_p_sigma_pt           # noqa: F401,E402
import implementations.omega.idzorek                  # noqa: F401,E402
import implementations.posterior.black_litterman      # noqa: F401,E402
import implementations.posterior.black_litterman_alt  # noqa: F401,E402
import implementations.optimizer.mean_variance        # noqa: F401,E402
import implementations.optimizer.min_variance         # noqa: F401,E402
import implementations.optimizer.risk_parity          # noqa: F401,E402

from bl.backtest   import BacktestEngine
from bl.config     import load_config, ModuleConfig
from bl.metrics    import compute_metrics
from bl.pipeline   import run_stages
from bl.registry   import DATA_REGISTRY, resolve
from bl.validators import validate_pipeline_input

# ── Page ──────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Black-Litterman Lab",
    page_icon="⚫",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown("""
<style>
  div[data-testid="stButton"] > button[kind="primary"] {
    background: #2563EB; border: none;
    font-size: 1.05rem; padding: 0.55rem 1.5rem;
  }
</style>
""", unsafe_allow_html=True)

# ── Constants ─────────────────────────────────────────────────────────────────
CFG_PATH = ROOT / "configs" / "base.yaml"
DC_DIR   = ROOT / "data_collector"
DATA_DIR = DC_DIR / "data" / "final"

# ── Chart palette ─────────────────────────────────────────────────────────────
CHART_BG       = "#0e1117"
CHART_GRID     = "rgba(255,255,255,0.07)"
CHART_TEXT     = "rgba(255,255,255,0.65)"
PORTFOLIO_COL  = "#22D3EE"   # bright cyan
DRAWDOWN_COL   = "#F43F5E"   # vivid rose
BAR_CSCALE     = [[0, "#1E3A8A"], [0.5, "#3B82F6"], [1, "#22D3EE"]]

COLORS = {"portfolio": PORTFOLIO_COL, "drawdown": DRAWDOWN_COL,
          "rebal": "rgba(255,255,255,0.10)"}

# ── Stage descriptions (LaTeX) ────────────────────────────────────────────────
STAGE_DESC = {
    "covariance": r"""
**공분산 행렬 Σ 추정**

BL 모형 전체의 기반. 자산 수익률의 공동 변동을 측정합니다.

---
**sample** — 표본 공분산

$$\hat{\Sigma} = \frac{1}{T-1}\sum_{t=1}^{T}(r_t-\bar{r})(r_t-\bar{r})^T$$

단순하지만 자산 수 > 관측 수일 때 rank-deficient 위험 있음.

---
**ledoit_wolf** — 수축 추정량 (Shrinkage)

$$\hat{\Sigma}_{LW} = (1-\alpha)\,\Sigma_{sample} + \alpha\,F$$

$F$: 구조화된 목표 행렬 (e.g. diagonal). 최적 $\alpha$를 분석적으로 계산.
소표본·고차원에서 안정적. pypfopt 기반.

---
**ewma** — 지수가중 공분산

$$\Sigma_t = \lambda\,\Sigma_{t-1} + (1-\lambda)\,r_t r_t^T$$

최근 데이터에 더 큰 가중치. λ=0.94 (JP Morgan RiskMetrics 표준).
시장 국면 변화를 빠르게 반영.
""",

    "views": r"""
**투자 견해 (Views) P, q 구성**

BL 핵심: 균형 수익률 π를 views로 수정.
$$P\,r = q + \epsilon, \quad \epsilon \sim \mathcal{N}(0, \Omega)$$

---
**manual** — 직접 입력

- **절대 view**: 종목 i의 기대 연수익률 = $q$
- **상대 view**: 종목 i - 종목 j의 기대 초과수익 = $q$

P 행렬: 절대는 $e_i^T$, 상대는 $e_i^T - e_j^T$

---
**momentum** — 모멘텀 자동 생성

과거 lookback일 누적수익률로 종목 랭킹 → 상위 n_views개에 bullish view.

$$q_i = \bar{r}^{(lb)}_{\text{rank}_i} \cdot \gamma^{i-1}$$

$\gamma$ = decay_factor: 순위 낮을수록 기대수익 감쇠.

---
**macro** — 매크로 지표 기반 자동 생성

금리 단기·장기 이동평균 비교로 bull/bear 판단 → 섹터별 bias view 생성.
""",

    "omega": r"""
**View 불확실성 행렬 Ω**

$\Omega$는 대각 행렬. $\omega_{ii}$가 클수록 view $i$를 덜 신뢰.

---
**proportional** — He-Litterman 표준

$$\Omega = \text{diag}(\tau\,P\,\Sigma\,P^T)$$

view 불확실성 ∝ prior 불확실성. 가장 널리 쓰임.

---
**heuristic** — 고정 분산

$$\Omega = \sigma^2\,I$$

모든 view에 동일한 불확실성. 단순하지만 자산 규모 무관.

---
**idzorek** — Confidence 역산 (Idzorek 2005)

각 view의 "확신도" $c_i \in [0,1]$에서 $\omega_i$를 역산.

$c_i=1$이면 $\omega_i \to 0$ (완전 확신), $c_i=0$이면 $\omega_i \to \infty$ (완전 무시).
""",

    "posterior": r"""
**BL 사후 기대수익률 μ_BL**

Prior π와 Views q를 베이즈 결합:

$$\mu_{BL} = \bigl[(\tau\Sigma)^{-1} + P^T\Omega^{-1}P\bigr]^{-1}\bigl[(\tau\Sigma)^{-1}\pi + P^T\Omega^{-1}q\bigr]$$

---
**black_litterman** — 원본 공식

위 공식 직접 계산. $(n \times n)$ 역행렬 필요 ($n$=자산 수).

---
**black_litterman_alt** — Woodbury 항등식

$$M^{-1} = (\tau\Sigma)\bigl[I - P^T(\Omega + P\tau\Sigma P^T)^{-1}P\tau\Sigma\bigr]$$

$(k \times k)$ 역행렬만 필요 ($k$=view 수, 보통 $k \ll n$).
수치 안정성↑, 대규모 자산에서 빠름.
""",

    "optimizer": r"""
**포트폴리오 최적화 — μ_BL, Σ_BL → 가중치 w**

---
**mean_variance** — 평균-분산 최적화 (Markowitz)

$$\max_w \; w^T\mu_{BL} - \frac{\lambda}{2}\,w^T\Sigma_{BL}\,w$$
$$\text{s.t.} \sum w_i = 1,\; w_i \geq 0$$

λ↑ → 분산 최소화 선호. pypfopt OSQP 솔버 사용.

---
**min_variance** — 최소 분산

$$\min_w \; w^T\Sigma_{BL}\,w$$

μ_BL 완전 무시. 수익보다 안정성 최우선.

---
**risk_parity** — Equal Risk Contribution (ERC)

$$RC_i = w_i\,(\Sigma w)_i = \frac{1}{n} \quad \forall\,i$$

동치 볼록 문제: $\min\; w^T\Sigma w - \sum_i \ln w_i$
ECOS 내부점법 솔버 사용. μ_BL 무시.
""",
}

# ── Session state ─────────────────────────────────────────────────────────────
for _k, _v in [
    ("data_loaded",      False),
    ("returns",          None),
    ("market_weights",   None),
    ("asset_names",      None),
    ("pipeline_result",  None),
    ("run_cfg_snapshot", None),
    ("backtest_result",  None),
    ("bt_metrics",       None),
    ("manual_views",     None),
]:
    if _k not in st.session_state:
        st.session_state[_k] = _v

# ── Cached helpers ─────────────────────────────────────────────────────────────
@st.cache_data
def _name_map() -> dict[str, str]:
    p = DATA_DIR / "Assets.csv"
    if not p.exists():
        return {}
    df = pd.read_csv(p, usecols=["ticker", "name"], dtype=str)
    return df.set_index("ticker")["name"].to_dict()


@st.cache_data(ttl=120)  # 2분마다 재확인 — 로컬 업데이트 반영
def _prices_meta():
    p = DATA_DIR / "Prices.csv"
    if not p.exists():
        return None, None
    df = pd.read_csv(p, index_col=0, parse_dates=True, usecols=[0])
    return df.index.min(), df.index.max()


# ── Data loading ──────────────────────────────────────────────────────────────
def _ensure_data_loaded() -> bool:
    if st.session_state.data_loaded:
        return True
    try:
        cfg = load_config(CFG_PATH)
        loader = resolve(DATA_REGISTRY, cfg.data.source)(**cfg.data.params)
        r, mw, names = loader.load()
        validate_pipeline_input(r, mw)
        st.session_state.returns        = r
        st.session_state.market_weights = mw
        st.session_state.asset_names    = names
        st.session_state.data_loaded    = True
        return True
    except Exception as e:
        st.error(f"데이터 로딩 실패: {e}")
        return False


# ─────────────────────────────────────────────────────────────────────────────
# Section 1 — Data update
# ─────────────────────────────────────────────────────────────────────────────
def _render_data_section():
    _, last = _prices_meta()
    col_info, col_btn = st.columns([4, 1])
    with col_info:
        if last is None:
            st.error("Prices.csv 없음 — Data_collector를 먼저 실행하세요")
        else:
            days = (pd.Timestamp.today().normalize() - last).days
            if days <= 1:
                st.success(f"✅  최신 상태  ·  {last.date()}")
            else:
                st.warning(f"⚠️  마지막 업데이트: {last.date()} ({days}일 전)")
    with col_btn:
        if st.button("🔄  업데이트", use_container_width=True):
            _do_data_update(last)


def _do_data_update(_last_date):
    prices_csv = DATA_DIR / "Prices.csv"
    if not prices_csv.exists():
        st.error("Prices.csv 없음 — data_collector를 먼저 실행하세요")
        return

    try:
        last_date    = pd.read_csv(prices_csv, index_col=0, parse_dates=True).index.max()
        update_start = (last_date + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
        update_end   = pd.Timestamp.today().strftime("%Y-%m-%d")
    except Exception as e:
        st.error(f"날짜 파싱 실패: {e}")
        return

    if pd.Timestamp(update_start) > pd.Timestamp(update_end):
        st.info("이미 최신 상태입니다.")
        return

    from collectors.collect_prices       import run_update as prices_update
    from collectors.collect_macro        import run_update as macro_update
    from collectors.collect_fundamentals import run_update as funda_update

    with st.spinner(f"가격 데이터 업데이트 중... ({update_start} ~ {update_end})"):
        try:
            prices_update(update_start, update_end)
        except Exception as e:
            st.error(f"가격 업데이트 실패: {e}")
            return

    with st.spinner("매크로 데이터 업데이트 중..."):
        try:
            macro_update(update_start, update_end)
        except Exception as e:
            st.warning(f"매크로 업데이트 실패 (계속 진행): {e}")

    with st.spinner("펀더멘털 업데이트 확인 중..."):
        try:
            funda_update()
        except Exception as e:
            st.warning(f"펀더멘털 업데이트 실패 (계속 진행): {e}")

    st.cache_data.clear()
    st.session_state.data_loaded    = False
    st.session_state.pipeline_result = None
    st.session_state.backtest_result = None
    st.rerun()


# ─────────────────────────────────────────────────────────────────────────────
# Section 2 — Pipeline configuration
# ─────────────────────────────────────────────────────────────────────────────
def _render_pipeline_config() -> dict:
    cfg = load_config(CFG_PATH)

    if st.session_state.manual_views is None:
        st.session_state.manual_views = copy.deepcopy(
            cfg.views.params.get("views", [])
        )

    macro_path  = cfg.data.params.get("macro_path",  str(DATA_DIR / "macro.csv"))
    assets_path = cfg.data.params.get("assets_path", str(DATA_DIR / "Assets.csv"))

    row1 = st.columns(3)
    row2 = st.columns(3)

    s_cov = _stage_block(row1[0], "Stage 1  Covariance", "covariance",
                         ["sample", "ledoit_wolf", "ewma"],               cfg.covariance.method, "cov")
    s_vw  = _stage_block(row1[1], "Stage 3  Views",      "views",
                         ["manual", "momentum", "macro"],                 cfg.views.method,      "vw")
    s_om  = _stage_block(row1[2], "Stage 4  Omega",       "omega",
                         ["proportional", "heuristic", "idzorek"],        cfg.omega.method,      "om")
    s_po  = _stage_block(row2[0], "Stage 5  Posterior",   "posterior",
                         ["black_litterman", "black_litterman_alt"],      cfg.posterior.method,  "po")
    s_op  = _stage_block(row2[1], "Stage 6  Optimizer",   "optimizer",
                         ["mean_variance", "min_variance", "risk_parity"], cfg.optimizer.method,  "op")

    with row2[2]:
        with st.container(border=True):
            st.markdown("**⚙️  출력 설정**")
            top_n = st.slider("Top N 종목", 5, 50, cfg.output.top_n, key="top_n")

    params = _render_params(s_cov, s_vw, s_om, s_po, s_op, cfg, macro_path, assets_path)

    return {
        "covariance": (s_cov, params["covariance"]),
        "views":      (s_vw,  params["views"]),
        "omega":      (s_om,  params["omega"]),
        "posterior":  (s_po,  params["posterior"]),
        "optimizer":  (s_op,  params["optimizer"]),
        "top_n":      top_n,
        "cfg":        cfg,
    }


def _stage_block(col, label: str, stage_key: str,
                 methods: list[str], default: str, key: str) -> str:
    with col:
        with st.container(border=True):
            h1, h2 = st.columns([5, 1])
            with h1:
                st.markdown(f"**{label}**")
            with h2:
                with st.popover("❓"):
                    st.markdown(STAGE_DESC[stage_key])
            method = st.radio(
                " ", options=methods,
                index=methods.index(default) if default in methods else 0,
                key=f"method_{key}",
                label_visibility="collapsed",
            )
    return method


def _render_params(s_cov, s_vw, s_om, s_po, s_op, cfg, macro_path, assets_path) -> dict:
    p: dict = {}

    with st.expander("🔧  파라미터 설정", expanded=False):
        c1, c2, c3 = st.columns(3)

        # ── Covariance ────────────────────────────────────────────────────────
        with c1:
            st.markdown("**Covariance**")
            if s_cov == "ewma":
                st.markdown(r"""
**λ — Decay factor** $(0 < \lambda < 1)$

$$\Sigma_t = \lambda\,\Sigma_{t-1} + (1-\lambda)\,r_t r_t^T$$

- **λ 높음** → 과거 데이터 비중↑, 변화 느림
- **λ 낮음** → 최근 데이터 비중↑, 변화 빠름
- **λ=0.94** : JP Morgan RiskMetrics 표준
""")
                lam = st.slider(
                    "λ (decay factor)", 0.80, 0.99, 0.94, 0.01,
                    key="cov_lam",
                    help="지수 감쇠 계수. 0.94 = JP Morgan RiskMetrics 표준",
                )
                p["covariance"] = {"lam": lam}
            else:
                st.caption("파라미터 없음")
                p["covariance"] = {}

        # ── Views ─────────────────────────────────────────────────────────────
        with c2:
            st.markdown("**Views**")
            if s_vw == "manual":
                p["views"] = _manual_views_editor()
            elif s_vw == "momentum":
                st.markdown(r"""
**lookback** : 모멘텀 측정 기간 (거래일). 252 = 1년

**n\_views** : 상위 N 종목에 bullish view 생성

**decay\_factor** $\gamma$ : view 수익률 감쇠

$$q_i = \bar{r}^{(lb)}_{\mathrm{rank}_i} \cdot \gamma^{\,i-1}$$

$\gamma$가 낮을수록 1위와 N위의 기대수익률 격차↑
""")
                lb = st.slider("lookback (거래일)", 60, 504, 252, 20,   key="mom_lb",
                               help="과거 몇 거래일의 수익률로 모멘텀을 측정할지. 252=1년")
                nv = st.slider("n_views (뷰 수)",  1,  20,  5,   1,    key="mom_nv",
                               help="상위 몇 개 종목에 bullish view를 생성할지")
                dc = st.slider("decay_factor γ",   0.0, 0.9, 0.3, 0.05, key="mom_dc",
                               help="순위가 낮을수록 기대수익률을 γ배씩 감쇠. 낮을수록 격차 커짐")
                p["views"] = {"lookback": lb, "n_views": nv, "decay_factor": dc}
            else:
                p["views"] = _macro_views_params(macro_path, assets_path)

        # ── Omega + Posterior ─────────────────────────────────────────────────
        with c3:
            st.markdown("**Omega · Posterior**")
            st.markdown(r"""
**τ (tau)** — Prior 불확실성 스케일

$$\Omega_{prop} = \tau\,P\Sigma P^T \qquad \mu_{BL}\ \text{에서}\ \tau\Sigma = \text{prior 분산}$$

- **τ 작음 (≈0.01)** → prior(시장 균형)를 강하게 신뢰
- **τ 큼 (≈0.10)** → views를 강하게 반영
- He-Litterman 권장: **0.025–0.05**
""")
            tau = st.slider(
                "τ (tau) 공통", 0.01, 0.20, 0.05, 0.01,
                key="tau",
                help="Prior 불확실성 스케일. 작을수록 시장 균형(π) 신뢰. 0.025~0.05 권장",
            )

            if s_om == "idzorek":
                st.markdown(r"""
**confidence** $c_i \in [0,1]$ — View $i$의 신뢰도

$c_i = 1$ → $\omega_i \to 0$ (완전 확신, view가 posterior를 지배)
$c_i = 0$ → $\omega_i \to \infty$ (완전 무시, prior만 사용)
""")
                n_confs = _infer_view_count(s_vw, p)
                confs = []
                for i in range(n_confs):
                    c = st.slider(f"confidence [{i}]", 0.1, 1.0, 0.70, 0.05,
                                  key=f"conf_{i}",
                                  help=f"View {i}의 신뢰도. 1=완전 확신, 0=완전 무시")
                    confs.append(c)
                p["omega"] = {"tau": tau, "confidences": confs}
            elif s_om == "heuristic":
                st.markdown(r"""
**variance** $\sigma^2$ — 고정 view 분산

$$\Omega = \sigma^2\,I$$

모든 view에 동일한 불확실성 적용. 클수록 view를 덜 신뢰.
""")
                var = st.number_input(
                    "variance σ²", value=0.0001, min_value=1e-8,
                    max_value=0.1, format="%.6f", key="heur_var",
                    help="고정 view 분산. 클수록 view를 덜 신뢰 (Ω = σ²·I)",
                )
                p["omega"] = {"variance": float(var)}
            else:
                p["omega"] = {"tau": tau}

            p["posterior"] = {"tau": tau}

        st.divider()
        st.markdown("**Optimizer**")
        if s_op == "mean_variance":
            st.markdown(r"""
**λ (risk\_aversion)** — 위험 회피 계수

$$\max_w\ w^T\mu_{BL} - \frac{\lambda}{2}\,w^T\Sigma_{BL}\,w$$

- **λ 낮음 (≈0.5)** → 기대수익 극대화 (공격적)
- **λ 높음 (≈10)** → 분산 최소화 (보수적)
- 실용 범위: **1–5**
""")
            ra = st.slider(
                "λ (risk_aversion)", 0.5, 10.0, 2.5, 0.5,
                key="ra",
                help="위험 회피 계수. 높을수록 변동성 낮은 자산 선호. 실용 범위: 1~5",
            )
            p["optimizer"] = {"risk_aversion": ra}
        else:
            st.caption("파라미터 없음")
            p["optimizer"] = {}

    return p


def _infer_view_count(s_vw: str, p: dict) -> int:
    if s_vw == "manual":
        return max(1, len(p.get("views", {}).get("views", [{}, {}])))
    if s_vw == "momentum":
        return p.get("views", {}).get("n_views", 5)
    return 2


def _manual_views_editor() -> dict:
    views: list = st.session_state.manual_views

    c_add, c_rem, _ = st.columns([1, 1, 2])
    with c_add:
        if st.button("＋ 뷰 추가", key="add_view"):
            views.append({"type": "absolute", "ticker": "AAPL",
                          "expected_annual_return": 0.10})
            st.session_state.manual_views = views
            st.rerun()
    with c_rem:
        if st.button("－ 제거", key="rem_view", disabled=len(views) == 0):
            views.pop()
            st.session_state.manual_views = views
            st.rerun()

    for i, v in enumerate(views):
        with st.container(border=True):
            st.caption(f"뷰 {i + 1}")
            t = st.selectbox(
                "type", ["absolute", "relative"],
                index=0 if v.get("type") == "absolute" else 1,
                key=f"vt_{i}",
                help="absolute: 단일 종목의 기대수익률 지정 | relative: 두 종목 간 스프레드 지정",
            )
            if t == "absolute":
                tk = st.text_input("ticker", value=v.get("ticker", "AAPL"), key=f"vtk_{i}",
                                   help="종목 티커 (e.g. AAPL, 005930.KS)")
                er = st.number_input(
                    "expected_annual_return",
                    value=float(v.get("expected_annual_return", 0.10)),
                    step=0.01, format="%.2f", key=f"ver_{i}",
                    help="연간 기대수익률 (소수, e.g. 0.15 = 15%)",
                )
                views[i] = {"type": "absolute", "ticker": tk,
                            "expected_annual_return": float(er)}
            else:
                lo = st.text_input("long",  value=v.get("long",  "NVDA"), key=f"vlo_{i}",
                                   help="수익률이 더 높을 것으로 예상하는 종목")
                sh = st.text_input("short", value=v.get("short", "INTC"), key=f"vsh_{i}",
                                   help="수익률이 더 낮을 것으로 예상하는 종목")
                er = st.number_input(
                    "expected_annual_return (long - short)",
                    value=float(v.get("expected_annual_return", 0.05)),
                    step=0.01, format="%.2f", key=f"ver_{i}",
                    help="long - short 의 연간 초과수익률 기대치",
                )
                views[i] = {"type": "relative", "long": lo, "short": sh,
                            "expected_annual_return": float(er)}

    st.session_state.manual_views = views
    return {"trading_days": 252, "views": copy.deepcopy(views)}


def _macro_views_params(macro_path: str, assets_path: str) -> dict:
    st.markdown(r"""
**rate\_series** : 금리 지표 (us\_10y = 미국 10년 국채)

**short/long\_window** : 금리 추세 판단용 이동평균 기간 (거래일)

금리 short MA > long MA → 상승 추세 → 주식 약세 bias
""")
    rate = st.selectbox("rate_series", ["us_10y", "us_3m", "fed_funds_rate"],
                        key="macro_rate", help="매크로 지표로 사용할 금리 시리즈")
    sw = st.slider("short_window", 5, 60, 20, key="macro_sw",
                   help="단기 이동평균 기간 (거래일). 이 값이 long_window MA보다 크면 금리 상승 추세 판단")
    lw = st.slider("long_window", 20, 120, 60, key="macro_lw",
                   help="장기 이동평균 기간 (거래일)")
    return {
        "macro_path":   macro_path,
        "assets_path":  assets_path,
        "rate_series":  rate,
        "short_window": sw,
        "long_window":  lw,
        "trading_days": 252,
        "sector_views": {
            "Financials":             {"bias":  1, "size": 0.02},
            "Information Technology": {"bias": -1, "size": 0.02},
        },
    }


# ─────────────────────────────────────────────────────────────────────────────
# Pipeline execution
# ─────────────────────────────────────────────────────────────────────────────
def _build_cfg(stage_cfg: dict):
    cfg = copy.deepcopy(stage_cfg["cfg"])
    for stage in ("covariance", "views", "omega", "posterior", "optimizer"):
        method, params = stage_cfg[stage]
        setattr(cfg, stage, ModuleConfig(method=method, params=params))
    return cfg


def _run_pipeline(stage_cfg: dict):
    cfg = _build_cfg(stage_cfg)
    return run_stages(
        cfg,
        st.session_state.returns,
        st.session_state.market_weights,
        st.session_state.asset_names,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Section 3 — Holdings
# ─────────────────────────────────────────────────────────────────────────────
def _render_holdings(result, top_n: int):
    nm    = _name_map()
    names = result.asset_names
    w     = result.weights
    mu_bl = result.mu_bl

    idx      = np.argsort(w)[::-1][:top_n]
    top_w    = w[idx]
    rescaled = top_w / top_w.sum()

    rows = []
    for rank, i in enumerate(idx):
        t = names[i]
        rows.append({
            "#":              rank + 1,
            "Ticker":         t,
            "Name":           nm.get(t, "")[:30],
            "비중":    f"{rescaled[rank]:.2%}",
            "mu_bl (연환산)": f"{mu_bl[i] * 252:.2%}",
        })
    df = pd.DataFrame(rows)

    col_tbl, col_chart = st.columns([1, 1])

    with col_tbl:
        st.dataframe(df, use_container_width=True, hide_index=True, height=420)

    with col_chart:
        n        = len(rows)
        rev_idx  = list(range(n - 1, -1, -1))   # reversed → highest weight at top
        y_labels = [f"{rows[i]['Ticker']}   {rows[i]['Name'][:18]}" for i in rev_idx]
        x_vals   = [rescaled[i] * 100 for i in rev_idx]
        mu_vals  = [float(rows[i]["mu_bl (연환산)"].rstrip("%")) for i in rev_idx]
        max_v    = max(x_vals) if x_vals else 1.0

        fig = go.Figure(go.Bar(
            y=y_labels,
            x=x_vals,
            orientation="h",
            marker=dict(
                color=x_vals,
                colorscale=BAR_CSCALE,
                cmin=0,
                cmax=max_v * 1.05,
                line=dict(width=0),
            ),
            text=[f"  {v:.1f}%" for v in x_vals],
            textposition="outside",
            textfont=dict(color=CHART_TEXT, size=11),
            cliponaxis=False,
            customdata=mu_vals,
            hovertemplate=(
                "<b>%{y}</b><br>"
                "비중: <b>%{x:.2f}%</b><br>"
                "μ_BL (연환산): %{customdata:.2f}%"
                "<extra></extra>"
            ),
        ))
        fig.update_layout(
            title=dict(
                text=f"Top {top_n} Holdings  ·  100% 재조정",
                font=dict(size=13, color="rgba(255,255,255,0.85)"),
            ),
            paper_bgcolor=CHART_BG,
            plot_bgcolor=CHART_BG,
            font=dict(color=CHART_TEXT, size=11),
            xaxis=dict(
                title=dict(text="비중 (%)", font=dict(color=CHART_TEXT)),
                range=[0, max_v * 1.35],
                showgrid=True,
                gridcolor=CHART_GRID,
                ticksuffix="%",
                tickfont=dict(color=CHART_TEXT),
                showline=False,
                zeroline=False,
            ),
            yaxis=dict(
                automargin=True,
                tickfont=dict(size=10, color="rgba(255,255,255,0.75)"),
                showline=False,
                gridcolor="rgba(0,0,0,0)",
            ),
            height=max(420, n * 36 + 100),
            margin=dict(t=55, b=40, l=10, r=90),
        )
        st.plotly_chart(fig, use_container_width=True)


# ─────────────────────────────────────────────────────────────────────────────
# Section 4 — Backtest
# ─────────────────────────────────────────────────────────────────────────────
def _run_backtest(stage_cfg: dict):
    cfg    = _build_cfg(stage_cfg)
    engine = BacktestEngine(cfg)
    result = engine.run()

    macro_p = cfg.prior.params.get("macro_path", "")
    try:
        rf = float(pd.read_csv(macro_p)["fed_funds_rate"].dropna().iloc[-1]) / 100
    except Exception:
        rf = float(cfg.prior.params.get("risk_free_rate", 0.0))

    metrics = compute_metrics(result, risk_free_rate=rf)
    return result, metrics


def _render_backtest(result, metrics):
    cols = st.columns(7)
    for col, (label, val) in zip(cols, [
        ("총 수익률",  f"{metrics.total_return:+.2%}"),
        ("CAGR",      f"{metrics.cagr:+.2%}"),
        ("변동성",    f"{metrics.volatility:.2%}"),
        ("Sharpe",    f"{metrics.sharpe:.2f}"),
        ("Sortino",   f"{metrics.sortino:.2f}"),
        ("최대낙폭",  f"{metrics.max_drawdown:.2%}"),
        ("Calmar",    f"{metrics.calmar:.2f}"),
    ]):
        col.metric(label, val)

    st.caption(
        f"기간: {metrics.start_date} ~ {metrics.end_date}  ·  "
        f"리밸런싱: {metrics.num_rebalances}회"
    )
    _render_backtest_charts(result)


def _render_backtest_charts(result):
    dates = result.dates
    pv    = result.portfolio_values

    if len(pv) == 0:
        st.warning("포트폴리오 데이터가 없습니다.")
        return

    norm        = pv / pv[0] * 100
    running_max = np.maximum.accumulate(pv)
    drawdown    = (pv / running_max - 1) * 100
    date_strs   = [d.strftime("%Y-%m-%d") for d in dates]

    fig = make_subplots(
        rows=2, cols=1,
        shared_xaxes=True,
        row_heights=[0.65, 0.35],
        vertical_spacing=0.05,
        subplot_titles=("누적 수익  (시작 = 100)", "낙폭 (Drawdown %)"),
    )

    # ── Portfolio: glow + main line ───────────────────────────────────────────
    # 1. Wide transparent trace for glow effect
    fig.add_trace(go.Scatter(
        x=date_strs, y=norm,
        mode="lines",
        line=dict(color=f"rgba(34,211,238,0.12)", width=16),
        showlegend=False, hoverinfo="skip",
    ), row=1, col=1)

    # 2. Baseline for gradient fill (invisible, at min value)
    min_norm = float(min(norm)) * 0.97
    fig.add_trace(go.Scatter(
        x=date_strs, y=[min_norm] * len(date_strs),
        mode="lines",
        line=dict(color="rgba(0,0,0,0)", width=0),
        showlegend=False, hoverinfo="skip",
    ), row=1, col=1)

    # 3. Main portfolio line with gradient fill (tonexty = fills from baseline above)
    fig.add_trace(go.Scatter(
        x=date_strs, y=norm,
        mode="lines",
        name="Portfolio",
        line=dict(color=PORTFOLIO_COL, width=2.2),
        fill="tonexty",
        fillgradient=dict(
            type="vertical",
            colorscale=[[0, "rgba(34,211,238,0)"], [1, "rgba(34,211,238,0.22)"]],
        ),
        hovertemplate="%{x}<br>Index: <b>%{y:.1f}</b><extra></extra>",
    ), row=1, col=1)

    # ── Drawdown: gradient fill (works naturally since values are negative → 0) ─
    fig.add_trace(go.Scatter(
        x=date_strs, y=drawdown,
        mode="lines",
        fill="tozeroy",
        name="Drawdown",
        line=dict(color=DRAWDOWN_COL, width=1.5),
        fillgradient=dict(
            type="vertical",
            colorscale=[[0, "rgba(244,63,94,0.40)"], [1, "rgba(244,63,94,0.02)"]],
        ),
        hovertemplate="%{x}<br>DD: <b>%{y:.2f}%</b><extra></extra>",
    ), row=2, col=1)

    # ── Rebalance markers ─────────────────────────────────────────────────────
    for rd in result.rebalance_dates:
        fig.add_shape(
            type="line",
            xref="x", yref="paper",
            x0=rd.strftime("%Y-%m-%d"), x1=rd.strftime("%Y-%m-%d"),
            y0=0, y1=1,
            line=dict(color=COLORS["rebal"], dash="dot", width=1),
        )

    # ── Layout ────────────────────────────────────────────────────────────────
    fig.update_layout(
        paper_bgcolor=CHART_BG,
        plot_bgcolor=CHART_BG,
        font=dict(color=CHART_TEXT, size=11),
        height=600,
        showlegend=False,
        hovermode="x unified",
        margin=dict(t=65, b=30, l=65, r=20),
    )

    # Subplot title colors
    for ann in fig.layout.annotations:
        ann.font.color = "rgba(255,255,255,0.7)"
        ann.font.size  = 12

    fig.update_yaxes(
        gridcolor=CHART_GRID, zeroline=False, showline=False,
        tickfont=dict(color=CHART_TEXT),
    )
    fig.update_xaxes(
        showgrid=True, gridcolor=CHART_GRID,
        showline=False, zeroline=False,
        tickfont=dict(color=CHART_TEXT),
    )
    fig.update_yaxes(title_text="Index", row=1, col=1)
    fig.update_yaxes(title_text="DD %",  row=2, col=1)

    st.plotly_chart(fig, use_container_width=True)


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────
def main():
    st.title("⚫  Black-Litterman Lab")
    st.divider()

    st.subheader("📡  데이터")
    _render_data_section()
    st.divider()

    with st.spinner("데이터 로딩 중..."):
        if not _ensure_data_loaded():
            st.stop()

    st.subheader("⚙️  파이프라인 설정")
    stage_cfg = _render_pipeline_config()
    st.divider()

    _, col_run, _ = st.columns([3, 2, 3])
    with col_run:
        run_clicked = st.button("▶  RUN PIPELINE", use_container_width=True, type="primary")

    if run_clicked:
        with st.spinner("파이프라인 실행 중..."):
            try:
                out = _run_pipeline(stage_cfg)
                st.session_state.pipeline_result  = out
                st.session_state.run_cfg_snapshot = copy.deepcopy(stage_cfg)
                st.session_state.backtest_result  = None
                st.session_state.bt_metrics       = None
            except Exception as e:
                st.error(f"파이프라인 실패: {e}")

    if st.session_state.pipeline_result is not None:
        st.divider()
        st.subheader("📊  포트폴리오 결과")
        _render_holdings(st.session_state.pipeline_result, top_n=stage_cfg["top_n"])
        st.divider()

        _, col_bt, _ = st.columns([3, 2, 3])
        with col_bt:
            bt_clicked = st.button("📈  백테스트 실행", use_container_width=True)

        if bt_clicked:
            with st.spinner("백테스트 실행 중... (수 분 소요 가능)"):
                try:
                    bt_result, bt_metrics = _run_backtest(st.session_state.run_cfg_snapshot)
                    st.session_state.backtest_result = bt_result
                    st.session_state.bt_metrics      = bt_metrics
                except Exception as e:
                    st.error(f"백테스트 실패: {e}")

        if st.session_state.backtest_result is not None:
            st.divider()
            st.subheader("📈  백테스트 결과")
            _render_backtest(st.session_state.backtest_result, st.session_state.bt_metrics)


if __name__ == "__main__":
    main()
