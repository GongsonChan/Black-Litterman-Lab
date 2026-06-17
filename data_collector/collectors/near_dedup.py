"""
Phase 4 — Near-Deduplication → Assets.csv is_active 업데이트

알고리즘:
  1. Prices.csv 에서 일별 수익률 계산
  2. 모든 자산 쌍의 상관계수 행렬 계산
  3. corr >= CORR_THRESHOLD 인 쌍에서 시총이 작은 쪽 is_active = False
  4. 업데이트된 Assets.csv + correlation_matrix.csv 저장

Note:
  - 동일 market/asset_type 내에서만 dedup 적용 (US 주식 ↔ KR 주식 간 dedup 제외)
  - ETF/Bond 는 corr이 높아도 서로 다른 섹터면 유지
"""

import logging
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from collectors.checkpoint import Checkpoint
from config.universe import CORR_THRESHOLD

log   = logging.getLogger(__name__)
_ROOT = Path(__file__).parent.parent
FINAL = _ROOT / "data" / "final"

_SAME_GROUP_RULES = [
    ("US", "stock"),
    ("KR", "stock"),
    ("US", "etf"),
    ("US", "bond_proxy"),
]


def run(ckpt: Checkpoint):
    phase = "phase_4_dedup"
    if ckpt.is_done(phase):
        log.info("Phase 4 이미 완료 — 건너뜀")
        return

    ckpt.mark_in_progress(phase)

    prices = pd.read_csv(FINAL / "Prices.csv", index_col=0, parse_dates=True)
    assets = pd.read_csv(FINAL / "Assets.csv")

    returns = prices.pct_change().dropna(how="all")
    corr    = returns.corr()

    # 시총 조회
    cap_map: dict[str, float] = assets.set_index("ticker")["market_cap"].fillna(0).to_dict()
    type_map: dict[str, str]  = assets.set_index("ticker")["asset_type"].to_dict()
    mkt_map:  dict[str, str]  = assets.set_index("ticker")["market"].to_dict()

    to_deactivate: set[str] = set()
    log.info(f"상관계수 임계값: {CORR_THRESHOLD}")

    tickers     = [t for t in corr.columns if t in cap_map]
    total_pairs = len(tickers) * (len(tickers) - 1) // 2

    with tqdm(
        total=total_pairs, desc="Phase 4 | Dedup 검사",
        unit="pair", colour="red",
        bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} ({percentage:.0f}%) [{elapsed}<{remaining}]",
    ) as pbar:
        for i in range(len(tickers)):
            for j in range(i + 1, len(tickers)):
                pbar.update(1)
                t1, t2 = tickers[i], tickers[j]

                if t1 in to_deactivate or t2 in to_deactivate:
                    continue

                c = corr.loc[t1, t2]
                if pd.isna(c) or c < CORR_THRESHOLD:
                    continue

                same_group = (
                    mkt_map.get(t1) == mkt_map.get(t2)
                    and type_map.get(t1) == type_map.get(t2)
                )
                if not same_group:
                    continue

                cap1, cap2 = cap_map.get(t1, 0) or 0, cap_map.get(t2, 0) or 0
                loser = t2 if cap1 >= cap2 else t1
                to_deactivate.add(loser)
                pbar.set_postfix(deactivated=len(to_deactivate), refresh=False)
                log.info(f"  Dedup: {t1} <-> {t2}  corr={c:.3f}  -> {loser} 비활성화")

    log.info(f"비활성화 대상: {len(to_deactivate)}개")
    assets["is_active"] = ~assets["ticker"].isin(to_deactivate)

    assets.to_csv(FINAL / "Assets.csv", index=False, encoding="utf-8-sig")
    corr.to_csv(FINAL / "correlation_matrix.csv", encoding="utf-8-sig")

    active_n = assets["is_active"].sum()
    log.info(f"최종 활성 자산: {active_n} / {len(assets)}개")

    ckpt.mark_done(phase)
