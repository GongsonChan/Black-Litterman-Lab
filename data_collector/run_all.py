"""
Data collection pipeline — entry point

사용법:
  python run_all.py              # 전체 실행 (중단된 지점부터 재개)
  python run_all.py --reset      # 체크포인트 초기화 후 처음부터 재실행
  python run_all.py --phase 1    # 특정 단계만 실행 (1 / 2 / 3 / 3b / 4)
  python run_all.py --status     # 현재 체크포인트 상태 출력
"""

import argparse
import logging
import sys
import time
from pathlib import Path

import pandas as pd

# Windows 터미널 UTF-8 강제 적용
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

sys.path.insert(0, str(Path(__file__).parent))

from tqdm import tqdm

from collectors.checkpoint import Checkpoint
from collectors.build_assets import run as phase1
from collectors.collect_prices import run as phase2
from collectors.collect_fundamentals import run as phase3
from collectors.collect_macro import run as phase3b
from collectors.near_dedup import run as phase4

# ── 로깅 ───────────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    datefmt="%H:%M:%S",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("data_collector.log", encoding="utf-8", mode="a"),
    ],
)
log = logging.getLogger("pipeline")

# ── 단계 정의 ──────────────────────────────────────────────────────────────────
PHASES: list[tuple] = [
    ("1",  "phase_1_assets",       phase1,  "Universe 구성        → Assets.csv"),
    ("2",  "phase_2_prices",       phase2,  "가격/거래량 수집      → Prices.csv, Volume.csv"),
    ("3",  "phase_3_fundamentals", phase3,  "재무 수집             → Fundamentals.csv"),
    ("3b", "phase_3_macro",        phase3b, "금리/거시 수집        → macro.csv"),
    ("4",  "phase_4_dedup",        phase4,  "Near-Dedup 필터링    → Assets.csv 갱신"),
]
PHASE_MAP = {p[0]: p for p in PHASES}

# --phase 재실행 시 함께 초기화할 ticker 완료 리스트
_PHASE_TICKER_KEYS: dict[str, list[str]] = {
    "2":  ["completed_tickers_prices_us", "completed_tickers_prices_kr"],
    "3":  ["completed_tickers_funda_us",  "completed_tickers_funda_kr"],
}


def _print_header():
    print()
    print("=" * 60)
    print("  Rule-based Quant -- 데이터 수집 파이프라인")
    print("  Ctrl+C 중단 시 진행 저장 -> 재실행으로 재개")
    print("=" * 60)
    print()


def _phase_banner(num: str, desc: str, idx: int, total: int):
    pct = int(idx / total * 100)
    bar = "#" * (pct // 5) + "-" * (20 - pct // 5)
    print()
    print(f"  전체 진행  [{bar}] {pct:3d}%  (Phase {idx}/{total})")
    print(f"  >> Phase {num}: {desc}")
    print(f"  {'-' * 56}")


def main():
    parser = argparse.ArgumentParser(
        description="Rule-based Quant Dashboard — 데이터 수집 파이프라인",
    )
    parser.add_argument("--reset",  action="store_true", help="체크포인트 초기화 후 처음부터 재실행")
    parser.add_argument("--phase",  type=str, default=None,
                        choices=list(PHASE_MAP.keys()), metavar="PHASE",
                        help="특정 단계만 실행: 1 / 2 / 3 / 3b / 4")
    parser.add_argument("--status", action="store_true", help="진행 상황만 출력")
    parser.add_argument("--update", action="store_true", help="마지막 날짜 이후 신규 데이터만 업데이트")
    args = parser.parse_args()

    ckpt = Checkpoint()

    # ── 상태 출력 ──────────────────────────────────────────────────────────────
    if args.status:
        _print_status(ckpt)
        return

    # ── 증분 업데이트 ──────────────────────────────────────────────────────────
    if args.update:
        from collectors.collect_prices       import run_update as prices_update
        from collectors.collect_macro        import run_update as macro_update
        from collectors.collect_fundamentals import run_update as funda_update

        prices_csv = Path("data/final/Prices.csv")
        if not prices_csv.exists():
            print("  Prices.csv 없음 — 먼저 전체 수집을 실행하세요: python run_all.py")
            sys.exit(1)

        last_date    = pd.read_csv(prices_csv, index_col=0, parse_dates=True).index.max()
        update_start = (last_date + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
        update_end   = pd.Timestamp.today().strftime("%Y-%m-%d")

        if pd.Timestamp(update_start) > pd.Timestamp(update_end):
            print(f"  이미 최신 상태입니다. (마지막 날짜: {last_date.date()})")
            sys.exit(0)

        print(f"\n  업데이트 기간: {update_start} ~ {update_end}\n")
        t0 = time.time()
        prices_update(update_start, update_end)
        macro_update(update_start, update_end)
        funda_update()
        elapsed = time.time() - t0
        print(f"\n  [OK] 업데이트 완료! 소요: {elapsed:.0f}초\n")
        return

    # ── 초기화 ────────────────────────────────────────────────────────────────
    if args.reset:
        log.info("체크포인트 초기화 중...")
        ckpt.reset()

    # ── 단계 지정 실행 ────────────────────────────────────────────────────────
    if args.phase:
        num, state_key, fn, desc = PHASE_MAP[args.phase]
        # --phase 는 항상 강제 재실행 (done 상태여도 무조건 실행)
        ckpt.state[state_key] = "pending"
        # 해당 단계의 ticker 완료 리스트도 초기화
        for key in _PHASE_TICKER_KEYS.get(args.phase, []):
            ckpt.state[key] = []
        ckpt.save()
        print(f"\n  >> Phase {num}: {desc}  [강제 재실행]\n")
        t0 = time.time()
        fn(ckpt)
        elapsed = time.time() - t0
        print(f"\n  [OK] 완료 ({elapsed:.0f}초)\n")
        return

    # ── 전체 파이프라인 ───────────────────────────────────────────────────────
    _print_header()

    total = len(PHASES)
    completed = sum(1 for _, key, _, _ in PHASES if ckpt.is_done(key)) 
    print(f"  이미 완료된 단계: {completed}/{total}")

    phase_start_global = time.time()

    for idx, (num, state_key, fn, desc) in enumerate(PHASES, start=1):
        if ckpt.is_done(state_key):
            pct = int(idx / total * 100)
            bar = "#" * (pct // 5) + "-" * (20 - pct // 5)
            print(f"\n  전체 진행  [{bar}] {pct:3d}%  (Phase {idx}/{total})")
            print(f"  ✓ Phase {num} 이미 완료 — 건너뜀: {desc}")
            continue

        _phase_banner(num, desc, idx - 1, total)
        t0 = time.time()

        try:
            fn(ckpt)
        except KeyboardInterrupt:
            elapsed = time.time() - t0
            print(f"\n\n  [!] 중단됨 (경과: {elapsed:.0f}초)")
            print("  진행 상황이 저장되었습니다.")
            print("  재개: python run_all.py\n")
            sys.exit(0)
        except Exception as e:
            log.error(f"Phase {num} 실패: {e}", exc_info=True)
            print(f"\n  [X] Phase {num} 오류 - 수정 후 재실행하면 이어서 진행됩니다.\n")
            sys.exit(1)

        elapsed = time.time() - t0
        pct = int(idx / total * 100)
        bar = "#" * (pct // 5) + "-" * (20 - pct // 5)
        print(f"\n  전체 진행  [{bar}] {pct:3d}%  Phase {num} 완료 ({elapsed:.0f}초)")

    total_elapsed = time.time() - phase_start_global
    print()
    print("=" * 60)
    print(f"  [OK] 모든 단계 완료!  총 소요: {total_elapsed/60:.1f}분")
    print("  출력 파일: Data_collector/data/final/")
    print("=" * 60)
    print()


def _print_status(ckpt: Checkpoint):
    total = len(PHASES)
    done_count = sum(1 for _, key, _, _ in PHASES if ckpt.is_done(key))
    pct = int(done_count / total * 100)
    bar = "#" * (pct // 5) + "-" * (20 - pct // 5)

    print()
    print(f"  전체 진행  [{bar}] {pct:3d}%  ({done_count}/{total} 단계 완료)")
    print(f"  최근 업데이트: {ckpt.state.get('last_updated', '없음')}")
    print()
    print(f"  {'단계':<6} {'상태':<14} {'설명'}")
    print(f"  {'-'*6} {'-'*14} {'-'*40}")
    for num, state_key, _, desc in PHASES:
        status = ckpt.state.get(state_key, "pending")
        icon   = "[V]" if status == "done" else ("[>]" if status == "in_progress" else "[ ]")
        # 티커별 진행도 표시
        extra = ""
        for group in ("prices_us", "prices_kr", "funda_us", "funda_kr"):
            key = f"completed_tickers_{group}"
            if key in ckpt.state and ckpt.state[key]:
                n = len(ckpt.state[key])
                if state_key in ("phase_2_prices", "phase_3_fundamentals"):
                    extra += f" | {group}: {n}개"
        print(f"  {icon} {num:<5} {status:<14} {desc}{extra}")
    print()


if __name__ == "__main__":
    main()
