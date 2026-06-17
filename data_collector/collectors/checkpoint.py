"""
Checkpoint manager — JSON-based save/resume system.

pipeline_state.json tracks:
  - Phase completion status (pending / in_progress / done)
  - Per-ticker download progress for long-running phases
  - Timestamp of last update
"""

import json
import logging
from datetime import datetime
from pathlib import Path

log = logging.getLogger(__name__)

_ROOT = Path(__file__).parent.parent
CHECKPOINT_PATH = _ROOT / "checkpoints" / "pipeline_state.json"

_DEFAULTS: dict = {
    "phase_1_assets":         "pending",
    "phase_2_prices":         "pending",
    "phase_3_fundamentals":   "pending",
    "phase_3_macro":          "pending",
    "phase_4_dedup":          "pending",
    "completed_tickers_prices_us":  [],
    "completed_tickers_prices_kr":  [],
    "completed_tickers_funda_us":   [],
    "completed_tickers_funda_kr":   [],
    "last_updated": None,
}


class Checkpoint:
    def __init__(self):
        CHECKPOINT_PATH.parent.mkdir(parents=True, exist_ok=True)
        self._path = CHECKPOINT_PATH
        self.state = self._load()

    def _load(self) -> dict:
        if self._path.exists():
            with open(self._path, encoding="utf-8") as f:
                saved = json.load(f)
            return {**_DEFAULTS, **saved}
        return _DEFAULTS.copy()

    def save(self):
        self.state["last_updated"] = datetime.now().isoformat()
        with open(self._path, "w", encoding="utf-8") as f:
            json.dump(self.state, f, indent=2, ensure_ascii=False)

    def reset(self):
        self.state = _DEFAULTS.copy()
        self.save()
        log.info("All checkpoints reset")

    def is_done(self, phase: str) -> bool:
        return self.state.get(phase) == "done"

    def mark_done(self, phase: str):
        self.state[phase] = "done"
        self.save()
        log.info(f"✓ Phase '{phase}' complete")

    def mark_in_progress(self, phase: str):
        if self.state.get(phase) != "done":
            self.state[phase] = "in_progress"
            self.save()

    def add_ticker(self, group: str, ticker: str):
        key = f"completed_tickers_{group}"
        if key not in self.state:
            self.state[key] = []
        if ticker not in self.state[key]:
            self.state[key].append(ticker)
            self.save()

    def get_done_tickers(self, group: str) -> set:
        return set(self.state.get(f"completed_tickers_{group}", []))

    def summary(self) -> str:
        lines = ["── Checkpoint status ──"]
        for k, v in self.state.items():
            if k.startswith("phase_"):
                lines.append(f"  {k}: {v}")
        lines.append(f"  last_updated: {self.state.get('last_updated', 'never')}")
        return "\n".join(lines)
