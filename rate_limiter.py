"""
Thread-safe sliding-window rate limiter for Solver requests.
Persists timestamps to a local JSON file so counts survive server restarts.
"""

import json
import os
import threading
import time
from pathlib import Path
from typing import Dict, List

_LOCK = threading.Lock()
_STATE_FILE = Path(__file__).resolve().parent / ".quota_state.json"


def get_quota_settings() -> Dict[str, int]:
    limit = int(os.environ.get("SOLVER_MAX_REQUESTS", "20") or "20")
    window = int(os.environ.get("SOLVER_WINDOW_SECONDS", "86400") or "86400")
    return {"limit": max(1, limit), "windowSeconds": max(1, window)}


def _load_timestamps() -> List[float]:
    if not _STATE_FILE.is_file():
        return []
    try:
        data = json.loads(_STATE_FILE.read_text(encoding="utf-8"))
        if isinstance(data, list):
            return [float(x) for x in data]
    except Exception:
        pass
    return []


def _save_timestamps(timestamps: List[float]) -> None:
    try:
        _STATE_FILE.write_text(json.dumps(timestamps), encoding="utf-8")
    except Exception:
        pass


def get_quota_status() -> Dict[str, int]:
    cfg = get_quota_settings()
    now = time.time()
    cutoff = now - cfg["windowSeconds"]
    with _LOCK:
        ts = [t for t in _load_timestamps() if t > cutoff]
        _save_timestamps(ts)
        used = len(ts)
        remaining = max(0, cfg["limit"] - used)
        reset_in = int(max(0, (ts[0] + cfg["windowSeconds"]) - now)) if ts else 0
        return {
            "limit": cfg["limit"],
            "used": used,
            "remaining": remaining,
            "windowSeconds": cfg["windowSeconds"],
            "resetInSeconds": reset_in,
        }


def consume_solve_quota() -> Dict[str, int]:
    """Check and consume 1 solve slot. Raises ValueError if limit exceeded."""
    cfg = get_quota_settings()
    now = time.time()
    cutoff = now - cfg["windowSeconds"]
    with _LOCK:
        ts = [t for t in _load_timestamps() if t > cutoff]
        if len(ts) >= cfg["limit"]:
            reset_in = int(max(1, (ts[0] + cfg["windowSeconds"]) - now))
            _save_timestamps(ts)
            raise ValueError(f"Solve limit reached ({cfg['limit']}/{cfg['limit']}). Reset in {reset_in}s.")
        ts.append(now)
        _save_timestamps(ts)
        remaining = max(0, cfg["limit"] - len(ts))
        reset_in = int(max(0, (ts[0] + cfg["windowSeconds"]) - now))
        return {
            "limit": cfg["limit"],
            "used": len(ts),
            "remaining": remaining,
            "windowSeconds": cfg["windowSeconds"],
            "resetInSeconds": reset_in,
        }
