"""Audit log access and the fixed health rules (PoT: Python does the maths, not the model)."""

import re
from typing import Any

import pandas as pd

from . import config


def load_audit_log() -> pd.DataFrame:
    """Read the CSV fresh each time, so a newly exported log is picked up."""
    df = pd.read_csv(config.AUDIT_LOG).rename(columns={v: k for k, v in config.COLUMN_MAP.items()})
    df["error_message"] = df["error_message"].fillna("")
    df["start_time"] = pd.to_datetime(df["start_time"])
    return df.sort_values("start_time")


def find_bot(name: str, bot_names: list[str]) -> str | None:
    """Match a loose name like 'fx rates bot' to 'CTL_A FX Rates Reconciliation'.
    Returns None when nothing matches or the match is ambiguous."""
    exact = {b.lower(): b for b in bot_names}
    if name.lower().strip() in exact:
        return exact[name.lower().strip()]
    words = [w for w in re.findall(r"[a-z0-9_]+", name.lower()) if w not in {"bot", "the", "robot"}]
    scores = {b: sum(w in b.lower() for w in words) for b in bot_names}
    best = max(scores.values(), default=0)
    matches = [b for b, s in scores.items() if s == best]
    return matches[0] if best > 0 and len(matches) == 1 else None


def calculate_health_metrics(statuses: list[str]) -> dict[str, Any]:
    """Calculate health metrics from run statuses, oldest first."""
    failed = [s.strip().lower() != "success" for s in statuses]
    consecutive = 0
    for is_failed in reversed(failed):
        if not is_failed:
            break
        consecutive += 1
    total = len(statuses)
    return {
        "runs_checked": total,
        "failures": sum(failed),
        "consecutive_failures": consecutive,
        "success_rate_percent": round((total - sum(failed)) / total * 100, 1) if total else None,
        "formula": "success_rate = successful runs / runs checked * 100",
    }


def classify_health(metrics: dict[str, Any]) -> tuple[str, str]:
    """Apply the fixed health rules to the calculated metrics."""
    if metrics["consecutive_failures"] >= 3:
        return "CRITICAL", "Last 3 or more runs all failed."
    if metrics["consecutive_failures"] >= 1 or metrics["failures"] >= 2:
        return "WARNING", "Last run failed, or 2+ failures in recent runs."
    return "HEALTHY", "No recent failure pattern."
