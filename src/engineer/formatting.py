"""
Formatting helpers for race-engineer output.

Centralized so the CLI, the prompt, and the Streamlit dashboard all
display lap times the same way.
"""
from __future__ import annotations

import math


def format_laptime(seconds: float | None, *, signed: bool = False) -> str:
    """
    Format a lap time as M:SS.mmm (the universal F1 convention).

    Examples:
        92.456    -> "1:32.456"
        65.000    -> "1:05.000"
        119.999   -> "1:59.999"

    `signed=True` is used for deltas (degradation, gaps) where we want
    a leading +/- sign:
        +0.567    -> "+0.567s"
        -0.234    -> "-0.234s"

    None or NaN inputs return "—" so the caller doesn't have to guard.
    """
    if seconds is None or (isinstance(seconds, float) and math.isnan(seconds)):
        return "—"

    if signed:
        # Deltas stay in seconds — they're small numbers and the
        # M:SS format would be misleading for negative values.
        return f"{seconds:+.3f}s"

    # Lap time format: M:SS.mmm
    total = float(seconds)
    minutes = int(total // 60)
    remainder = total - minutes * 60
    return f"{minutes}:{remainder:06.3f}"


def format_laptime_short(seconds: float | None) -> str:
    """
    Like format_laptime but drops minutes for sub-60s values.

    Useful for sectors and other short durations:
        32.456 -> "32.456"
        92.456 -> "1:32.456"
    """
    if seconds is None or (isinstance(seconds, float) and math.isnan(seconds)):
        return "—"
    if seconds < 60:
        return f"{seconds:.3f}"
    return format_laptime(seconds)