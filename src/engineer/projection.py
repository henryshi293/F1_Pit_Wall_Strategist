"""
Single-stint cliff projection wrapper.

This wraps Month 2's project_cliff_for_stint() so callers can pass a
StintState rather than constructing the seed-lap row by hand. Keeps
the engineer module decoupled from the lower-level model API.
"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from src.engineer.stint_state import StintState
from src.models.cliff import project_cliff_for_stint, PROJECTION_HORIZON_LAPS


@dataclass
class CliffProjection:
    """The result of projecting a cliff for one stint state."""
    projected_cliff_lap: int | None       # global lap number, or None if no cliff in horizon
    laps_to_cliff: int | None             # cliff_lap - current_lap (None if no cliff)
    confidence_window: tuple[int, int]    # (lower, upper) bound; reflects v1 ±2-lap MAE-ish uncertainty
    horizon_laps: int                     # how many future laps were inspected
    abs_delta_threshold: float            # the threshold used (per compound)
    projection_table: pd.DataFrame        # full table of predicted future laps


# Hand-picked uncertainty band reflecting v1 cliff classifier MAE (~4-5 laps).
# Wider than the roadmap's ±2 because we're being honest about real-world performance.
DEFAULT_CONFIDENCE_BAND = 4


def project_cliff(
    stint_state: StintState,
    models: dict,
    encoders: dict,
    abs_delta_thresholds: dict | None = None,
    horizon: int = PROJECTION_HORIZON_LAPS,
    confidence_band: int = DEFAULT_CONFIDENCE_BAND,
) -> CliffProjection:
    """
    Project the cliff for a given stint state.

    abs_delta_thresholds: per-compound thresholds. If absent, use 1.5s.
    """
    if abs_delta_thresholds is None:
        abs_delta_thresholds = {}
    threshold = abs_delta_thresholds.get(stint_state.compound, 1.5)

    if stint_state.compound not in models:
        # No model for this compound (INTERMEDIATE / WET / unknown)
        return CliffProjection(
            projected_cliff_lap=None,
            laps_to_cliff=None,
            confidence_window=(0, 0),
            horizon_laps=horizon,
            abs_delta_threshold=threshold,
            projection_table=pd.DataFrame(),
        )

    model = models[stint_state.compound]
    enc = encoders[stint_state.compound]
    seed_row = stint_state.raw_row

    projected_lap, projection_df = project_cliff_for_stint(
        seed_lap=seed_row,
        driver_baseline=stint_state.driver_baseline,
        model=model,
        encoders=enc,
        horizon=horizon,
        abs_delta_threshold=threshold,
    )

    if projected_lap is not None:
        laps_to_cliff = projected_lap - stint_state.current_lap
        window = (
            max(stint_state.current_lap + 1, projected_lap - confidence_band),
            projected_lap + confidence_band,
        )
    else:
        laps_to_cliff = None
        window = (0, 0)

    return CliffProjection(
        projected_cliff_lap=projected_lap,
        laps_to_cliff=laps_to_cliff,
        confidence_window=window,
        horizon_laps=horizon,
        abs_delta_threshold=threshold,
        projection_table=projection_df,
    )
