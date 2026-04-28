"""
Single-stint cliff projection wrapper.

Wraps Month 2's project_cliff_for_stint() so callers can pass a
StintState rather than a raw FastF1 row.

NOTE on thresholds: Month 2's calibrated thresholds (saved in
calibrated_thresholds.csv) settled at the lowest candidate (T=0.5s)
across all compounds. That's appropriate for the cliff-classifier
EVALUATION (matching predictions to historical ground truth in
training data) but produces too-eager "cliff next lap" predictions
when used by the engineer at random mid-stint moments.

The engineer needs different threshold semantics — "is the tire
genuinely in the falling-off regime?" rather than "could a cliff
plausibly be claimed here?" So we provide hand-picked defaults
(ENGINEER_DEFAULT_THRESHOLDS) tuned for that question.

Callers can still pass calibrated thresholds explicitly via
abs_delta_thresholds if they want the classifier semantics.
"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from src.engineer.stint_state import StintState
from src.models.cliff import project_cliff_for_stint, PROJECTION_HORIZON_LAPS


# Hand-picked thresholds for the engineer use case. These are higher
# than the calibrated ones (which all picked 0.5s) because they reflect
# "tire is genuinely falling off" rather than "any noticeable degradation."
#
# Per compound:
#   SOFT  : decays fastest, cliff at ~1.0s past baseline
#   MEDIUM: middle, cliff at ~1.5s past baseline
#   HARD  : most durable, cliff at ~2.0s past baseline
ENGINEER_DEFAULT_THRESHOLDS = {
    "SOFT": 1.0,
    "MEDIUM": 1.5,
    "HARD": 2.0,
}

# Confidence band reflects v1 cliff classifier real-world MAE (~4-5 laps).
# Honest signal to the user that prediction precision is limited.
DEFAULT_CONFIDENCE_BAND = 4


@dataclass
class CliffProjection:
    """The result of projecting a cliff for one stint state."""

    projected_cliff_lap: int | None     # global lap number, or None if no cliff in horizon
    laps_to_cliff: int | None           # cliff_lap - current_lap (None if no cliff)
    confidence_window: tuple[int, int]  # (lower, upper) bound; ~±4 laps real-world MAE
    horizon_laps: int                   # how many future laps were inspected
    abs_delta_threshold: float          # the threshold used (per compound)
    projection_table: pd.DataFrame      # full table of predicted future laps

    # Already-past-cliff signal. When True, the seed lap is ALREADY in
    # the degraded regime — the cliff is not in the future, it's now.
    # Gemini's prompt template uses this to avoid saying "cliff in N
    # laps" when the answer should be "you're past the cliff."
    already_at_cliff: bool = False
    seed_lap_delta: float = 0.0         # the seed lap's actual degradation delta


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

    abs_delta_thresholds : optional per-compound override. If None,
        uses ENGINEER_DEFAULT_THRESHOLDS. To use Month 2's calibrated
        thresholds, pass them explicitly.

    Two-stage logic:
      1. ALREADY-AT-CLIFF GUARD: if the seed lap's current degradation
         delta exceeds the threshold, the tire is already past the cliff.
         No need to project forward; return projected_cliff_lap = current
         lap with already_at_cliff=True.
      2. FORWARD PROJECTION: otherwise, run the model forward through
         hypothetical future laps and find when it crosses the threshold.
    """
    # --- Resolve threshold ---
    if abs_delta_thresholds is None:
        abs_delta_thresholds = ENGINEER_DEFAULT_THRESHOLDS
    threshold = abs_delta_thresholds.get(
        stint_state.compound, ENGINEER_DEFAULT_THRESHOLDS.get(stint_state.compound, 1.5)
    )

    # --- No model for this compound (INTERMEDIATE / WET) ---
    if stint_state.compound not in models:
        return CliffProjection(
            projected_cliff_lap=None,
            laps_to_cliff=None,
            confidence_window=(0, 0),
            horizon_laps=horizon,
            abs_delta_threshold=threshold,
            projection_table=pd.DataFrame(),
            already_at_cliff=False,
            seed_lap_delta=stint_state.degradation_delta,
        )

    # --- Already-at-cliff guard ---
    # If the driver's CURRENT lap is already past the threshold, we
    # don't project forward — the cliff is already here. This catches
    # cases like Monaco LEC lap 45 (deg +2.994s on a 44-lap-old HARD)
    # where the model would otherwise predict a cliff at lap 46 even
    # though the cliff actually happened ~30 laps ago.
    if stint_state.degradation_delta >= threshold:
        return CliffProjection(
            projected_cliff_lap=stint_state.current_lap,
            laps_to_cliff=0,
            confidence_window=(stint_state.current_lap, stint_state.current_lap),
            horizon_laps=horizon,
            abs_delta_threshold=threshold,
            projection_table=pd.DataFrame(),
            already_at_cliff=True,
            seed_lap_delta=stint_state.degradation_delta,
        )

    # --- Forward projection ---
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
        already_at_cliff=False,
        seed_lap_delta=stint_state.degradation_delta,
    )