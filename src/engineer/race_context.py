"""
Race context — the "what's happening around our driver" view.

The bare model output ('compound MEDIUM, tyre life 12, projected cliff
in 4 laps') is thin. We enrich it with race-level context so Gemini
can give actually-useful advice:

  - Driver's position vs the rest of the field (rough — based on average
    lap pace at the current lap; we don't have actual race position
    from the FastF1 cleaned data without telemetry).
  - Pace trend over the last N laps — getting faster, slower, or steady?
  - Weather trend — track temp rising, falling, or stable?
  - Stint length so far + typical stint length for this compound on
    this circuit (historical reference).

These get folded into the Gemini prompt as additional context.
"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass
class RaceContext:
    """Race-level snapshot at the same lap as a StintState."""
    # Pace/position context
    pace_trend_3_laps: str       # "improving" / "degrading" / "steady"
    pace_trend_value: float       # avg Δ over last 3 laps (s/lap)
    rank_at_lap: int | None       # roughly: where this driver ranks vs others on this lap
    drivers_in_race: int          # total drivers with clean laps at this point

    # Weather context
    track_temp_trend_5_laps: str  # "rising" / "falling" / "stable"
    track_temp_change_value: float  # delta over last 5 laps (°C)

    # Stint context
    avg_stint_length_compound_circuit: float | None  # historical typical stint length

    # Reference values (for the LLM to see directly)
    last_n_laptimes: list[float]  # last 3 laptimes for the same driver
    field_median_laptime_at_lap: float  # all drivers' median lap time at this lap


def _trend_label(value: float, threshold: float) -> str:
    """Label a numeric trend as improving/degrading/steady."""
    if value > threshold:
        return "rising"
    if value < -threshold:
        return "falling"
    return "stable"


def _pace_trend_label(deg_per_lap: float) -> str:
    """Pace-specific labels (positive deg/lap = lap times getting slower)."""
    if deg_per_lap > 0.10:
        return "degrading"
    if deg_per_lap < -0.10:
        return "improving"
    return "steady"


def get_race_context(
    featured_laps: pd.DataFrame,
    year: int,
    round_number: int,
    driver: str,
    lap_number: int,
) -> RaceContext:
    """
    Build a RaceContext for the given (race, driver, lap).

    Robust to missing data — fields that can't be computed are returned
    with sentinel values rather than crashing.
    """
    race_mask = (featured_laps["Year"] == year) & (featured_laps["RoundNumber"] == round_number)
    race = featured_laps.loc[race_mask].copy()

    driver_race = race[race["Driver"] == driver].sort_values("LapNumber")

    # ---- Pace trend over last 3 laps for this driver ----
    last_3 = driver_race[driver_race["LapNumber"] <= lap_number].tail(3)
    if len(last_3) >= 2:
        # Average lap-over-lap delta in seconds
        deltas = last_3["LapTime"].diff().dropna()
        pace_trend_value = float(deltas.mean()) if len(deltas) > 0 else 0.0
    else:
        pace_trend_value = 0.0
    pace_trend_label = _pace_trend_label(pace_trend_value)
    last_n_laptimes = last_3["LapTime"].tolist()

    # ---- Rank at this lap (rough, by average pace last 5 laps) ----
    # Real race position would require knowing actual gaps; we approximate
    # by ranking drivers by their median lap time over the previous 5 laps.
    window_start = max(1, lap_number - 5)
    window = race[(race["LapNumber"] >= window_start) & (race["LapNumber"] <= lap_number)]
    if len(window) > 0:
        median_pace = window.groupby("Driver")["LapTime"].median().sort_values()
        try:
            rank_at_lap = int(median_pace.index.get_loc(driver) + 1)
        except KeyError:
            rank_at_lap = None
        drivers_in_race = len(median_pace)
        field_median_laptime_at_lap = float(median_pace.median())
    else:
        rank_at_lap = None
        drivers_in_race = 0
        field_median_laptime_at_lap = 0.0

    # ---- Track temp trend over last 5 laps ----
    last_5 = driver_race[driver_race["LapNumber"] <= lap_number].tail(5)
    if len(last_5) >= 2 and "TrackTemp" in last_5.columns:
        track_temp_change = float(
            last_5["TrackTemp"].iloc[-1] - last_5["TrackTemp"].iloc[0]
        )
    else:
        track_temp_change = 0.0
    track_temp_trend_label = _trend_label(track_temp_change, threshold=0.5)

    # ---- Historical stint length for this compound on this circuit ----
    current_row = driver_race[driver_race["LapNumber"] == lap_number]
    if not current_row.empty:
        compound = str(current_row.iloc[0]["Compound"])
        circuit = str(current_row.iloc[0].get("Circuit", ""))

        # Look at all OTHER stints (not this driver's current stint) on the
        # same compound at the same circuit to estimate typical length.
        hist = featured_laps[
            (featured_laps["Compound"] == compound)
            & (featured_laps["Circuit"] == circuit)
            & ~(
                (featured_laps["Year"] == year)
                & (featured_laps["RoundNumber"] == round_number)
                & (featured_laps["Driver"] == driver)
            )
        ]
        if not hist.empty:
            stint_lengths = hist.groupby(
                ["Year", "RoundNumber", "Driver", "Stint"]
            ).size()
            avg_stint_length = float(stint_lengths.mean()) if len(stint_lengths) > 0 else None
        else:
            avg_stint_length = None
    else:
        avg_stint_length = None

    return RaceContext(
        pace_trend_3_laps=pace_trend_label,
        pace_trend_value=pace_trend_value,
        rank_at_lap=rank_at_lap,
        drivers_in_race=drivers_in_race,
        track_temp_trend_5_laps=track_temp_trend_label,
        track_temp_change_value=track_temp_change,
        avg_stint_length_compound_circuit=avg_stint_length,
        last_n_laptimes=last_n_laptimes,
        field_median_laptime_at_lap=field_median_laptime_at_lap,
    )
