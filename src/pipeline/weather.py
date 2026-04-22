"""
Weather enrichment.

FastF1 gives us weather as a separate time-indexed DataFrame. We need
to join it onto each lap because tire degradation is dominated by
track temperature. A SOFT at 25°C track temp is a different animal
from a SOFT at 55°C.

Strategy: for each lap, find the weather reading closest to the lap's
start time. This is a classic asof-merge.
"""
from __future__ import annotations

import logging

import pandas as pd

logger = logging.getLogger(__name__)


def attach_weather(laps: pd.DataFrame, session) -> pd.DataFrame:
    """
    Merge the session's weather data onto each lap by time.

    Adds columns: AirTemp, TrackTemp, Humidity, Pressure, Rainfall,
    WindSpeed, WindDirection.
    """
    if session.weather_data is None or len(session.weather_data) == 0:
        logger.warning("No weather data available for session")
        # Fill with NaN so downstream code doesn't KeyError
        for col in ["AirTemp", "TrackTemp", "Humidity", "Pressure",
                    "Rainfall", "WindSpeed", "WindDirection"]:
            laps[col] = pd.NA
        return laps

    weather = session.weather_data.copy()

    # Both frames need to be sorted by time for merge_asof.
    laps_sorted = laps.sort_values("LapStartTime").reset_index(drop=False)
    weather_sorted = weather.sort_values("Time").reset_index(drop=True)

    # merge_asof with direction="nearest" finds the weather reading
    # closest to each lap's start, regardless of whether it was just
    # before or just after.
    merged = pd.merge_asof(
        laps_sorted,
        weather_sorted,
        left_on="LapStartTime",
        right_on="Time",
        direction="nearest",
        suffixes=("", "_weather"),
    )

    # Restore original row order and drop the helper columns.
    merged = merged.sort_values("index").drop(columns=["index", "Time"], errors="ignore")
    return merged.reset_index(drop=True)
