"""
Stint state extraction.

Given (Year, RoundNumber, Driver, LapNumber), figure out what the
"current state" is for the race-engineer query:
  - What compound is the driver on?
  - How old is this set of tires (TyreLife)?
  - Where in the stint are we (lap N of M observed so far)?
  - What's the current lap time?
  - What's the driver's baseline pace?

This is the input to both the cliff projector AND the Gemini prompt.
We isolate it here because Month 3 is going to query stint state in
many places (CLI, Streamlit replay slider, simulated playback).
"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass
class StintState:
    """A snapshot of one driver's stint at a specific lap."""
    # Identity
    year: int
    round_number: int
    event_name: str
    driver: str
    team: str
    compound: str
    stint: int

    # Position in stint
    current_lap: int          # global lap number in the race
    tyre_life: int            # laps on this set of tires
    stint_laps_so_far: int    # laps INTO this stint (different from tyre_life if used set)

    # Pace data
    current_lap_time: float   # most recent observed lap time (seconds)
    driver_baseline: float    # median of 3 fastest clean laps for this driver/race/compound
    degradation_delta: float  # current_lap_time - driver_baseline

    # Conditions at this lap
    track_temp: float
    air_temp: float
    humidity: float
    wind_speed: float
    fuel_burned_kg: float

    # Underlying lap row (handy when downstream code needs more than the headline fields)
    raw_row: pd.Series


def get_stint_state(
    featured_laps: pd.DataFrame,
    year: int,
    round_number: int,
    driver: str,
    lap_number: int,
) -> StintState | None:
    """
    Pull a StintState for the given (race, driver, lap).

    Returns None if no clean lap exists at that exact lap number — could
    be a pit lap that got pruned, an SC lap, or just outside the driver's
    actual stint range.
    """
    mask = (
        (featured_laps["Year"] == year)
        & (featured_laps["RoundNumber"] == round_number)
        & (featured_laps["Driver"] == driver)
        & (featured_laps["LapNumber"] == lap_number)
    )
    rows = featured_laps.loc[mask]
    if rows.empty:
        return None

    row = rows.iloc[0]
    return StintState(
        year=int(row["Year"]),
        round_number=int(row["RoundNumber"]),
        event_name=str(row["EventName"]),
        driver=str(row["Driver"]),
        team=str(row.get("Team", "")),
        compound=str(row["Compound"]),
        stint=int(row["Stint"]),
        current_lap=int(row["LapNumber"]),
        tyre_life=int(row["TyreLife"]) if pd.notna(row["TyreLife"]) else 0,
        stint_laps_so_far=int(row["StintLapsSoFar"]) if pd.notna(row.get("StintLapsSoFar")) else 0,
        current_lap_time=float(row["LapTime"]),
        driver_baseline=float(row["DriverBaseline"]) if pd.notna(row.get("DriverBaseline")) else 0.0,
        degradation_delta=float(row["DegradationDelta"]) if pd.notna(row.get("DegradationDelta")) else 0.0,
        track_temp=float(row["TrackTemp"]) if pd.notna(row.get("TrackTemp")) else 0.0,
        air_temp=float(row["AirTemp"]) if pd.notna(row.get("AirTemp")) else 0.0,
        humidity=float(row["Humidity"]) if pd.notna(row.get("Humidity")) else 0.0,
        wind_speed=float(row["WindSpeed"]) if pd.notna(row.get("WindSpeed")) else 0.0,
        fuel_burned_kg=float(row["FuelBurnedKg"]) if pd.notna(row.get("FuelBurnedKg")) else 0.0,
        raw_row=row,
    )


def list_available_drivers(featured_laps: pd.DataFrame, year: int, round_number: int) -> list[str]:
    """Helper for CLI/UI: which drivers participated in this race?"""
    mask = (featured_laps["Year"] == year) & (featured_laps["RoundNumber"] == round_number)
    return sorted(featured_laps.loc[mask, "Driver"].unique().tolist())


def list_available_laps(
    featured_laps: pd.DataFrame, year: int, round_number: int, driver: str
) -> list[int]:
    """Helper for CLI/UI: which laps does the driver have clean data for?"""
    mask = (
        (featured_laps["Year"] == year)
        & (featured_laps["RoundNumber"] == round_number)
        & (featured_laps["Driver"] == driver)
    )
    return sorted(featured_laps.loc[mask, "LapNumber"].astype(int).unique().tolist())
