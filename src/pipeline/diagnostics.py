"""
Diagnostic plots for the cleaning step.

Produces two plots that together answer 'did our cleaning do
something sensible?':

1. pace_before_after.png
     Overlay of raw vs cleaned lap times across a representative race.
     You should see the raw curve littered with high outliers (SC laps,
     pit laps) and the cleaned curve a smooth-ish decreasing band.

2. fuel_correction_effect.png
     For one stint, show raw LapTime vs FuelCorrectedLapTime_simple vs
     FuelCorrectedLapTime_circuit. The raw curve should trend DOWN over
     the stint (fuel burn + tire warm-up), the corrected curves should
     be flatter or trend UP (pure tire deg).

These are sanity checks, not final visualizations. They exist to catch
bugs: if the 'cleaned' pace still shows 95-second Monaco laps, we
missed a filter somewhere.
"""
from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

logger = logging.getLogger(__name__)


def plot_pace_before_after(
    raw_tagged: pd.DataFrame,
    output_path: Path,
    year: int | None = None,
    round_number: int | None = None,
) -> Path | None:
    """
    Plot one driver's full-race pace before vs after cleaning.

    Picks a race and driver automatically if not specified.
    """
    # Pick a race: prefer the most recent full-data race we have.
    if year is None or round_number is None:
        pick = raw_tagged[["Year", "RoundNumber"]].drop_duplicates().sort_values(
            ["Year", "RoundNumber"]
        ).iloc[-1]
        year, round_number = int(pick["Year"]), int(pick["RoundNumber"])

    race = raw_tagged[
        (raw_tagged["Year"] == year)
        & (raw_tagged["RoundNumber"] == round_number)
    ]
    if race.empty:
        logger.warning("No data for %s R%s", year, round_number)
        return None

    # Pick the driver who completed the most laps in this race. That
    # usually gives us a full-distance pace curve to plot.
    most_laps_driver = (
        race.groupby("Driver")["LapNumber"].count().idxmax()
    )
    driver_laps = race[race["Driver"] == most_laps_driver].sort_values("LapNumber")

    fig, ax = plt.subplots(figsize=(12, 5))

    # Raw: all laps, including the gunk.
    ax.plot(
        driver_laps["LapNumber"], driver_laps["LapTime"],
        marker="o", markersize=3, linewidth=0.8, alpha=0.4,
        label="Raw (all laps)", color="#888888",
    )
    # Cleaned: only IsCleanLap==True.
    clean = driver_laps[driver_laps["IsCleanLap"]]
    ax.plot(
        clean["LapNumber"], clean["LapTime"],
        marker="o", markersize=4, linewidth=1.2,
        label="Clean (pruned)", color="#e10600",  # F1 red
    )

    event_name = driver_laps["EventName"].iloc[0] if "EventName" in driver_laps.columns else ""
    ax.set_title(f"Pace curve before vs after pruning — {year} R{round_number:02d} {event_name} — {most_laps_driver}")
    ax.set_xlabel("Lap number")
    ax.set_ylabel("Lap time (seconds)")
    ax.legend(loc="upper right")
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(output_path, dpi=120)
    plt.close(fig)
    logger.info("Saved %s", output_path)
    return output_path


def plot_fuel_correction_effect(
    clean_with_fuel: pd.DataFrame,
    output_path: Path,
) -> Path | None:
    """
    For one driver-stint, plot raw vs simple-corrected vs circuit-corrected.

    Picks the longest stint in the dataset automatically. A long stint
    gives the clearest view of both fuel-burn and tire-deg signals.
    """
    required = {"LapTime", "FuelCorrectedLapTime_simple",
                "FuelCorrectedLapTime_circuit", "Stint", "Driver",
                "Year", "RoundNumber", "LapNumber"}
    missing = required - set(clean_with_fuel.columns)
    if missing:
        logger.warning("Cannot plot fuel correction; missing columns: %s", missing)
        return None

    # Find the longest single stint in the whole dataset.
    stint_keys = ["Year", "RoundNumber", "Driver", "Stint"]
    stint_lengths = clean_with_fuel.groupby(stint_keys).size()
    if stint_lengths.empty:
        return None
    longest_stint_key = stint_lengths.idxmax()
    y, r, drv, st = longest_stint_key

    stint = clean_with_fuel[
        (clean_with_fuel["Year"] == y)
        & (clean_with_fuel["RoundNumber"] == r)
        & (clean_with_fuel["Driver"] == drv)
        & (clean_with_fuel["Stint"] == st)
    ].sort_values("LapNumber")

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(stint["LapNumber"], stint["LapTime"],
            marker="o", label="Raw LapTime", color="#888888")
    ax.plot(stint["LapNumber"], stint["FuelCorrectedLapTime_simple"],
            marker="s", label="Simple fuel-corrected", color="#0090d0")
    ax.plot(stint["LapNumber"], stint["FuelCorrectedLapTime_circuit"],
            marker="^", label="Circuit-aware fuel-corrected", color="#e10600")

    compound = stint["Compound"].iloc[0] if "Compound" in stint.columns else ""
    event_name = stint["EventName"].iloc[0] if "EventName" in stint.columns else ""
    ax.set_title(
        f"Fuel correction effect — {int(y)} R{int(r):02d} {event_name} — {drv} — stint {int(st)} ({compound})"
    )
    ax.set_xlabel("Lap number")
    ax.set_ylabel("Lap time (seconds)")
    ax.legend(loc="best")
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(output_path, dpi=120)
    plt.close(fig)
    logger.info("Saved %s", output_path)
    return output_path
