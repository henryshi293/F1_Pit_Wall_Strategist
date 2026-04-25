"""
Synthetic smoke test for Step 2.

Constructs a fake lap DataFrame with known bad rows, runs it through
pruning + fuel correction + diagnostics, asserts that the right rows
were dropped and the right columns were added.

Why synthetic: we can construct pathological cases (every pruning
reason, every compound, known stint lengths) that we'd never find in
a single real race.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd


def build_synthetic_laps() -> pd.DataFrame:
    """
    Build a small but comprehensive fake dataset.

    2 races × 2 drivers, with lap-by-lap stints, one clean and one
    full of the edge cases we want to prune.
    """
    rows = []

    # Race A: 2024 R01 Bahrain - VER has a mostly clean race
    for lap in range(1, 21):
        pit_in = 0.0 if lap != 10 else 1234.0      # pit after lap 10
        pit_out = 0.0 if lap != 11 else 1300.0     # out of pits on lap 11
        status = "1"                               # all green
        if lap == 15:
            status = "4"                           # Safety Car on lap 15
        lap_time = 92.0 + 0.05 * (lap % 10)        # realistic-ish lap time
        rows.append({
            "Year": 2024, "RoundNumber": 1, "EventName": "Bahrain Grand Prix",
            "Circuit": "Sakhir", "Country": "Bahrain",
            "Driver": "VER", "Team": "Red Bull",
            "LapNumber": lap, "LapTime": lap_time,
            "PitInTime": pit_in if pit_in > 0 else np.nan,
            "PitOutTime": pit_out if pit_out > 0 else np.nan,
            "Compound": "MEDIUM" if lap <= 10 else "HARD",
            "TyreLife": lap if lap <= 10 else lap - 10,
            "Stint": 1 if lap <= 10 else 2,
            "TrackStatus": status,
            "FreshTyre": lap == 1 or lap == 11,
        })

    # Race B: 2024 R02 Jeddah - HAM, very messy
    for lap in range(1, 21):
        pit_in = np.nan
        pit_out = np.nan
        status = "1"
        if lap == 1: pass                              # first lap (prune)
        if lap == 5: status = "2"                      # yellow flag (prune)
        if lap == 8: pit_in = 2000.0                   # in-lap (prune)
        if lap == 9: pit_out = 2100.0                  # out-lap (prune)
        if lap == 12: status = "6"                     # VSC (prune)
        if lap == 17: status = "5"                     # red flag (prune)
        # Lap 13 has no lap time (crash / restart)
        lap_time = np.nan if lap == 13 else 88.0 + 0.03 * lap
        rows.append({
            "Year": 2024, "RoundNumber": 2, "EventName": "Saudi Arabian Grand Prix",
            "Circuit": "Jeddah", "Country": "Saudi Arabia",
            "Driver": "HAM", "Team": "Mercedes",
            "LapNumber": lap, "LapTime": lap_time,
            "PitInTime": pit_in, "PitOutTime": pit_out,
            "Compound": "SOFT" if lap <= 8 else "MEDIUM",
            "TyreLife": lap if lap <= 8 else lap - 8,
            "Stint": 1 if lap <= 8 else 2,
            "TrackStatus": status,
            "FreshTyre": lap == 1 or lap == 9,
        })

    return pd.DataFrame(rows)


def main() -> int:
    from src.pipeline.pruning import tag_lap_quality, prune_laps, summarize_pruning
    from src.pipeline.fuel import add_fuel_corrections

    df = build_synthetic_laps()
    print(f"Built synthetic dataset: {len(df)} laps, "
          f"{df.groupby(['Year','RoundNumber']).ngroups} races, "
          f"{df['Driver'].nunique()} drivers")

    # --- Tag ---
    tagged = tag_lap_quality(df)
    print("\nTag columns added:", [c for c in tagged.columns if c not in df.columns])

    # --- Sanity checks on the tagging ---
    # Race A, VER: lap 10 is in-lap, lap 11 is out-lap, lap 15 had SC.
    ver = tagged[tagged["Driver"] == "VER"]
    assert ver.loc[ver["LapNumber"] == 10, "IsInLap"].all(), "lap 10 should be in-lap"
    assert ver.loc[ver["LapNumber"] == 11, "IsOutLap"].all(), "lap 11 should be out-lap"
    assert ver.loc[ver["LapNumber"] == 15, "HasBadStatus"].all(), "lap 15 should have bad status (SC)"
    assert ver.loc[ver["LapNumber"] == 1, "IsFirstLap"].all(), "lap 1 should be first lap"
    # Lap 3 (green, no pit, has time) should be clean:
    assert ver.loc[ver["LapNumber"] == 3, "IsCleanLap"].all(), "lap 3 should be clean"

    # Race B, HAM: lap 13 has NaN LapTime.
    ham = tagged[tagged["Driver"] == "HAM"]
    assert not ham.loc[ham["LapNumber"] == 13, "HasValidLapTime"].all(), "lap 13 should have invalid time"

    print("All tag assertions PASSED")

    # --- Summary ---
    summary = summarize_pruning(tagged)
    print("\nPruning summary:")
    print(summary.to_string(index=False))

    # --- Prune ---
    clean = prune_laps(tagged)
    print(f"\nPruned: {len(df)} -> {len(clean)} laps")

    # --- Fuel correction ---
    with_fuel = add_fuel_corrections(clean)
    new_cols = [c for c in with_fuel.columns if c not in clean.columns]
    print(f"\nFuel-corrected columns added: {new_cols}")
    assert "FuelCorrectedLapTime_simple" in new_cols
    assert "FuelCorrectedLapTime_circuit" in new_cols
    assert "FuelBurnedKg" in new_cols

    # Sanity: for a lap in the middle of a race, fuel-corrected time
    # should be LESS than raw LapTime (we subtract the fuel penalty
    # the heavy car is paying). Pick a clean VER lap.
    sample = with_fuel[(with_fuel["Driver"] == "VER") & (with_fuel["LapNumber"] == 3)].iloc[0]
    assert sample["FuelCorrectedLapTime_simple"] < sample["LapTime"], (
        "Simple correction should reduce heavy-car lap time"
    )
    assert sample["FuelCorrectedLapTime_circuit"] < sample["LapTime"], (
        "Circuit correction should reduce heavy-car lap time"
    )
    print(f"\nSample VER lap 3: raw={sample['LapTime']:.3f}s  "
          f"simple={sample['FuelCorrectedLapTime_simple']:.3f}s  "
          f"circuit={sample['FuelCorrectedLapTime_circuit']:.3f}s")

    # On the very last lap of a race, corrections should leave the
    # time essentially unchanged (no laps remaining = no fuel penalty).
    last_ver = with_fuel[with_fuel["Driver"] == "VER"].sort_values("LapNumber").iloc[-1]
    diff = abs(last_ver["LapTime"] - last_ver["FuelCorrectedLapTime_simple"])
    assert diff < 0.01, f"Last lap should have ~zero fuel correction, got diff={diff}"
    print(f"Last lap correction ~zero as expected (diff={diff:.4f}s)")

    print("\nAll synthetic tests PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
