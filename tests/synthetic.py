"""
Synthetic lap data for the test suite.

Hand-built frames let the tests run offline (no FastF1 download, no local
dataset, no Gemini key) and plant patterns with known answers: bad laps
that must be pruned, and tyre cliffs at a known lap.
"""
from __future__ import annotations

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


def build_synthetic_clean() -> pd.DataFrame:
    """
    Build a fake clean_laps.parquet-shaped DataFrame.

    20 races x 10 drivers x ~30 clean laps = 6000 rows. Each lap has
    realistic-ish values; lap times have a planted dependence on
    TyreLife and TrackTemp so the model has SOMETHING to learn.
    """
    rng = np.random.default_rng(7)
    rows = []
    circuits = ["Sakhir", "Jeddah", "Melbourne", "Suzuka", "Shanghai",
                "Miami", "Imola", "Monte Carlo", "Barcelona", "Montreal"]
    drivers = [f"DRV{i}" for i in range(10)]
    teams = [f"Team{i // 2}" for i in range(10)]

    for year in (2023, 2024):
        for rnd in range(1, 11):
            circuit = circuits[(rnd - 1) % len(circuits)]
            track_temp = 25.0 + rng.normal(0, 8)
            for d_idx, drv in enumerate(drivers):
                team = teams[d_idx]
                base_lap_time = 90.0 + rng.normal(0, 1.5)  # circuit/driver baseline
                for stint in (1, 2):
                    compound = rng.choice(["SOFT", "MEDIUM", "HARD"])
                    stint_len = rng.integers(8, 22)
                    for stint_lap in range(stint_len):
                        tyre_life = stint_lap + 1
                        # Realistic-ish: tire degradation grows with life,
                        # plus track-temp effect.
                        deg = 0.05 * tyre_life + 0.01 * (track_temp - 25)
                        lap_time = base_lap_time + deg + rng.normal(0, 0.3)
                        global_lap = (stint - 1) * 20 + stint_lap + 1  # rough lap number
                        rows.append({
                            "Year": year,
                            "RoundNumber": rnd,
                            "EventName": f"{circuit} GP",
                            "Circuit": circuit,
                            "Driver": drv,
                            "Team": team,
                            "Stint": stint,
                            "LapNumber": global_lap,
                            "LapTime": lap_time,
                            "Compound": compound,
                            "TyreLife": tyre_life,
                            "TrackTemp": track_temp,
                            "AirTemp": track_temp - 8,
                            "Humidity": 50.0 + rng.normal(0, 10),
                            "WindSpeed": 5.0 + rng.normal(0, 2),
                            "FuelBurnedKg": global_lap * 1.7,
                        })
    df = pd.DataFrame(rows)
    return df


def build_synthetic_clean_with_cliffs() -> pd.DataFrame:
    """
    Each stint has 25 laps. The first 18 are smooth degradation (~+0.05s/lap).
    Laps 19-25 jump by ~1.0s/lap — a clear cliff at lap 19 of the stint.
    """
    rng = np.random.default_rng(11)
    rows = []
    circuits = ["Sakhir", "Jeddah", "Melbourne", "Suzuka", "Shanghai", "Miami"]
    drivers = [f"DRV{i}" for i in range(8)]
    teams = [f"Team{i // 2}" for i in range(8)]

    for year in (2023, 2024):
        for rnd in range(1, 7):
            circuit = circuits[(rnd - 1) % len(circuits)]
            track_temp = 25.0 + rng.normal(0, 5)
            for d_idx, drv in enumerate(drivers):
                team = teams[d_idx]
                base = 90.0 + rng.normal(0, 1.0)
                for stint in (1, 2):
                    compound = rng.choice(["SOFT", "MEDIUM", "HARD"])
                    cliff_lap_in_stint = 18  # cliff happens at lap 18-19 boundary
                    for lap_in_stint in range(25):
                        tyre_life = lap_in_stint + 1
                        if lap_in_stint < cliff_lap_in_stint:
                            deg = 0.05 * lap_in_stint
                        else:
                            # cliff: 1.0s jump at the boundary, then continued bad
                            deg = 0.05 * cliff_lap_in_stint + 1.0 * (lap_in_stint - cliff_lap_in_stint + 1)
                        lap_time = base + deg + rng.normal(0, 0.10)
                        global_lap = (stint - 1) * 25 + lap_in_stint + 1
                        rows.append({
                            "Year": year,
                            "RoundNumber": rnd,
                            "EventName": f"{circuit} GP",
                            "Circuit": circuit,
                            "Driver": drv,
                            "Team": team,
                            "Stint": stint,
                            "LapNumber": global_lap,
                            "LapTime": lap_time,
                            "Compound": compound,
                            "TyreLife": tyre_life,
                            "TrackTemp": track_temp,
                            "AirTemp": track_temp - 8,
                            "Humidity": 50.0,
                            "WindSpeed": 5.0,
                            "FuelBurnedKg": global_lap * 1.7,
                        })
    return pd.DataFrame(rows)
