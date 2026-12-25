"""Stage 1: lap-quality tagging, pruning and fuel correction."""
from __future__ import annotations

import pytest

from src.pipeline.fuel import add_fuel_corrections
from src.pipeline.pruning import prune_laps, summarize_pruning, tag_lap_quality
from tests.synthetic import build_synthetic_laps


@pytest.fixture(scope="module")
def tagged():
    return tag_lap_quality(build_synthetic_laps())


@pytest.fixture(scope="module")
def corrected(tagged):
    return add_fuel_corrections(prune_laps(tagged))


def _lap(df, driver, lap_number):
    return df[(df["Driver"] == driver) & (df["LapNumber"] == lap_number)].iloc[0]


@pytest.mark.parametrize("driver, lap_number, flag", [
    ("VER", 1, "IsFirstLap"),
    ("VER", 10, "IsInLap"),
    ("VER", 11, "IsOutLap"),
    ("VER", 15, "HasBadStatus"),   # Safety Car
    ("HAM", 5, "HasBadStatus"),    # yellow flag
    ("HAM", 12, "HasBadStatus"),   # Virtual Safety Car
    ("HAM", 17, "HasBadStatus"),   # red flag
])
def test_bad_laps_are_flagged(tagged, driver, lap_number, flag):
    lap = _lap(tagged, driver, lap_number)
    assert lap[flag]
    assert not lap["IsCleanLap"]


def test_missing_lap_time_is_not_clean(tagged):
    lap = _lap(tagged, "HAM", 13)
    assert not lap["HasValidLapTime"]
    assert not lap["IsCleanLap"]


def test_green_flag_lap_is_clean(tagged):
    assert _lap(tagged, "VER", 3)["IsCleanLap"]


def test_pruning_keeps_exactly_the_clean_laps(tagged):
    clean = prune_laps(tagged)
    dropped = {
        driver: set(tagged.loc[tagged["Driver"] == driver, "LapNumber"])
        - set(clean.loc[clean["Driver"] == driver, "LapNumber"])
        for driver in ("VER", "HAM")
    }
    assert dropped == {"VER": {1, 10, 11, 15}, "HAM": {1, 5, 8, 9, 12, 13, 17}}

    summary = summarize_pruning(tagged).set_index("reason")["count"]
    assert summary["total_laps_in"] == 40
    assert summary["clean_laps_out"] == len(clean) == 29


@pytest.mark.parametrize("column", [
    "FuelCorrectedLapTime_simple", "FuelCorrectedLapTime_circuit",
])
def test_fuel_correction_removes_the_heavy_car_penalty(corrected, column):
    early_lap = _lap(corrected, "VER", 3)
    assert early_lap[column] < early_lap["LapTime"]

    # No laps remaining means no fuel penalty left to remove.
    last_lap = _lap(corrected, "VER", 20)
    assert last_lap[column] == pytest.approx(last_lap["LapTime"])
