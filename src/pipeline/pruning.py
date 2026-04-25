"""
Lap pruning for pace baseline.

The raw ingested data contains every lap — including ones that are
useless or actively misleading for tire-degradation modelling:

- Safety Car laps: pack running ~60% of racing speed behind SC
- Virtual Safety Car laps: enforced lap-time delta, not representative
- Yellow flag laps: drivers lift through affected sectors
- Red flag laps: race stopped mid-lap, lap time is garbage
- In-laps (lap ending in pit stop): driver backs off for pit entry
- Out-laps (lap starting from pit lane): cold tires, no flying start
- Lap 1: race start chaos, grid positions, T1 carnage — not pace

The roadmap says 'strict pruning'. We follow that literally: if a lap
is tainted by ANY of the above, it's dropped.

The output is tagged with `IsCleanLap` so downstream code can either
filter on it or keep everything for audit.
"""
from __future__ import annotations

import logging

import pandas as pd

logger = logging.getLogger(__name__)

# TrackStatus is a string that may contain one or more of these codes.
# A lap with TrackStatus "24" had both yellow (2) and Safety Car (4)
# active at some point during it. Any occurrence of a bad code taints
# the whole lap.
#
# 1 = All Clear (green)         -> keep
# 2 = Yellow Flag               -> drop
# 3 = rarely seen in practice   -> conservative: drop
# 4 = Safety Car                -> drop
# 5 = Red Flag                  -> drop
# 6 = Virtual Safety Car        -> drop
# 7 = VSC Ending                -> drop (status 1 marks the real end)
BAD_TRACK_STATUS_CODES = {"2", "3", "4", "5", "6", "7"}

# Valid compound values. Anything else (None, UNKNOWN, nan, empty string,
# stray FastF1 placeholders) gets the lap dropped because we can't model
# degradation for an unknown tire.
VALID_COMPOUNDS = {"SOFT", "MEDIUM", "HARD", "INTERMEDIATE", "WET"}


def _has_bad_track_status(status) -> bool:
    """Return True if the TrackStatus string contains any bad code."""
    if pd.isna(status):
        # Missing status is suspicious; conservative choice is to keep
        # the lap but flag it. Here we keep by returning False (not bad).
        # Missing-status laps are rare and mostly in older seasons.
        return False
    return any(c in BAD_TRACK_STATUS_CODES for c in str(status))


def tag_lap_quality(laps: pd.DataFrame) -> pd.DataFrame:
    """
    Add boolean flag columns describing why each lap is (un)clean.

    This is the 'decision layer'. The actual filtering happens in
    `prune_laps`. Separating them lets us inspect what was removed.

    Flags added:
    - `IsInLap`         : lap ends in a pit stop
    - `IsOutLap`        : lap starts from pit lane
    - `IsFirstLap`      : LapNumber == 1
    - `HasBadStatus`    : any SC/VSC/yellow/red during the lap
    - `HasValidLapTime` : LapTime is not null and positive
    - `HasValidCompound`: Compound is one of SOFT/MEDIUM/HARD/INTER/WET
    - `IsCleanLap`      : true iff ALL of the above are not-bad
    """
    df = laps.copy()

    # In-lap: a pit-stop ends this lap. FastF1 populates PitInTime on
    # the lap during which the car entered the pit lane.
    df["IsInLap"] = df["PitInTime"].notna()

    # Out-lap: this lap started from the pit exit. PitOutTime is the
    # timestamp when the car left pit lane on this lap.
    df["IsOutLap"] = df["PitOutTime"].notna()

    # First lap: standing or rolling race start. Tyres are cold-ish,
    # grid position dominates, T1 chaos. Not representative pace.
    df["IsFirstLap"] = df["LapNumber"] == 1

    # TrackStatus check: vectorized apply. Not the fastest possible
    # (could be done with regex) but more legible, and this runs on
    # ~130k laps total which is trivial.
    df["HasBadStatus"] = df["TrackStatus"].apply(_has_bad_track_status)

    # LapTime validity: after our Step 1 conversion, LapTime is seconds
    # as float. NaN = FastF1 couldn't measure it (common for lap 1,
    # red-flag laps, crash laps). A zero or negative is definitionally
    # garbage.
    df["HasValidLapTime"] = df["LapTime"].notna() & (df["LapTime"] > 0)

    # Compound validity: FastF1 occasionally returns 'None', 'UNKNOWN',
    # 'nan' (literal string!), or empty values when its compound source
    # data is incomplete. We need a real compound value to model tire
    # degradation, so any non-standard value disqualifies the lap.
    # The .astype(str) handles the case where a NaN slipped through and
    # would otherwise raise on the .isin() check.
    df["HasValidCompound"] = df["Compound"].astype(str).isin(VALID_COMPOUNDS)

    # The master flag. A lap survives iff it is not bad in any way.
    df["IsCleanLap"] = (
        ~df["IsInLap"]
        & ~df["IsOutLap"]
        & ~df["IsFirstLap"]
        & ~df["HasBadStatus"]
        & df["HasValidLapTime"]
        & df["HasValidCompound"]
    )

    return df


def prune_laps(laps: pd.DataFrame) -> pd.DataFrame:
    """
    Return only the clean laps. Assumes `tag_lap_quality` has already
    been run; if not, runs it first.
    """
    if "IsCleanLap" not in laps.columns:
        laps = tag_lap_quality(laps)
    clean = laps[laps["IsCleanLap"]].copy()
    logger.info(
        "Pruned %d laps to %d clean laps (%.1f%% retained)",
        len(laps), len(clean), 100.0 * len(clean) / max(len(laps), 1),
    )
    return clean


def summarize_pruning(tagged: pd.DataFrame) -> pd.DataFrame:
    """
    Return a one-row-per-reason summary DataFrame.

    Useful for the diagnostic output — shows exactly where laps were
    lost. Because one lap can be bad for multiple reasons, the counts
    don't sum to (total - clean); they overlap.
    """
    total = len(tagged)
    rows = [
        ("total_laps_in",      total),
        ("in_laps",            int(tagged["IsInLap"].sum())),
        ("out_laps",           int(tagged["IsOutLap"].sum())),
        ("first_laps",         int(tagged["IsFirstLap"].sum())),
        ("bad_track_status",   int(tagged["HasBadStatus"].sum())),
        ("invalid_lap_time",   int((~tagged["HasValidLapTime"]).sum())),
        ("invalid_compound",   int((~tagged["HasValidCompound"]).sum())),
        ("clean_laps_out",     int(tagged["IsCleanLap"].sum())),
    ]
    return pd.DataFrame(rows, columns=["reason", "count"])