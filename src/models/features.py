"""
Feature engineering for the degradation models.

Input:  data/processed/clean_laps.parquet (from Step 2)
Output: model-ready X (features) and y (target) DataFrames

Why DegradationDelta as the target (not raw LapTime):
  Raw lap time is dominated by factors we don't want to model:
  car pace (Williams 2020 vs Red Bull 2024 differs by ~6s),
  circuit (Monaco 75s vs Spa 106s), wet vs dry conditions.
  Even with one-hot Driver/Team/Circuit features, the model can't
  reliably extrapolate to test races with conditions it never saw.

  Instead, we predict DegradationDelta = LapTime - DriverBaseline,
  where DriverBaseline is the driver's normal pace in this race on
  this compound. This strips out:
    - Absolute car pace (it's relative to the same driver)
    - Circuit pace (it's relative to the same race)
    - Compound base pace (it's relative to the same compound)
  What remains: how much slower this lap is than normal — i.e.,
  pure tire degradation, weather-influence, and traffic effects.

  This is also what F1 strategists actually care about: not "what
  will this lap time be?" but "how much pace are we losing right now?"

Baseline computation:
  For each (Year, RoundNumber, Driver, Compound), compute the median
  of the 3 fastest clean laps. The median is more robust than the min
  (which is sensitive to a single outlier fast lap), and 3 is a small
  enough number that we capture true peak pace without averaging in
  late-stint degraded laps.

  Stints with fewer than 3 laps are excluded (we can't establish a
  baseline from 1-2 laps).
"""
from __future__ import annotations

import logging

import pandas as pd

logger = logging.getLogger(__name__)


# Numeric features fed to the model. Note: TyreLife is THE key feature.
NUMERIC_FEATURES = [
    "TyreLife",            # laps on this tire — the headline degradation driver
    "LapNumber",            # lap of the race (proxies fuel load, race phase)
    "FuelBurnedKg",         # explicit fuel state, from Step 2
    "TrackTemp",            # heat → faster tire degradation
    "AirTemp",
    "Humidity",
    "WindSpeed",
    "Stint",                # 1st, 2nd, 3rd stint of the race (strategy phase)
    "StintLapsSoFar",       # laps INTO current stint (different from TyreLife on used tires)
    "Year",                 # captures regulation eras (2022 ground-effect change)
]

# Categoricals one-hot encoded inside train.py (after train/test split,
# to avoid leakage). With the new delta target, Circuit/Driver/Team
# matter less — they were mostly useful as proxies for "what's this
# driver/circuit's baseline pace?" That's now baked into the target.
# Keep them anyway: tire degradation patterns DO vary by driver style
# (smooth vs aggressive) and circuit (abrasive vs smooth tarmac).
CATEGORICAL_FEATURES = [
    "Circuit",
    "Driver",
    "Team",
]

TARGET = "DegradationDelta"

# Number of fastest laps used to compute each driver-race-compound baseline.
# Median of N=3 fastest is robust against a single outlier fast lap.
BASELINE_TOP_N = 3
# Stints shorter than this can't yield a reliable baseline → excluded.
MIN_LAPS_FOR_BASELINE = 3


def add_driver_race_baseline(df: pd.DataFrame) -> pd.DataFrame:
    """
    For each (Year, RoundNumber, Driver, Compound), compute the median
    of the BASELINE_TOP_N fastest lap times.

    Adds two columns:
      - DriverBaseline      : the median-of-fastest baseline lap time (seconds)
      - DegradationDelta    : LapTime - DriverBaseline (seconds, our target)
    """
    df = df.copy()
    group_keys = ["Year", "RoundNumber", "Driver", "Compound"]

    def _baseline(group: pd.Series) -> float:
        # Take the BASELINE_TOP_N smallest values, return their median.
        # If the group is too small, return NaN — the lap will be dropped.
        if len(group) < MIN_LAPS_FOR_BASELINE:
            return float("nan")
        return float(group.nsmallest(BASELINE_TOP_N).median())

    baseline = (
        df.groupby(group_keys)["LapTime"]
        .transform(_baseline)
    )
    df["DriverBaseline"] = baseline
    df["DegradationDelta"] = df["LapTime"] - df["DriverBaseline"]

    n_dropped = int(df["DriverBaseline"].isna().sum())
    if n_dropped:
        logger.info(
            "Baseline: %d laps in groups too small to baseline (kept for now, dropped in build_xy)",
            n_dropped,
        )
    return df


def engineer_features(clean_laps: pd.DataFrame) -> pd.DataFrame:
    """
    Add engineered columns to the cleaned lap data.

    Engineered columns:
      - StintLapsSoFar     : cumulative count within (driver, race, stint)
      - DriverBaseline     : per (driver, race, compound) median-of-fastest lap
      - DegradationDelta   : the new prediction target
    """
    df = clean_laps.copy()

    if "Stint" not in df.columns or "LapNumber" not in df.columns:
        raise KeyError("Need Stint and LapNumber columns to engineer features.")

    sort_keys = ["Year", "RoundNumber", "Driver", "Stint", "LapNumber"]
    df = df.sort_values(sort_keys).reset_index(drop=True)

    # StintLapsSoFar: cumulative count within each driver-race-stint group.
    # Subtract 1 so the first lap of a stint is 0, second is 1, etc.
    group = df.groupby(["Year", "RoundNumber", "Driver", "Stint"], sort=False)
    df["StintLapsSoFar"] = group.cumcount()

    # The big change: compute baseline + delta target.
    df = add_driver_race_baseline(df)

    logger.info("Engineered features: StintLapsSoFar, DriverBaseline, DegradationDelta (%d laps)", len(df))
    return df


def build_xy(featured_laps: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """
    Split into feature matrix X, target y (DegradationDelta), and metadata.

    Metadata is kept around for evaluation (LapTime, Compound, etc.)
    but NOT used as a feature.
    """
    required = set(NUMERIC_FEATURES) | set(CATEGORICAL_FEATURES) | {TARGET, "Compound", "LapTime", "DriverBaseline"}
    missing = required - set(featured_laps.columns)
    if missing:
        raise KeyError(f"Missing required columns: {missing}")

    X = featured_laps[NUMERIC_FEATURES + CATEGORICAL_FEATURES].copy()
    y = featured_laps[TARGET].copy()

    # Meta carries everything we need at evaluation time. Crucially we
    # keep LapTime + DriverBaseline so we can reconstruct the predicted
    # lap time from the predicted delta and report errors in BOTH spaces.
    meta = featured_laps[
        ["Year", "RoundNumber", "EventName", "Compound", "Driver",
         "Stint", "LapNumber", "LapTime", "DriverBaseline"]
    ].copy()

    # Drop rows where critical features or target are NaN.
    nan_mask = (
        X[NUMERIC_FEATURES].isna().any(axis=1)
        | y.isna()
        | meta["DriverBaseline"].isna()
    )
    n_dropped = int(nan_mask.sum())
    if n_dropped > 0:
        logger.info("Dropping %d rows with NaN features/target/baseline (%.2f%%)",
                    n_dropped, 100.0 * n_dropped / len(X))
    X = X.loc[~nan_mask].reset_index(drop=True)
    y = y.loc[~nan_mask].reset_index(drop=True)
    meta = meta.loc[~nan_mask].reset_index(drop=True)

    return X, y, meta