"""
Cliff detection and projection.

A 'cliff' is the lap on which a tire's performance drops sharply —
operationally defined as Δ Lap Time > 0.5s vs the previous lap on
the same set of tires.

Two functions:

  detect_actual_cliffs(clean_laps):
      Scan history. For each (driver, race, stint), find the first
      lap where consecutive Δ exceeds 0.5s. Returns a catalog of
      'this stint had its cliff at lap N' rows.

  project_cliffs_for_stint(model, stint_state, encoders):
      Given a stint's current state, project future lap times using
      the trained model. Find the predicted lap where Δ first crosses
      0.5s. Returns the projected cliff lap number, or None if the
      model never predicts a cliff within the projection window.

The two are then compared in evaluate_cliffs() — the headline metric
is 'how often is the projected cliff within ±2 laps of the actual cliff?'
which is the roadmap success criterion.
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from src.models.features import NUMERIC_FEATURES, CATEGORICAL_FEATURES

logger = logging.getLogger(__name__)


CLIFF_DELTA_THRESHOLD = 0.5  # seconds - the roadmap definition

# When projecting forward, how many additional laps do we look ahead?
# 30 is generous — most stints don't go that long. If the model never
# predicts a cliff in 30 future laps, we report 'no cliff projected'.
PROJECTION_HORIZON_LAPS = 30


def detect_actual_cliffs(clean_laps: pd.DataFrame) -> pd.DataFrame:
    """
    Find, for each stint, the first lap where lap-over-lap Δ > 0.5s.

    Returns a DataFrame with one row per (Year, RoundNumber, Driver, Stint),
    with these columns:
        Year, RoundNumber, EventName, Driver, Compound, Stint
        StintStartLap        : lap number of the first lap of the stint
        StintEndLap          : lap number of the last lap of the stint
        StintLength          : number of laps in the stint
        ActualCliffLap       : the lap number on which the cliff occurred (or NaN)
        TyreLifeAtCliff      : how many laps old the tire was at the cliff (or NaN)
        DeltaAtCliff         : the lap-over-lap delta that triggered the flag
    """
    cliffs = []
    sort_keys = ["Year", "RoundNumber", "Driver", "Stint", "LapNumber"]
    df = clean_laps.sort_values(sort_keys).reset_index(drop=True)

    group_keys = ["Year", "RoundNumber", "Driver", "Stint"]
    for stint_key, stint_df in df.groupby(group_keys, sort=False):
        # Need at least 2 laps to have a Δ
        if len(stint_df) < 2:
            continue

        stint_df = stint_df.sort_values("LapNumber").reset_index(drop=True)
        deltas = stint_df["LapTime"].diff()  # lap_n - lap_{n-1}

        # First lap where Δ > threshold.
        cliff_mask = deltas > CLIFF_DELTA_THRESHOLD
        if cliff_mask.any():
            cliff_idx = cliff_mask.idxmax()  # first True
            cliff_lap = int(stint_df.loc[cliff_idx, "LapNumber"])
            cliff_tyrelife = float(stint_df.loc[cliff_idx, "TyreLife"])
            cliff_delta = float(deltas.iloc[cliff_idx])
        else:
            cliff_lap = np.nan
            cliff_tyrelife = np.nan
            cliff_delta = np.nan

        year, rnd, drv, stint = stint_key
        cliffs.append({
            "Year": year,
            "RoundNumber": rnd,
            "EventName": stint_df["EventName"].iloc[0],
            "Driver": drv,
            "Compound": stint_df["Compound"].iloc[0],
            "Stint": int(stint),
            "StintStartLap": int(stint_df["LapNumber"].min()),
            "StintEndLap": int(stint_df["LapNumber"].max()),
            "StintLength": int(len(stint_df)),
            "ActualCliffLap": cliff_lap,
            "TyreLifeAtCliff": cliff_tyrelife,
            "DeltaAtCliff": cliff_delta,
        })

    out = pd.DataFrame(cliffs)
    n_with_cliff = int(out["ActualCliffLap"].notna().sum())
    logger.info("Detected actual cliffs in %d / %d stints (%.1f%%)",
                n_with_cliff, len(out), 100.0 * n_with_cliff / max(len(out), 1))
    return out


def _build_projection_features(
    seed_lap: pd.Series,
    n_future_laps: int,
) -> pd.DataFrame:
    """
    From a single 'seed lap' (the most recent observed lap), build a
    DataFrame of N hypothetical future laps where TyreLife and
    LapNumber increment but everything else stays the same.

    This is the workhorse for forward projection: 'if conditions stay
    the same, what does the model say about lap+1, lap+2, ..., lap+N?'

    Note we hold weather constant — a real strategist would update
    these as new readings arrive. For evaluation against historical
    data we use the seed lap's weather.
    """
    rows = []
    for k in range(1, n_future_laps + 1):
        future = seed_lap.copy()
        future["TyreLife"] = seed_lap["TyreLife"] + k
        future["LapNumber"] = seed_lap["LapNumber"] + k
        future["StintLapsSoFar"] = seed_lap["StintLapsSoFar"] + k
        future["FuelBurnedKg"] = seed_lap["FuelBurnedKg"] + k * 1.7  # rough avg
        rows.append(future)
    return pd.DataFrame(rows).reset_index(drop=True)


def _apply_encoders(X: pd.DataFrame, encoders: dict) -> pd.DataFrame:
    """Reapply training-time one-hot encoders to a feature frame."""
    pieces = [X[NUMERIC_FEATURES].reset_index(drop=True)]
    for col in CATEGORICAL_FEATURES:
        enc = encoders[col]
        arr = enc.transform(X[[col]])
        cols = [f"{col}_{c}" for c in enc.categories_[0]]
        pieces.append(pd.DataFrame(arr, columns=cols))
    return pd.concat(pieces, axis=1)


def project_cliff_for_stint(
    seed_lap: pd.Series,
    driver_baseline: float,
    model,
    encoders: dict,
    horizon: int = PROJECTION_HORIZON_LAPS,
    abs_delta_threshold: float = 1.5,
) -> tuple[int | None, pd.DataFrame]:
    """
    Project future predicted lap times from a seed lap.

    Hybrid cliff detection. A projected cliff is the first future lap
    where EITHER condition fires:
      (a) PredictedDelta > abs_delta_threshold
          (the tire has fallen into a degraded regime in absolute terms)
      (b) Lap-over-lap predicted laptime jump > CLIFF_DELTA_THRESHOLD (0.5s)
          (the model itself predicts a sudden spike — rare but informative)

    abs_delta_threshold is per-compound; calibrate via
    `calibrate_abs_delta_thresholds` before bulk projection.

    Critical detail: condition (b) is computed ONLY between consecutive
    PROJECTED laps, never between the seed lap and the first projected
    lap. The seed lap is real and noisy; projections are smooth. A naive
    seed-vs-projection comparison creates spurious "cliff at lap N+1"
    predictions whenever the seed lap happened to be slow.

    Returns:
      - projected_cliff_lap : LapNumber where cliff is detected, or None
      - projection_df       : DataFrame of N future laps with predictions
    """
    future_X = _build_projection_features(seed_lap, horizon)
    feature_cols = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    future_features = future_X[feature_cols]
    future_enc = _apply_encoders(future_features, encoders)

    pred_deltas = model.predict(future_enc)
    pred_laptimes = driver_baseline + pred_deltas

    # Lap-over-lap Δ between consecutive PROJECTED laps only.
    # Position 0 is undefined (no previous projected lap), set to 0.
    diffs = np.zeros_like(pred_laptimes)
    if len(pred_laptimes) > 1:
        diffs[1:] = np.diff(pred_laptimes)

    proj = pd.DataFrame({
        "LapNumber": future_X["LapNumber"].values,
        "TyreLife": future_X["TyreLife"].values,
        "PredictedDelta": pred_deltas,
        "PredictedLapTime": pred_laptimes,
        "PredictedLapOverLapDiff": diffs,
    })

    # Hybrid condition: either absolute deg threshold OR lap-over-lap jump.
    # We mask out the first row of lap-over-lap (it's 0 by construction
    # above, so it won't fire on the lap-over-lap condition; but the
    # absolute-delta condition CAN fire there if the tire is already
    # degraded at the projection's start).
    cliff_mask = (
        (proj["PredictedDelta"] > abs_delta_threshold)
        | (proj["PredictedLapOverLapDiff"] > CLIFF_DELTA_THRESHOLD)
    )
    if cliff_mask.any():
        first_idx = cliff_mask.idxmax()
        cliff_value = proj.loc[first_idx, "LapNumber"]
        projected_cliff_lap = int(cliff_value) if pd.notna(cliff_value) else None
    else:
        projected_cliff_lap = None

    return projected_cliff_lap, proj


def project_cliffs_for_all_stints(
    test_predictions: pd.DataFrame,
    clean_laps: pd.DataFrame,
    models: dict,
    encoders: dict,
    seed_lap_position: int = 5,
    abs_delta_thresholds: dict | None = None,
) -> pd.DataFrame:
    """
    For each stint, project a cliff using the trained model.

    seed_lap_position = N means: 'pretend we are the race engineer N
    laps into the stint, and project the cliff from there'. We use the
    Nth lap of the stint as the seed.

    Why N=5 (default): early enough that there's still meaningful
    runway to predict, late enough that the tire is warmed up and we
    have a sensible baseline.

    abs_delta_thresholds (dict): per-compound absolute delta threshold
    used by the hybrid cliff detector. If None, falls back to 1.5s for
    all compounds. Use calibrate_abs_delta_thresholds() to derive these
    from training data.

    Returns a DataFrame with one row per stint:
      Year, RoundNumber, EventName, Driver, Compound, Stint
      ProjectedCliffLap   : what the model says
      SeedLapNumber       : the lap we projected from
    """
    # We can only project for compounds where we have a trained model.
    trainable = set(models.keys())
    if abs_delta_thresholds is None:
        abs_delta_thresholds = {c: 1.5 for c in trainable}

    # Re-read clean laps (with engineered features) so we have access
    # to the full feature set per lap.
    sort_keys = ["Year", "RoundNumber", "Driver", "Stint", "LapNumber"]
    df = clean_laps.sort_values(sort_keys).reset_index(drop=True)

    # We also need DriverBaseline per stint to reconstruct lap times.
    # The cleaned/featured frame should already have it.
    if "DriverBaseline" not in df.columns:
        raise KeyError(
            "clean_laps must include DriverBaseline column. "
            "Pass the featured DataFrame, not the raw clean laps."
        )

    rows = []
    group_keys = ["Year", "RoundNumber", "Driver", "Stint"]
    n_skipped_nan = 0
    for stint_key, stint_df in df.groupby(group_keys, sort=False):
        compound = stint_df["Compound"].iloc[0]
        if compound not in trainable:
            continue
        if len(stint_df) <= seed_lap_position:
            continue

        stint_df = stint_df.sort_values("LapNumber").reset_index(drop=True)
        seed_lap = stint_df.iloc[seed_lap_position]

        # Safety: critical seed-lap fields must be finite for projection
        # to make sense. NaN TyreLife (rare but happens in real FastF1
        # output) would produce NaN predictions.
        critical_fields = ["TyreLife", "LapNumber", "DriverBaseline",
                           "TrackTemp", "AirTemp", "FuelBurnedKg"]
        if seed_lap[critical_fields].isna().any():
            n_skipped_nan += 1
            continue

        baseline = float(seed_lap["DriverBaseline"])
        threshold = abs_delta_thresholds.get(compound, 1.5)

        projected, _ = project_cliff_for_stint(
            seed_lap=seed_lap,
            driver_baseline=baseline,
            model=models[compound],
            encoders=encoders[compound],
            abs_delta_threshold=threshold,
        )

        year, rnd, drv, stint = stint_key
        rows.append({
            "Year": year,
            "RoundNumber": rnd,
            "EventName": stint_df["EventName"].iloc[0],
            "Driver": drv,
            "Compound": compound,
            "Stint": int(stint),
            "SeedLapNumber": int(seed_lap["LapNumber"]),
            "ProjectedCliffLap": projected,
        })

    out = pd.DataFrame(rows)
    n_predicted = int(out["ProjectedCliffLap"].notna().sum())
    logger.info("Projected cliffs in %d / %d stints (%.1f%%); skipped %d stints with NaN seed-lap features",
                n_predicted, len(out), 100.0 * n_predicted / max(len(out), 1), n_skipped_nan)
    return out


def calibrate_abs_delta_thresholds(
    actual_cliffs: pd.DataFrame,
    clean_laps_with_features: pd.DataFrame,
    models: dict,
    encoders: dict,
    seed_lap_position: int = 5,
    candidate_thresholds: list[float] | None = None,
    train_year_max: int | None = None,
) -> dict[str, float]:
    """
    For each compound, find the absolute-delta threshold that minimizes
    cliff-prediction MAE on training data.

    How: try each candidate threshold, project all cliffs, compare to
    actual cliffs, pick the threshold with the lowest MAE.

    train_year_max: if set, only stints with Year <= train_year_max are
    used for calibration. Recommended to leave this None and accept
    that the calibration uses all available data — we're not training
    a new model, just picking a hyperparameter.
    """
    if candidate_thresholds is None:
        # Reasonable F1 cliff range. Below 0.5s is too noisy; above 3.0s
        # is past the point of pitting decisions.
        candidate_thresholds = [0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0]

    df = clean_laps_with_features
    if train_year_max is not None:
        df = df[df["Year"] <= train_year_max]
        actual_cliffs = actual_cliffs[actual_cliffs["Year"] <= train_year_max]

    join_keys = ["Year", "RoundNumber", "Driver", "Stint"]
    best_thresholds: dict[str, float] = {}

    for compound in models.keys():
        # Subset to this compound only.
        compound_actual = actual_cliffs[
            (actual_cliffs["Compound"] == compound)
            & (actual_cliffs["ActualCliffLap"].notna())
        ]
        if len(compound_actual) < 50:
            logger.warning("Compound %s has only %d actual cliffs; calibration unreliable",
                           compound, len(compound_actual))
            best_thresholds[compound] = 1.5  # safe default
            continue

        compound_df = df[df["Compound"] == compound]

        results = []
        for T in candidate_thresholds:
            # Single-compound projection
            single_compound_thresholds = {compound: T}
            projected = project_cliffs_for_all_stints(
                test_predictions=None,
                clean_laps=compound_df,
                models={compound: models[compound]},
                encoders={compound: encoders[compound]},
                seed_lap_position=seed_lap_position,
                abs_delta_thresholds=single_compound_thresholds,
            )
            merged = compound_actual.merge(
                projected[join_keys + ["ProjectedCliffLap"]],
                on=join_keys, how="inner",
            ).dropna(subset=["ActualCliffLap", "ProjectedCliffLap"])
            if len(merged) < 10:
                continue
            mae = float((merged["ProjectedCliffLap"] - merged["ActualCliffLap"]).abs().mean())
            results.append((T, mae, len(merged)))
            logger.info("  %s @ T=%.2f: MAE=%.2f laps  (n=%d scoreable)",
                        compound, T, mae, len(merged))

        if not results:
            best_thresholds[compound] = 1.5
            continue
        # Pick the threshold with the lowest MAE.
        best_T, best_mae, best_n = min(results, key=lambda r: r[1])
        best_thresholds[compound] = best_T
        logger.info("Best threshold for %s: T=%.2f (MAE=%.2f laps, n=%d)",
                    compound, best_T, best_mae, best_n)

    return best_thresholds