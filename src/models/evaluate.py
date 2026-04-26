"""
Evaluation: per-compound, per-circuit, per-stint MAE breakdowns.

Now that the target is DegradationDelta (LapTime - DriverBaseline),
we report errors in TWO spaces:

  1. Delta-space MAE: the model's actual prediction error.
     This is what the roadmap implicitly cares about (tire-degradation
     accuracy). Target: < 0.1s.

  2. Reconstructed-LapTime MAE: predicted_delta + driver_baseline,
     compared to actual LapTime. This is mathematically the same as
     delta MAE (the baseline cancels), but it's the number a race
     engineer reads off a stopwatch.

Why both? Reading "MAE 0.08s in delta space" means little to a
non-ML person. "MAE 0.08s in lap times" is intuitive. They're the
same number — just framed differently for different audiences.
"""
from __future__ import annotations

import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder

from src.models.features import NUMERIC_FEATURES, CATEGORICAL_FEATURES
from src.models.train import TRAINABLE_COMPOUNDS

logger = logging.getLogger(__name__)


def _apply_encoders(X: pd.DataFrame, encoders: dict) -> pd.DataFrame:
    """Reapply training-time encoders to a new feature frame."""
    pieces = [X[NUMERIC_FEATURES].reset_index(drop=True)]
    for col in CATEGORICAL_FEATURES:
        enc: OneHotEncoder = encoders[col]
        arr = enc.transform(X[[col]])
        cols = [f"{col}_{c}" for c in enc.categories_[0]]
        pieces.append(pd.DataFrame(arr, columns=cols))
    return pd.concat(pieces, axis=1)


def evaluate_compound(
    compound: str,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    meta_test: pd.DataFrame,
    models_dir: Path,
) -> pd.DataFrame:
    """
    Run one model on its compound's test laps. Returns a DataFrame
    with predicted delta, reconstructed lap time, and absolute errors.
    """
    compound_dir = models_dir / compound
    model = joblib.load(compound_dir / "model.joblib")
    encoders = joblib.load(compound_dir / "encoders.joblib")

    mask = meta_test["Compound"] == compound
    if not mask.any():
        logger.warning("No test laps for compound %s", compound)
        return pd.DataFrame()

    X_te = X_test.loc[mask].reset_index(drop=True)
    y_te = y_test.loc[mask].reset_index(drop=True)
    meta_te = meta_test.loc[mask].reset_index(drop=True)

    X_te_enc = _apply_encoders(X_te, encoders)
    pred_delta = model.predict(X_te_enc)

    # Reconstruct predicted lap time: baseline + predicted delta
    pred_laptime = meta_te["DriverBaseline"].values + pred_delta

    out = meta_te.copy()
    out["TrueDelta"] = y_te.values
    out["PredictedDelta"] = pred_delta
    out["AbsErrorDelta"] = np.abs(pred_delta - y_te.values)

    out["PredictedLapTime"] = pred_laptime
    out["AbsErrorLapTime"] = np.abs(pred_laptime - meta_te["LapTime"].values)

    out["TyreLife"] = X_te["TyreLife"].values
    return out


def summarize_predictions(predictions: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """
    Generate breakdown DataFrames from a per-lap predictions frame.

    Reports both delta-space MAE and lap-time-space MAE everywhere.
    """
    if predictions.empty:
        return {}

    overall = (
        predictions.groupby("Compound")
        .agg(
            MAE_delta=("AbsErrorDelta", "mean"),
            MedAE_delta=("AbsErrorDelta", "median"),
            MAE_laptime=("AbsErrorLapTime", "mean"),
            n_laps=("AbsErrorDelta", "count"),
        )
        .reset_index()
    )

    by_circuit = (
        predictions.groupby(["Compound", "EventName"])
        .agg(
            MAE_delta=("AbsErrorDelta", "mean"),
            MAE_laptime=("AbsErrorLapTime", "mean"),
            n_laps=("AbsErrorDelta", "count"),
        )
        .reset_index()
        .sort_values(["Compound", "MAE_delta"])
    )

    by_stint = (
        predictions.groupby(["Compound", "Stint"])
        .agg(
            MAE_delta=("AbsErrorDelta", "mean"),
            MAE_laptime=("AbsErrorLapTime", "mean"),
            n_laps=("AbsErrorDelta", "count"),
        )
        .reset_index()
    )

    bins = [0, 5, 10, 15, 20, 25, 30, 100]
    labels = ["0-5", "6-10", "11-15", "16-20", "21-25", "26-30", "31+"]
    predictions = predictions.copy()
    predictions["LifeBucket"] = pd.cut(
        predictions["TyreLife"], bins=bins, labels=labels, right=True
    )
    by_life = (
        predictions.groupby(["Compound", "LifeBucket"], observed=True)
        .agg(
            MAE_delta=("AbsErrorDelta", "mean"),
            MAE_laptime=("AbsErrorLapTime", "mean"),
            n_laps=("AbsErrorDelta", "count"),
        )
        .reset_index()
    )

    return {
        "overall": overall,
        "by_circuit": by_circuit,
        "by_stint": by_stint,
        "by_life": by_life,
    }


def evaluate_all(
    X_test: pd.DataFrame,
    y_test: pd.Series,
    meta_test: pd.DataFrame,
    models_dir: Path,
    output_dir: Path,
) -> dict:
    """End-to-end: load each model, predict, generate summaries, save CSVs."""
    output_dir.mkdir(parents=True, exist_ok=True)
    all_predictions = []

    for compound in TRAINABLE_COMPOUNDS:
        preds = evaluate_compound(
            compound, X_test, y_test, meta_test, models_dir,
        )
        if not preds.empty:
            all_predictions.append(preds)

    if not all_predictions:
        logger.error("No predictions generated. Check models exist.")
        return {}

    combined = pd.concat(all_predictions, ignore_index=True)
    combined.to_parquet(output_dir / "test_predictions.parquet", index=False)

    summaries = summarize_predictions(combined)
    for name, df in summaries.items():
        path = output_dir / f"eval_{name}.csv"
        df.to_csv(path, index=False)
        logger.info("Saved %s (%d rows)", path, len(df))

    return {
        "predictions_parquet": output_dir / "test_predictions.parquet",
        "summaries": {name: output_dir / f"eval_{name}.csv" for name in summaries},
        "overall_mae_delta": float(combined["AbsErrorDelta"].mean()),
        "overall_mae_laptime": float(combined["AbsErrorLapTime"].mean()),
        "n_predictions": len(combined),
    }