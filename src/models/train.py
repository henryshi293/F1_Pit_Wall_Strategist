"""
Training: three Random Forest regressors, one per compound.

Strategy:
- After feature engineering and train/test split, we further partition
  the training set by Compound (SOFT/MEDIUM/HARD).
- For each compound, fit one-hot encoders on training categoricals only
  (no leakage), train a RandomForestRegressor, save model + encoders.
- INTERMEDIATE and WET don't get models. There's not enough wet-race
  data to train a useful model, and predicting wet pace is a different
  problem (driver-dependent, less about tire degradation).

Saving:
  Each compound saves to data/models/<compound>/ as a directory containing:
    - model.joblib       : the trained sklearn RandomForestRegressor
    - encoders.joblib    : dict of {column: OneHotEncoder} for categorical features
    - feature_names.json : ordered list of final feature column names
    - metadata.json      : training timestamp, n_train, n_test, hyperparameters
"""
from __future__ import annotations

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import OneHotEncoder

from src.models.features import NUMERIC_FEATURES, CATEGORICAL_FEATURES

logger = logging.getLogger(__name__)


# Hyperparameters chosen for: reasonable training time on ~100k samples,
# not too much overfit risk, decent performance baseline.
# Month 2 is the baseline; tune later if MAE target isn't met.
RF_HYPERPARAMS = dict(
    n_estimators=200,        # more trees → more stable predictions, diminishing returns past 200
    max_depth=20,            # cap depth to limit overfit
    min_samples_split=10,    # require 10 samples before splitting → less noise in leaves
    min_samples_leaf=5,
    max_features="sqrt",     # standard for RF regression
    n_jobs=-1,               # use all CPU cores
    random_state=42,
)

# Compounds we actually train models for. INTERMEDIATE and WET are
# excluded because (a) low data volume, (b) wet pace is dominated by
# rain conditions, not tire degradation per se.
TRAINABLE_COMPOUNDS = ["SOFT", "MEDIUM", "HARD"]


def encode_categoricals(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """
    Fit OneHotEncoders on TRAINING data only, transform both sets.

    Critical: encoders.fit() is called only on X_train. If we fit on
    the combined data, test categories would leak into training and
    we'd be reporting unfairly optimistic accuracy.

    Unknown categories at test time (e.g., a driver in the test set
    who never appeared in training) are encoded as all-zeros via
    handle_unknown='ignore'.
    """
    encoders: dict = {}
    train_pieces = [X_train[NUMERIC_FEATURES].reset_index(drop=True)]
    test_pieces = [X_test[NUMERIC_FEATURES].reset_index(drop=True)]
    feature_names = list(NUMERIC_FEATURES)

    for col in CATEGORICAL_FEATURES:
        enc = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        train_arr = enc.fit_transform(X_train[[col]])
        test_arr = enc.transform(X_test[[col]])
        cols = [f"{col}_{c}" for c in enc.categories_[0]]
        train_pieces.append(pd.DataFrame(train_arr, columns=cols))
        test_pieces.append(pd.DataFrame(test_arr, columns=cols))
        feature_names.extend(cols)
        encoders[col] = enc

    X_train_enc = pd.concat(train_pieces, axis=1)
    X_test_enc = pd.concat(test_pieces, axis=1)
    return X_train_enc, X_test_enc, encoders


def train_one_compound(
    compound: str,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    meta_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    meta_test: pd.DataFrame,
    output_dir: Path,
) -> dict[str, Any]:
    """
    Train one Random Forest on the laps for a single compound.

    Returns a dict with training stats (n_train, n_test, MAE, etc.)
    """
    # Filter to this compound only
    train_mask = meta_train["Compound"] == compound
    test_mask = meta_test["Compound"] == compound

    n_train = int(train_mask.sum())
    n_test = int(test_mask.sum())
    if n_train < 100:
        logger.warning(
            "Compound %s has only %d training samples — model will be unreliable",
            compound, n_train,
        )

    X_tr = X_train.loc[train_mask].reset_index(drop=True)
    y_tr = y_train.loc[train_mask].reset_index(drop=True)
    X_te = X_test.loc[test_mask].reset_index(drop=True)
    y_te = y_test.loc[test_mask].reset_index(drop=True)

    # Encode categoricals on this compound's training subset only
    X_tr_enc, X_te_enc, encoders = encode_categoricals(X_tr, X_te)

    logger.info(
        "Training %s model: %d train / %d test laps, %d features after encoding",
        compound, n_train, n_test, X_tr_enc.shape[1],
    )

    model = RandomForestRegressor(**RF_HYPERPARAMS)
    model.fit(X_tr_enc, y_tr)

    # Evaluate
    train_pred = model.predict(X_tr_enc)
    test_pred = model.predict(X_te_enc) if n_test > 0 else np.array([])

    train_mae = float(np.abs(train_pred - y_tr).mean())
    test_mae = float(np.abs(test_pred - y_te).mean()) if n_test > 0 else float("nan")

    logger.info(
        "%s done — train MAE=%.4fs  test MAE=%.4fs",
        compound, train_mae, test_mae,
    )

    # Save artefacts
    compound_dir = output_dir / compound
    compound_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, compound_dir / "model.joblib")
    joblib.dump(encoders, compound_dir / "encoders.joblib")
    with open(compound_dir / "feature_names.json", "w") as f:
        json.dump(list(X_tr_enc.columns), f, indent=2)

    metadata = {
        "compound": compound,
        "trained_at": datetime.utcnow().isoformat(),
        "target": "DegradationDelta",
        "target_units": "seconds (LapTime - DriverBaseline)",
        "n_train": n_train,
        "n_test": n_test,
        "train_mae_seconds": train_mae,
        "test_mae_seconds": test_mae,
        "n_features_after_encoding": int(X_tr_enc.shape[1]),
        "hyperparameters": RF_HYPERPARAMS,
    }
    with open(compound_dir / "metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    # Feature importances — the top 15 are usually the most informative
    importances = pd.DataFrame({
        "feature": X_tr_enc.columns,
        "importance": model.feature_importances_,
    }).sort_values("importance", ascending=False)
    importances.to_csv(compound_dir / "feature_importances.csv", index=False)

    return metadata


def train_all_compounds(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    meta_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    meta_test: pd.DataFrame,
    output_dir: Path,
) -> list[dict[str, Any]]:
    """Train one model per compound in TRAINABLE_COMPOUNDS."""
    results = []
    for compound in TRAINABLE_COMPOUNDS:
        result = train_one_compound(
            compound, X_train, y_train, meta_train,
            X_test, y_test, meta_test, output_dir,
        )
        results.append(result)
    return results