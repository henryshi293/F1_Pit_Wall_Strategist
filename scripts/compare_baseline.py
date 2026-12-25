"""
Compare the trained models with constant baselines on the held-out races.

Reproduces the results table in the README. Run after run_train and run_cliff:

    python -m scripts.compare_baseline
"""
from __future__ import annotations

import sys

import pandas as pd

from config.settings import PROCESSED_DIR
from src.models.cliff_eval import CLIFF_HIT_WINDOW
from src.models.features import build_xy, engineer_features
from src.models.split import race_level_split

EVAL_DIR = PROCESSED_DIR / "evaluations"
STINT_KEYS = ["Year", "RoundNumber", "Driver", "Stint"]


def lap_time_table(predictions: pd.DataFrame, train_median: pd.Series) -> pd.DataFrame:
    """Error of the Random Forest vs always predicting the training median delta."""
    truth = predictions["TrueDelta"]
    total = ((truth - truth.mean()) ** 2).sum()
    rows = {}
    for name, predicted in {
        "Random Forest": predictions["PredictedDelta"],
        "Training median": predictions["Compound"].map(train_median),
    }.items():
        error = predicted - truth
        rows[name] = {
            "MAE (s)": error.abs().mean(),
            "RMSE (s)": (error ** 2).mean() ** 0.5,
            "R2": 1 - (error ** 2).sum() / total,
        }
    return pd.DataFrame(rows).T


def cliff_table(test_races: set[tuple[int, int]]) -> pd.DataFrame:
    """Error of the projected cliff vs always guessing the lap after the seed lap."""
    actual = pd.read_csv(EVAL_DIR / "cliff" / "actual_cliffs.csv")
    projected = pd.read_csv(EVAL_DIR / "cliff" / "projected_cliffs.csv")
    stints = actual.merge(
        projected[STINT_KEYS + ["SeedLapNumber", "ProjectedCliffLap"]], on=STINT_KEYS,
    ).dropna(subset=["ActualCliffLap", "ProjectedCliffLap"])
    held_out = [race in test_races for race in zip(stints["Year"], stints["RoundNumber"])]
    stints = stints[held_out]

    rows = {}
    for name, guess in {
        "Cliff projection": stints["ProjectedCliffLap"],
        "Always next lap": stints["SeedLapNumber"] + 1,
    }.items():
        error = (guess - stints["ActualCliffLap"]).abs()
        rows[name] = {
            f"Within {CLIFF_HIT_WINDOW} laps": (error <= CLIFF_HIT_WINDOW).mean(),
            "MAE (laps)": error.mean(),
            "Stints": len(stints),
        }
    return pd.DataFrame(rows).T


def main() -> int:
    clean = pd.read_parquet(PROCESSED_DIR / "clean_laps.parquet")
    predictions = pd.read_parquet(EVAL_DIR / "test_predictions.parquet")

    # Same split (and default seed) as run_train.
    X, y, meta = build_xy(engineer_features(clean))
    _, _, y_train, _, meta_train, _ = race_level_split(X, y, meta)
    train_median = y_train.groupby(meta_train["Compound"]).median()
    test_races = set(zip(predictions["Year"], predictions["RoundNumber"]))

    print(f"Held-out races: {len(test_races)}, laps: {len(predictions):,}\n")
    print(lap_time_table(predictions, train_median).round(3).to_string(), "\n")
    print(cliff_table(test_races).round(3).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
