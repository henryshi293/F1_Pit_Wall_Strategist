"""
Entry point: train and evaluate three Random Forest models for tire degradation.

Usage:
    python -m scripts.run_train

Reads:
    data/processed/clean_laps.parquet   (from Step 2)

Writes:
    data/models/{SOFT,MEDIUM,HARD}/     (model.joblib, encoders, metadata)
    data/processed/evaluations/         (CSV breakdowns of test-set MAE)
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from config.settings import PROCESSED_DIR, LOG_DIR
from src.models.features import engineer_features, build_xy
from src.models.split import race_level_split
from src.models.train import train_all_compounds, TRAINABLE_COMPOUNDS
from src.models.evaluate import evaluate_all

MODELS_DIR = Path(PROCESSED_DIR).parent / "models"
EVAL_DIR = PROCESSED_DIR / "evaluations"


def setup_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(LOG_DIR / "train.log"),
        ],
    )
    # Sklearn is verbose about parallel jobs; keep it quiet.
    logging.getLogger("joblib").setLevel(logging.WARNING)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Train and evaluate per-compound tire-degradation models."
    )
    parser.add_argument(
        "--clean-parquet",
        type=Path,
        default=PROCESSED_DIR / "clean_laps.parquet",
        help="Path to cleaned laps from Step 2.",
    )
    parser.add_argument(
        "--test-fraction",
        type=float,
        default=0.20,
        help="Fraction of races to hold out for testing (default: 0.20)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for race-level split (default: 42)",
    )
    args = parser.parse_args()

    setup_logging()
    logger = logging.getLogger("run_train")

    if not args.clean_parquet.exists():
        logger.error(
            "Clean parquet not found at %s. Run `python -m scripts.run_clean` first.",
            args.clean_parquet,
        )
        return 1

    logger.info("Loading clean laps from %s", args.clean_parquet)
    clean = pd.read_parquet(args.clean_parquet)
    logger.info("Loaded %d clean laps from %d races", len(clean),
                clean.groupby(["Year", "RoundNumber"]).ngroups)

    # Feature engineering
    featured = engineer_features(clean)
    X, y, meta = build_xy(featured)

    # Race-level split
    X_train, X_test, y_train, y_test, meta_train, meta_test = race_level_split(
        X, y, meta, test_fraction=args.test_fraction, seed=args.seed,
    )

    # Train per-compound models
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    train_results = train_all_compounds(
        X_train, y_train, meta_train,
        X_test, y_test, meta_test,
        MODELS_DIR,
    )

    # Evaluate
    eval_result = evaluate_all(
        X_test, y_test, meta_test, MODELS_DIR, EVAL_DIR,
    )

    # Final summary
    print("\n" + "=" * 60)
    print("TRAINING SUMMARY  (target: DegradationDelta = LapTime - DriverBaseline)")
    print("=" * 60)
    for r in train_results:
        print(f"  {r['compound']:7s}: train MAE={r['train_mae_seconds']:.4f}s   "
              f"test MAE={r['test_mae_seconds']:.4f}s   "
              f"({r['n_train']:,} train / {r['n_test']:,} test)")
    print()
    if eval_result:
        print(f"Overall test MAE (delta-space):    {eval_result['overall_mae_delta']:.4f}s")
        print(f"Overall test MAE (laptime-space):  {eval_result['overall_mae_laptime']:.4f}s")
        print(f"Predictions:      {eval_result['predictions_parquet']}")
        print(f"Eval CSVs:        {EVAL_DIR}")
    print("=" * 60)
    return 0


if __name__ == "__main__":
    sys.exit(main())