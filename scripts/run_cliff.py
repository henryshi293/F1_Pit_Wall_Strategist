"""
Entry point: detect actual cliffs and project cliffs using trained models.

Usage:
    python -m scripts.run_cliff

Reads:
    data/processed/clean_laps.parquet
    data/models/{SOFT,MEDIUM,HARD}/{model.joblib, encoders.joblib}

Writes (to data/processed/evaluations/cliff/):
    actual_cliffs.csv          # ground-truth cliff catalog
    projected_cliffs.csv       # model-projected cliffs
    cliff_eval_overall.json    # hit rate, MAE in laps, etc.
    cliff_eval_per_compound.csv
    cliff_predictions_scatter.png
    cliff_error_distribution.png
"""
from __future__ import annotations

# CRITICAL: Suppress sklearn's noisy joblib-parallel UserWarning before
# anything that transitively imports sklearn. Placement matters — once
# sklearn is loaded, filterwarnings() may be too late.
import os
# Backup approach: set PYTHONWARNINGS env var. Python reads this at
# interpreter startup AND when modules import warnings. Belt-and-braces.
os.environ.setdefault("PYTHONWARNINGS", "ignore::UserWarning")

import warnings
warnings.filterwarnings("ignore", category=UserWarning)
# More targeted: also suppress by module path in case someone toggles
# the catch-all above off later for debugging.
warnings.filterwarnings("ignore", category=UserWarning, module=r"sklearn\..*")
warnings.filterwarnings("ignore", category=UserWarning, module=r"joblib\..*")

import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import joblib
import pandas as pd

from config.settings import PROCESSED_DIR, LOG_DIR
from src.models.features import engineer_features
from src.models.cliff import (
    detect_actual_cliffs,
    project_cliffs_for_all_stints,
    calibrate_abs_delta_thresholds,
)
from src.models.cliff_eval import (
    evaluate_cliff_predictions,
    plot_cliff_predictions,
    plot_error_distribution,
)
from src.models.train import TRAINABLE_COMPOUNDS

MODELS_DIR = Path(PROCESSED_DIR).parent / "models"
CLIFF_DIR = PROCESSED_DIR / "evaluations" / "cliff"


def setup_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(LOG_DIR / "cliff.log"),
        ],
    )


def load_models_and_encoders() -> tuple[dict, dict]:
    """Load every trained per-compound model and its encoder dict."""
    models = {}
    encoders = {}
    for compound in TRAINABLE_COMPOUNDS:
        compound_dir = MODELS_DIR / compound
        model_path = compound_dir / "model.joblib"
        enc_path = compound_dir / "encoders.joblib"
        if not model_path.exists() or not enc_path.exists():
            logging.error(
                "Missing artefacts for %s. Run `python -m scripts.run_train` first.",
                compound,
            )
            continue
        models[compound] = joblib.load(model_path)
        encoders[compound] = joblib.load(enc_path)
    return models, encoders


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Detect and project tire performance cliffs."
    )
    parser.add_argument(
        "--clean-parquet",
        type=Path,
        default=PROCESSED_DIR / "clean_laps.parquet",
        help="Path to cleaned laps from Step 2.",
    )
    parser.add_argument(
        "--seed-lap",
        type=int,
        default=5,
        help="Project the cliff from this Nth lap of each stint (default: 5).",
    )
    args = parser.parse_args()

    setup_logging()
    logger = logging.getLogger("run_cliff")
    CLIFF_DIR.mkdir(parents=True, exist_ok=True)

    if not args.clean_parquet.exists():
        logger.error("Clean parquet not found at %s", args.clean_parquet)
        return 1

    # Load + engineer
    logger.info("Loading clean laps from %s", args.clean_parquet)
    clean = pd.read_parquet(args.clean_parquet)
    featured = engineer_features(clean)

    # Load trained models
    models, encoders = load_models_and_encoders()
    if not models:
        logger.error("No trained models found. Run `python -m scripts.run_train` first.")
        return 1
    logger.info("Loaded %d compound models: %s", len(models), list(models.keys()))

    # 1. Ground truth: actual cliffs in observed history
    logger.info("Detecting actual cliffs...")
    actual = detect_actual_cliffs(featured)
    actual.to_csv(CLIFF_DIR / "actual_cliffs.csv", index=False)
    logger.info("Saved %s (%d stints)", CLIFF_DIR / "actual_cliffs.csv", len(actual))

    # 2. Calibrate per-compound absolute-delta thresholds from training data.
    # Without this, we'd use a hand-picked threshold that may be poorly
    # tuned for each compound's actual degradation profile.
    logger.info("Calibrating per-compound thresholds...")
    thresholds = calibrate_abs_delta_thresholds(
        actual_cliffs=actual,
        clean_laps_with_features=featured,
        models=models,
        encoders=encoders,
        seed_lap_position=args.seed_lap,
    )
    logger.info("Calibrated thresholds: %s", thresholds)
    pd.DataFrame(
        [{"Compound": c, "AbsDeltaThreshold": t} for c, t in thresholds.items()]
    ).to_csv(CLIFF_DIR / "calibrated_thresholds.csv", index=False)

    # 3. Predicted: project cliffs from each stint's seed lap
    logger.info("Projecting cliffs (seed_lap=%d)...", args.seed_lap)
    projected = project_cliffs_for_all_stints(
        test_predictions=None,
        clean_laps=featured,
        models=models,
        encoders=encoders,
        seed_lap_position=args.seed_lap,
        abs_delta_thresholds=thresholds,
    )
    projected.to_csv(CLIFF_DIR / "projected_cliffs.csv", index=False)
    logger.info("Saved %s (%d stints)", CLIFF_DIR / "projected_cliffs.csv", len(projected))

    # 3. Evaluate
    eval_result = evaluate_cliff_predictions(actual, projected)

    # Save metrics
    metrics = {
        "hit_rate": eval_result["hit_rate"],
        "mae_laps": eval_result["mae_laps"],
        "n_hits": eval_result["n_hits"],
        "n_scoreable": eval_result["n_scoreable"],
        "hit_window_laps": 2,
        "cliff_threshold_seconds": 0.5,
    }
    with open(CLIFF_DIR / "cliff_eval_overall.json", "w") as f:
        json.dump(metrics, f, indent=2)
    eval_result["per_compound"].to_csv(CLIFF_DIR / "cliff_eval_per_compound.csv", index=False)
    eval_result["confusion"].to_csv(CLIFF_DIR / "cliff_eval_confusion.csv", index=False)

    # 4. Plots
    plot_cliff_predictions(
        eval_result["scored"], CLIFF_DIR / "cliff_predictions_scatter.png"
    )
    plot_error_distribution(
        eval_result["scored"], CLIFF_DIR / "cliff_error_distribution.png"
    )

    # 5. Summary
    print("\n" + "=" * 60)
    print("CLIFF CLASSIFIER RESULTS")
    print("=" * 60)
    print(f"Cliff threshold:        Δ Lap Time > 0.5s")
    print(f"Hit window (target):    ±2 laps from actual")
    print()
    print(f"Stints with both pred+actual: {eval_result['n_scoreable']:,}")
    print(f"Hits (within ±2 laps):        {eval_result['n_hits']:,} "
          f"({100.0 * eval_result['hit_rate']:.1f}%)")
    print(f"MAE in lap units:             {eval_result['mae_laps']:.2f} laps")
    print()
    print("Per compound:")
    print(eval_result["per_compound"].to_string(index=False))
    print()
    print(f"Outputs written to:           {CLIFF_DIR}")
    print("=" * 60)
    return 0


if __name__ == "__main__":
    sys.exit(main())