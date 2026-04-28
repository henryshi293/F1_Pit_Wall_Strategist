"""
Entry point: query the race engineer for a given (race, driver, lap).

Usage:
    python -m scripts.run_engineer --year 2024 --round 5 --driver VER --lap 28
    python -m scripts.run_engineer --year 2024 --round 5 --driver VER --lap 28 --mock
    python -m scripts.run_engineer --list-drivers --year 2024 --round 5

Prerequisites:
  - Step 2 (clean_laps.parquet) and Month 2 training (models in data/models/)
    must have run.
  - For real Gemini calls: GOOGLE_API_KEY env var set.
    Free key at https://aistudio.google.com/apikey
"""
from __future__ import annotations

# Suppress sklearn's joblib UserWarning before any sklearn import.
# Same trick we used in run_cliff.py.
import os
os.environ.setdefault("PYTHONWARNINGS", "ignore::UserWarning")

import warnings
warnings.filterwarnings("ignore", category=UserWarning)

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from config.settings import PROCESSED_DIR, LOG_DIR
from src.models.features import engineer_features
from src.engineer.engineer import (
    RaceEngineer,
    load_models_and_encoders,
    load_calibrated_thresholds,
)
from src.engineer.stint_state import list_available_drivers, list_available_laps
from src.engineer.gemini_client import GeminiClient, MockLLMClient
from src.engineer.formatting import format_laptime

MODELS_DIR = Path(PROCESSED_DIR).parent / "models"
CLIFF_DIR = PROCESSED_DIR / "evaluations" / "cliff"


def setup_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(LOG_DIR / "engineer.log"),
        ],
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Query the F1 race engineer (Gemini-backed) for a stint state."
    )
    parser.add_argument("--year", type=int, help="Race year")
    parser.add_argument("--round", type=int, dest="round_number", help="Round number")
    parser.add_argument("--driver", type=str, help="Driver code (e.g. VER, HAM)")
    parser.add_argument("--lap", type=int, dest="lap_number", help="Lap number to advise on")
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Use mock LLM (no API call). Useful for testing or if no API key.",
    )
    parser.add_argument(
        "--list-drivers",
        action="store_true",
        help="Print drivers available in the chosen race and exit.",
    )
    parser.add_argument(
        "--list-laps",
        action="store_true",
        help="Print clean laps available for the chosen driver and exit.",
    )
    parser.add_argument(
        "--show-prompt",
        action="store_true",
        help="Print the full user prompt sent to the LLM.",
    )
    parser.add_argument(
        "--use-calibrated-thresholds",
        action="store_true",
        help=(
            "Use the per-compound thresholds calibrated in Month 2 "
            "(typically 0.5s — too aggressive for engineer use). "
            "Default uses engineer-tuned thresholds (1.0/1.5/2.0)."
        ),
    )
    parser.add_argument(
        "--clean-parquet",
        type=Path,
        default=PROCESSED_DIR / "clean_laps.parquet",
    )
    args = parser.parse_args()

    setup_logging()
    logger = logging.getLogger("run_engineer")

    if not args.clean_parquet.exists():
        logger.error("Clean parquet not found at %s", args.clean_parquet)
        logger.error("Run `python -m scripts.run_clean` first.")
        return 1

    logger.info("Loading clean laps...")
    clean = pd.read_parquet(args.clean_parquet)
    featured = engineer_features(clean)

    # Listing modes (no LLM needed)
    if args.list_drivers:
        if args.year is None or args.round_number is None:
            print("ERROR: --list-drivers requires --year and --round")
            return 1
        drivers = list_available_drivers(featured, args.year, args.round_number)
        if not drivers:
            print(f"No drivers found for {args.year} R{args.round_number}")
            return 1
        print(f"Drivers in {args.year} R{args.round_number}: {', '.join(drivers)}")
        return 0

    if args.list_laps:
        for required in ("year", "round_number", "driver"):
            if getattr(args, required) is None:
                print(f"ERROR: --list-laps requires --year, --round, and --driver")
                return 1
        laps = list_available_laps(
            featured, args.year, args.round_number, args.driver
        )
        if not laps:
            print(f"No clean laps for {args.driver} in {args.year} R{args.round_number}")
            return 1
        print(f"Clean laps for {args.driver}: {laps}")
        return 0

    # Validate query inputs
    for required in ("year", "round_number", "driver", "lap_number"):
        if getattr(args, required) is None:
            print(f"ERROR: --{required.replace('_', '-')} is required")
            print("Run with --help to see usage")
            return 1

    # Load models. Thresholds are NOT loaded from the calibrated CSV by
    # default — those values (all 0.5s) were optimized for the cliff-
    # classifier's accuracy metric in Month 2, which is a different
    # problem from what the engineer asks ("is the tire genuinely in
    # the falling-off regime?"). Passing thresholds=None makes the
    # engineer use ENGINEER_DEFAULT_THRESHOLDS from projection.py
    # (SOFT=1.0s, MEDIUM=1.5s, HARD=2.0s).
    logger.info("Loading models from %s", MODELS_DIR)
    models, encoders = load_models_and_encoders(MODELS_DIR)
    if not models:
        logger.error("No trained models found. Run `python -m scripts.run_train` first.")
        return 1

    thresholds = None
    if args.use_calibrated_thresholds:
        thresholds = load_calibrated_thresholds(CLIFF_DIR / "calibrated_thresholds.csv")
        if thresholds:
            logger.info("Using calibrated thresholds: %s", thresholds)
        else:
            logger.warning("No calibrated thresholds CSV found, falling back to engineer defaults.")
    else:
        logger.info("Using engineer-default thresholds (SOFT=1.0s, MEDIUM=1.5s, HARD=2.0s)")

    # Construct the LLM client
    if args.mock:
        logger.info("Using MockLLMClient (no API call)")
        llm = MockLLMClient()
    else:
        try:
            llm = GeminiClient()
            logger.info("Using GeminiClient with model %s", llm.model)
        except RuntimeError as exc:
            logger.error("Could not initialize Gemini: %s", exc)
            logger.error("Pass --mock to run without an API call.")
            return 1

    engineer = RaceEngineer(
        featured_laps=featured,
        models=models,
        encoders=encoders,
        llm=llm,
        abs_delta_thresholds=thresholds,
    )

    advisory = engineer.advise(
        year=args.year,
        round_number=args.round_number,
        driver=args.driver,
        lap_number=args.lap_number,
    )
    if advisory is None:
        print(
            f"\nNo clean lap data for {args.driver} on lap {args.lap_number} "
            f"of {args.year} R{args.round_number}.\n"
            f"Possible causes: that lap was pruned (pit/SC/yellow), or "
            f"the driver's stint didn't reach that lap.\n"
            f"Try `--list-laps` to see available laps for that driver."
        )
        return 1

    # Render
    print("\n" + "=" * 70)
    print(f"RACE ENGINEER — {advisory.stint_state.event_name} ({advisory.stint_state.year})")
    print("=" * 70)
    print(f"Driver: {advisory.stint_state.driver} ({advisory.stint_state.team})")
    print(f"Lap {advisory.stint_state.current_lap}, "
          f"{advisory.stint_state.compound} (life: {advisory.stint_state.tyre_life}), "
          f"stint #{advisory.stint_state.stint}")
    print(f"Latest lap: {format_laptime(advisory.stint_state.current_lap_time)} "
          f"(baseline {format_laptime(advisory.stint_state.driver_baseline)}, "
          f"deg {format_laptime(advisory.stint_state.degradation_delta, signed=True)})")

    cp = advisory.cliff_projection
    if cp.already_at_cliff:
        print(
            f"Cliff: ALREADY CROSSED — tire degraded {cp.seed_lap_delta:+.3f}s "
            f"vs {cp.abs_delta_threshold:.1f}s threshold"
        )
    elif cp.projected_cliff_lap:
        print(
            f"Cliff projected: lap {cp.projected_cliff_lap} "
            f"({cp.laps_to_cliff} from now, "
            f"window {cp.confidence_window[0]}–{cp.confidence_window[1]})"
        )
    else:
        print(f"Cliff projected: none within {cp.horizon_laps} laps")
    print("-" * 70)
    print("ADVICE:")
    print(advisory.advice_text)
    print("=" * 70)

    if args.show_prompt:
        print("\n--- USER PROMPT SENT TO LLM ---")
        print(advisory.raw_user_prompt)
        print("--- END PROMPT ---\n")

    return 0


if __name__ == "__main__":
    sys.exit(main())