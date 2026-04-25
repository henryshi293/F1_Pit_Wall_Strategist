"""
Entry point: clean the raw laps into a pace-baseline dataset.

Usage:
    python -m scripts.run_clean                  # default: reads data/raw/all_laps.parquet
    python -m scripts.run_clean --raw path/to/custom.parquet

Prerequisite: Step 1 (scripts/run_ingest.py) must have produced
data/raw/all_laps.parquet first.
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config.settings import LOG_DIR
from src.pipeline.clean import run_cleaning


def setup_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(LOG_DIR / "clean.log"),
        ],
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Prune and fuel-correct F1 laps.")
    parser.add_argument(
        "--raw",
        type=Path,
        default=None,
        help="Path to raw parquet (default: data/raw/all_laps.parquet)",
    )
    args = parser.parse_args()

    setup_logging()
    logger = logging.getLogger("run_clean")

    try:
        result = run_cleaning(args.raw)
    except FileNotFoundError as exc:
        logger.error(str(exc))
        return 1

    print("\n" + "=" * 60)
    print("CLEANING SUMMARY")
    print("=" * 60)
    print(f"Input laps:       {result['n_raw']:,}")
    print(f"Clean laps:       {result['n_clean']:,}  "
          f"({100.0 * result['n_clean'] / max(result['n_raw'], 1):.1f}% retained)")
    print()
    print(f"Clean dataset:    {result['clean_parquet']}")
    print(f"Tagged dataset:   {result['tagged_parquet']}")
    print(f"Overall summary:  {result['overall_summary']}")
    print(f"Per-race summary: {result['per_race_summary']}")
    if result['pace_plot']:
        print(f"Pace plot:        {result['pace_plot']}")
    if result['fuel_plot']:
        print(f"Fuel plot:        {result['fuel_plot']}")
    print("=" * 60)
    return 0


if __name__ == "__main__":
    sys.exit(main())
