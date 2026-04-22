"""
Entry point: ingest 2020-2025 F1 race data.

Usage:
    python -m scripts.run_ingest                  # all configured seasons
    python -m scripts.run_ingest --years 2024     # single season
    python -m scripts.run_ingest --years 2023 2024 2025
    python -m scripts.run_ingest --force          # re-download everything

On a cold cache, expect ~5-10 minutes per season (FastF1 has to pull
every race from the F1 API). Subsequent runs are near-instant.
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

# Make `config` and `src` importable when running as a script.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config.settings import SEASONS, LOG_DIR
from src.pipeline.ingest import ingest_all


def setup_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(LOG_DIR / "ingest.log"),
        ],
    )
    # FastF1 is chatty at INFO level; bump it down one notch.
    logging.getLogger("fastf1").setLevel(logging.WARNING)


def main() -> int:
    parser = argparse.ArgumentParser(description="Ingest F1 race data via FastF1.")
    parser.add_argument(
        "--years",
        nargs="+",
        type=int,
        default=SEASONS,
        help=f"Seasons to ingest (default: {SEASONS})",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Redownload and overwrite existing per-race parquets.",
    )
    args = parser.parse_args()

    setup_logging()
    logger = logging.getLogger("run_ingest")
    logger.info("Ingesting seasons: %s (force=%s)", args.years, args.force)

    df = ingest_all(seasons=args.years, force=args.force)

    if df.empty:
        logger.error("Pipeline produced no data.")
        return 1

    # Quick summary so the user can sanity-check the run at a glance.
    print("\n" + "=" * 60)
    print("INGESTION SUMMARY")
    print("=" * 60)
    print(f"Total laps:      {len(df):,}")
    print(f"Seasons:         {sorted(df['Year'].unique())}")
    print(f"Races:           {df.groupby('Year')['RoundNumber'].nunique().to_dict()}")
    print(f"Drivers:         {df['Driver'].nunique()}")
    print(f"Compounds seen:  {sorted(df['Compound'].dropna().unique())}")
    print("=" * 60)
    return 0


if __name__ == "__main__":
    sys.exit(main())
