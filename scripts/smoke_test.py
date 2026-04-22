"""
Smoke test: load ONE race and print a summary.

Run this first to verify your environment is wired up correctly
before kicking off the full 2020-2025 ingestion (which takes a while
on a cold cache).

Usage:
    python -m scripts.smoke_test
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.pipeline.loader import SessionHandle
from src.pipeline.ingest import ingest_race


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    # 2024 Bahrain GP (Round 1) - reliably available, no weather surprises.
    handle = SessionHandle(
        year=2024,
        round_number=1,
        event_name="Bahrain Grand Prix",
        session_type="R",
    )

    df = ingest_race(handle, force=False)
    if df is None or df.empty:
        print("FAILED: no data returned")
        return 1

    print("\n=== Smoke test: 2024 Bahrain GP ===")
    print(f"Laps: {len(df)}")
    print(f"Drivers: {df['Driver'].nunique()}")
    print(f"Compounds: {sorted(df['Compound'].dropna().unique())}")
    print("\nFirst 3 laps (selected columns):")
    cols = ["Driver", "LapNumber", "LapTime", "Compound", "TyreLife", "TrackTemp"]
    available = [c for c in cols if c in df.columns]
    print(df[available].head(3).to_string(index=False))
    print("\nOK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
