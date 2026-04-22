"""
Season ingestion pipeline.

Given a list of years, this module:
1. Enumerates every race in each season.
2. Loads each race's laps, telemetry, and weather.
3. Joins weather onto the lap frame.
4. Writes one parquet file per race to data/raw/.
5. Concatenates everything into data/raw/all_laps.parquet for
   downstream processing.

Why parquet and not CSV: lap data has proper dtypes (timedeltas,
categoricals). Parquet preserves them; CSV loses them.

Why per-race files AND a combined file: per-race files let us rerun
cleaning on a single race without touching the others. The combined
file is what Month 2's model will actually train on.
"""
from __future__ import annotations

import logging
import time
from pathlib import Path

import pandas as pd

from config.settings import RAW_DIR, SEASONS
from src.pipeline.loader import (
    SessionHandle,
    iter_season_races,
    load_session,
    session_to_laps_frame,
)
from src.pipeline.weather import attach_weather

logger = logging.getLogger(__name__)


def _race_parquet_path(handle: SessionHandle) -> Path:
    """Where on disk this race's parquet lives."""
    safe_name = handle.event_name.replace(" ", "_").replace("/", "-")
    return RAW_DIR / f"{handle.year}_R{handle.round_number:02d}_{safe_name}.parquet"


def ingest_race(handle: SessionHandle, force: bool = False) -> pd.DataFrame | None:
    """
    Ingest a single race and cache it to parquet.

    If the parquet already exists and force=False, reads from disk
    instead of redownloading. This makes reruns of the full pipeline
    cheap once the first run is done.
    """
    path = _race_parquet_path(handle)

    if path.exists() and not force:
        logger.info("Cache hit: %s", handle)
        return pd.read_parquet(path)

    logger.info("Loading %s ...", handle)
    t0 = time.time()

    session = load_session(handle)
    if session is None:
        return None

    laps = session_to_laps_frame(session, handle)
    if laps is None:
        logger.warning("No laps for %s", handle)
        return None

    laps = attach_weather(laps, session)

    # Timedelta columns don't round-trip cleanly through older parquet
    # writers. Convert to seconds (float) which is also what we want
    # for the model anyway.
    for col in ["LapTime", "Sector1Time", "Sector2Time", "Sector3Time",
                "PitInTime", "PitOutTime", "LapStartTime"]:
        if col in laps.columns:
            laps[col] = laps[col].dt.total_seconds()

    laps.to_parquet(path, index=False)
    logger.info("Saved %s (%d laps, %.1fs)", path.name, len(laps), time.time() - t0)
    return laps


def ingest_season(year: int, force: bool = False) -> int:
    """Ingest every race in a season. Returns the number of races successfully loaded."""
    count = 0
    for handle in iter_season_races(year):
        df = ingest_race(handle, force=force)
        if df is not None:
            count += 1
    return count


def ingest_all(seasons: list[int] | None = None, force: bool = False) -> pd.DataFrame:
    """
    Run the full pipeline across all configured seasons.

    Returns the concatenated DataFrame (also written to
    data/raw/all_laps.parquet).
    """
    seasons = seasons or SEASONS
    frames: list[pd.DataFrame] = []

    for year in seasons:
        logger.info("=" * 60)
        logger.info("Season %s", year)
        logger.info("=" * 60)
        loaded = ingest_season(year, force=force)
        logger.info("Season %s: %d races ingested", year, loaded)

    # Collect every per-race parquet we've ever written. This picks up
    # races from prior runs too, which is what we want.
    for path in sorted(RAW_DIR.glob("*.parquet")):
        if path.name == "all_laps.parquet":
            continue
        frames.append(pd.read_parquet(path))

    if not frames:
        logger.error("No races ingested. Check network / year range.")
        return pd.DataFrame()

    combined = pd.concat(frames, ignore_index=True)
    combined_path = RAW_DIR / "all_laps.parquet"
    combined.to_parquet(combined_path, index=False)
    logger.info("Wrote combined file: %s (%d laps)", combined_path, len(combined))
    return combined
