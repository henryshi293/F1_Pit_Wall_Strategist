"""
Pit Wall Strategist - Global configuration.

Centralizes paths, season ranges, and session types so the rest of the
pipeline never hard-codes them.
"""
from pathlib import Path

# ------------------------------------------------------------------
# Paths
# ------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
CACHE_DIR = DATA_DIR / "cache"       # FastF1's on-disk cache
RAW_DIR = DATA_DIR / "raw"           # Per-session parquet dumps
PROCESSED_DIR = DATA_DIR / "processed"  # Cleaned, feature-engineered tables
LOG_DIR = PROJECT_ROOT / "logs"

for _d in (CACHE_DIR, RAW_DIR, PROCESSED_DIR, LOG_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# ------------------------------------------------------------------
# Data scope
# ------------------------------------------------------------------
# The roadmap says 2024-2026; user requested 2020-2025 for more data.
SEASONS = list(range(2020, 2026))  # 2020, 2021, 2022, 2023, 2024, 2025

# We only need the race (R) for tire degradation modelling. Qualifying/
# practice can be added later if we want to study single-lap pace.
SESSION_TYPES = ["R"]

# ------------------------------------------------------------------
# FastF1 cache
# ------------------------------------------------------------------
# FastF1 caches every download. First run is slow, subsequent runs are
# fast. Never delete this directory unless you want to redownload.
FASTF1_CACHE = str(CACHE_DIR)

# ------------------------------------------------------------------
# Pipeline behaviour
# ------------------------------------------------------------------
# If a session fails (network, missing data, future race), should we
# abort the whole pipeline or skip it and keep going?
SKIP_ON_ERROR = True

# Compounds we care about for the degradation model. Anything else
# (INTERMEDIATE, WET, UNKNOWN) gets dropped during processing.
SLICK_COMPOUNDS = {"SOFT", "MEDIUM", "HARD"}
