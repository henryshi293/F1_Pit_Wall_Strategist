# Pit Wall Strategist — Month 1 Pipeline

Telemetry ingestion pipeline for the F1 Pit Wall Strategist project. This module handles Month 1, Step 1: pulling and caching 2020–2025 race data via the FastF1 library.

## What this does

1. Enumerates every race in each target season.
2. Downloads laps, telemetry, and weather from the F1 timing API (via FastF1).
3. Joins weather readings onto each lap (asof-merge on time).
4. Writes per-race parquet files to `data/raw/`.
5. Produces a combined `data/raw/all_laps.parquet` for downstream modelling.

## Prerequisites

- Python 3.10 or newer
- ~3 GB free disk for the FastF1 cache (6 seasons × ~22 races × telemetry is chunky)
- Internet connection for the first run (subsequent runs hit the local cache)

## Local setup

```bash
# 1. Clone / copy the project
cd pit-wall-strategist

# 2. Create and activate a virtual env (recommended)
python -m venv .venv
source .venv/bin/activate          # macOS/Linux
# .venv\Scripts\activate            # Windows PowerShell

# 3. Install dependencies
pip install -r requirements.txt
```

## First run — smoke test

Before kicking off the full 6-season ingest, verify your environment works on a single race (≈30 seconds on a cold cache):

```bash
python -m scripts.smoke_test
```

You should see output like:

```
=== Smoke test: 2024 Bahrain GP ===
Laps: 948
Drivers: 20
Compounds: ['HARD', 'MEDIUM', 'SOFT']
```

If that works, you're good.

## Full ingestion

```bash
# All configured seasons (2020-2025)
python -m scripts.run_ingest

# Just one or two seasons
python -m scripts.run_ingest --years 2024 2025

# Force a redownload (ignores cached parquets)
python -m scripts.run_ingest --force
```

Expect roughly **5–10 minutes per season** on a cold cache. After the first run, reruns take seconds because everything reads from `data/cache/` and `data/raw/`.

## Project structure

```
pit-wall-strategist/
├── config/
│   └── settings.py         # Paths, seasons, compounds
├── src/pipeline/
│   ├── loader.py           # FastF1 session loading + error handling
│   ├── weather.py          # Weather-to-lap asof merge
│   └── ingest.py           # Orchestration, parquet I/O
├── scripts/
│   ├── smoke_test.py       # Single-race sanity check
│   └── run_ingest.py       # Main CLI entry point
├── data/
│   ├── cache/              # FastF1's internal cache (don't touch)
│   ├── raw/                # Per-race parquets + all_laps.parquet
│   └── processed/          # Cleaned data (Month 1 Step 2)
├── notebooks/              # Exploration / EDA
├── requirements.txt
└── README.md
```

## What's in each lap row

After ingestion, every row in `all_laps.parquet` represents one lap driven by one driver, with columns including:

| Column | Meaning |
|---|---|
| `Year`, `RoundNumber`, `EventName`, `Circuit` | Race identification |
| `Driver`, `Team` | Who drove it |
| `LapNumber`, `LapTime` (seconds) | Lap index + time |
| `Sector1Time`, `Sector2Time`, `Sector3Time` | Per-sector splits |
| `Compound` | SOFT / MEDIUM / HARD / INTERMEDIATE / WET |
| `TyreLife` | Laps on this set of tires |
| `FreshTyre` | Was this tire new when fitted? |
| `Stint` | Which stint of the race (1, 2, 3…) |
| `PitInTime`, `PitOutTime` | Pit-lane entry/exit timestamps |
| `TrackStatus` | Yellow flags, SC, VSC, red (used for pruning in Step 2) |
| `AirTemp`, `TrackTemp`, `Humidity`, `Rainfall` | Weather at lap start |

## What's NOT in here yet (coming in Step 2)

- SC / VSC / in-lap / out-lap pruning
- Fuel-corrected lap times
- Stint-level indexing for degradation curves

Those live in Step 2 — the "clean pace baseline" deliverable.

## Troubleshooting

**`RateLimitExceeded` from FastF1:** The API throttles aggressive pulling. Wait 5 minutes and rerun; the cache will resume where it left off.

**A 2025 race fails to load:** Not every GP is on the schedule yet at ingest time, and FastF1 sometimes lags by a day or two after a race. `SKIP_ON_ERROR=True` in `config/settings.py` means the pipeline just skips and continues. Check `logs/ingest.log` for the specifics.

**Parquet schema mismatch on combine:** If you change column logic mid-run, delete `data/raw/all_laps.parquet` (not the per-race files) and rerun — the combine step will rebuild it.

**Out-of-memory on the combine step:** Unlikely with 6 seasons (~150k rows total), but if it happens, edit `ingest_all()` to write combined parquet incrementally using `pyarrow.parquet.ParquetWriter`.
