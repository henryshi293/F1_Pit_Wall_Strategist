# Pit Wall Strategist

An ML system for predicting Formula 1 tire degradation and pit-stop windows, wrapped in a Gemini-powered race-engineer interface. The project follows a three-Stage roadmap:

- **Stage 1** ingests and cleans 2020–2025 race data (via FastF1)
- **Stage 2** trains per-compound degradation models and a cliff classifier
- **Stage 3** wraps the model in a conversational Race Engineer (Gemini 2.5 Flash) and a Streamlit dashboard

This repo currently includes Stages 1, 2, and Stage 3 Step 1 (the CLI race engineer).

## Project status

| Stage | Deliverable | Status |
|---|---|---|
| Stage 1 — Step 1 | FastF1 ingestion pipeline | ✅ Complete |
| Stage 1 — Step 2 | Clean pace baseline + fuel correction | ✅ Complete |
| Stage 2 — Step 1 | Per-compound degradation models | ✅ Complete |
| Stage 2 — Step 2 | Cliff classifier (predict performance cliffs) | ✅ Complete |
| Stage 3 — Step 1 | Gemini-powered Race Engineer (CLI) | ✅ Complete |
| Stage 3 — Step 2 | Streamlit dashboard | ⏳ Next |

## Headline results (v1)

- **Regression test MAE: 0.81 seconds** (HARD 0.73s, MEDIUM 0.85s, SOFT 1.06s)
- **Cliff prediction hit rate: 33.8% within ±2 laps**, MAE 4.66 laps, bias −0.26 (unbiased)
- **Race engineer**: Gemini 2.5 Flash produces grounded, F1-style tactical bullets in <2s per query

## Prerequisites

- Python 3.10 or newer
- ~3 GB free disk for the FastF1 cache
- Internet connection for the first ingest
- For Stage 3: a free Google AI Studio API key from https://aistudio.google.com/apikey

## Local setup

```bash
cd pit-wall-strategist

python -m venv .venv
source .venv/bin/activate           # macOS/Linux
.venv\Scripts\activate              # Windows PowerShell

pip install -r requirements.txt

# Stage 3 only: set your Gemini key
$env:GOOGLE_API_KEY="your-key-here"           # PowerShell (current session)
export GOOGLE_API_KEY="your-key-here"         # bash/zsh
```

## Pipeline at a glance

```
FastF1 API
    │   scripts.run_ingest
    ▼
data/raw/all_laps.parquet                     (~143k raw laps)
    │   scripts.run_clean
    ▼
data/processed/clean_laps.parquet             (~119k clean laps, fuel-corrected)
    │   scripts.run_train
    ▼
data/models/{SOFT,MEDIUM,HARD}/               (3 trained Random Forest regressors)
    │   scripts.run_cliff
    ▼
data/processed/evaluations/cliff/             (cliff predictions + diagnostics)
    │   scripts.run_engineer  (+ Gemini API)
    ▼
Race-engineer advisory                        (3-5 tactical bullets)
```

Each stage caches its output, so you only re-run what changed downstream. Smoke tests exist for every stage to validate logic without needing real data.

---

## Stage 1 — Data pipeline

### Step 1: Ingestion

```bash
# Smoke test on a single race (~30 sec on cold cache)
python -m scripts.smoke_test

# Full 6-season ingest (5–10 minutes per season on cold cache)
python -m scripts.run_ingest

# Subset
python -m scripts.run_ingest --years 2024 2025

# Force redownload
python -m scripts.run_ingest --force
```

**On rate limits:** FastF1 enforces 500 API calls/hour, which works out to ~80–100 races. A full 6-season ingest will hit the limit. The pipeline catches the `RateLimitExceededError`, skips the failed race, and keeps going. Just wait an hour and rerun — the cache layer means it'll only retry the missing races.

### Step 2: Cleaning + fuel correction

```bash
python -m scripts.run_clean
```

Drops laps tainted for tire-degradation modelling: pit-in, pit-out, lap 1, any TrackStatus involving SC/VSC/yellow/red, invalid lap times, invalid compounds. Typical retention: ~85% of raw laps survive.

Fuel correction adds `FuelCorrectedLapTime_simple` (constant 0.055s/lap penalty) and `FuelCorrectedLapTime_circuit` (per-circuit fuel-burn rates). Stage 2 uses `FuelBurnedKg` directly as a feature so the model can learn the fuel effect from data.

Diagnostic plots are written to `data/processed/diagnostics/`.

---

## Stage 2 — Modelling

### Step 1: Per-compound degradation models

```bash
python -m scripts.smoke_test_training        # ~10 sec
python -m scripts.run_train                  # ~2-5 minutes
```

Three Random Forest regressors, one each for SOFT / MEDIUM / HARD. INTERMEDIATE and WET are excluded (insufficient data; wet pace is dominated by rain conditions, not tire wear).

**The target is `DegradationDelta`, not raw `LapTime`.**
This was the architectural decision that made the project work. Raw lap time is dominated by car pace (Williams 2020 vs Red Bull 2024 differs by ~5s), circuit (Monaco 75s vs Spa 106s), and era (the 2022 ground-effect change). Even with one-hot Driver/Team/Circuit features, the model can't reliably extrapolate to test races.

```
DegradationDelta = LapTime − DriverBaseline
```

where `DriverBaseline` is the median of the 3 fastest clean laps for each `(Year, RoundNumber, Driver, Compound)` group. This change moved overall test MAE from ~5s to ~0.8s — a 6× improvement from one architectural decision.

**Train/test split: race-level, stratified by circuit.** A naive race-level split puts entire circuits in test by random chance. Stratifying by `EventName` guarantees every circuit appears in both train and test. Without this fix, per-circuit MAE varied 10× (1.4s–18s); with it, the spread is 2× for circuits with adequate sample size.

**Outputs** (one directory per compound under `data/models/`):
- `model.joblib`, `encoders.joblib`, `feature_names.json`, `metadata.json`, `feature_importances.csv`

Evaluation outputs go to `data/processed/evaluations/` (per-circuit, per-stint, per-tyre-life MAE breakdowns).

### Step 2: Cliff classifier

```bash
python -m scripts.smoke_test_cliff           # ~5 sec
python -m scripts.run_cliff                  # ~3-8 minutes (calibration is slow)
```

A **cliff** is the lap where a tire's performance falls off — operationally `Δ Lap Time > 0.5s` lap-over-lap on the same tires.

**Two parallel pipelines:**

1. **Detect actual cliffs** in observed history by scanning clean laps stint-by-stint.
2. **Project cliffs from a seed lap** (default lap 5 of each stint) by running the trained model forward through 30 hypothetical future laps.

**Hybrid cliff detection** in projection space. The cliff is the first projected lap where **either** `PredictedDelta > T` (absolute degradation crosses the cliff regime) **or** the predicted lap-over-lap Δ exceeds 0.5s. The lap-over-lap condition rarely fires alone because Random Forest predictions are smoother than real lap-time data; the absolute-delta condition is what catches most cliffs.

`T` is calibrated per compound by sweeping a candidate set against actual cliffs and picking the threshold with lowest lap-MAE.

Outputs land in `data/processed/evaluations/cliff/` with two diagnostic plots (scatter + error histogram) and a confusion table.

### Known limitations of v1

- **Cliff hit rate ~34%** vs roadmap-aspirational 100%. Realistic ceiling without telemetry features is probably 50–60%.
- **Street-circuit underperformance.** Monaco / Singapore / Saudi MAE is ~2× higher than permanent tracks.
- **Train/test gap is moderate.** Train MAE is ~0.6× test MAE — some overfit but not pathological.

---

## Stage 3 — Race Engineer

### Step 1: CLI race engineer (Gemini-powered)

```bash
# Smoke test with mock LLM (no API call)
python -m scripts.smoke_test_engineer

# Mock query (loads real data, uses canned LLM response)
python -m scripts.run_engineer --year 2024 --round 1 --driver VER --lap 30 --mock

# Real Gemini query
python -m scripts.run_engineer --year 2024 --round 1 --driver VER --lap 30
```

For each `(year, round, driver, lap)` query, the engineer:

1. **Extracts stint state** — compound, tyre life, current lap time, driver baseline, weather.
2. **Computes race context** — pace trend (last 3 laps), approximate field rank, track-temp trend, historical typical stint length for this compound on this circuit.
3. **Projects the cliff** using the trained model + calibrated thresholds.
4. **Builds a structured prompt** containing all of the above and sends it to Gemini 2.5 Flash with a strict system prompt that enforces F1-engineer style.
5. **Returns 3-5 tactical bullets** in clipped radio voice ("Box this lap, box this lap").

The system prompt is intentionally tight: action-focused output, hyphen bullets only, never invent numbers, distinguish "no cliff in horizon" from "cliff next lap."

**Lap times are formatted as M:SS.mmm** (`1:35.771`) per F1 convention, both in the CLI display and inside the Gemini prompt. Deltas (degradation, gaps) stay in raw seconds (`+0.567s`).

**Useful flags:**
- `--mock` swaps in a `MockLLMClient` for offline testing
- `--show-prompt` prints the full data block sent to Gemini
- `--list-drivers` and `--list-laps` help discover what's available

**Sample output:**

```
======================================================================
RACE ENGINEER — Bahrain Grand Prix (2024)
======================================================================
Driver: VER (Red Bull Racing)
Lap 30, HARD (life: 13), stint #2
Latest lap: 1:35.771 (baseline 1:35.204, deg +0.567s)
Cliff projected: lap 31 (1 from now, window 31–35)
----------------------------------------------------------------------
ADVICE:
- Cliff projected for next lap, lap 31.
- Degradation is +0.567s, pace degrading by +0.147s/lap.
- Box this lap, box this lap.
- Target window for the stop is laps 31 to 35.
======================================================================
```

**Important Gemini settings (in `src/engineer/gemini_client.py`):**
- `model="gemini-2.5-flash"` — the roadmap mentioned "Gemini 3 Flash" but that was deprecated in March 2026
- `thinking_budget=0` — race engineering is a translation task, not a reasoning puzzle. Disabling thinking keeps responses fast and within token budget
- `max_output_tokens=1500` — generous headroom; a 400-token cap left earlier responses truncated mid-sentence
- `temperature=0.4` — low to keep advice deterministic and tactical

### Cliff thresholds: engineer-tuned vs calibrated

The engineer uses hand-picked thresholds (`SOFT=1.0s`, `MEDIUM=1.5s`, `HARD=2.0s`) defined in `src/engineer/projection.py::ENGINEER_DEFAULT_THRESHOLDS`. These represent "the tire is genuinely in the falling-off regime."

Stage 2's calibration step picked tighter values (~0.5s) optimized for the cliff-classifier's accuracy metric — appropriate for that evaluation, but too eager when used at random mid-stint moments by the engineer (it would classify a normal mid-stint lap as already-past-cliff).

Pass `--use-calibrated-thresholds` to opt into the Stage 2 values explicitly:
```bash
python -m scripts.run_engineer --year 2024 --round 1 --driver VER --lap 30 --use-calibrated-thresholds
```

### Test harness

```bash
python -m scripts.test_engineer              # 10 scenarios, real Gemini (~2 min with rate-limit pacing)
python -m scripts.test_engineer --mock       # No API calls, validates data pipeline only
python -m scripts.test_engineer --scenarios 1 3 5   # Subset
```

Produces a markdown report at `data/processed/evaluations/engineer_tests.md` covering 10 unique races across the 2024 calendar, with stint state, race context, cliff projection, and Gemini's advice for each scenario. Re-runnable to detect regressions when the prompt or thresholds change. Includes 13s pacing between calls to stay under Gemini free-tier limits (5 RPM, 20 RPD).

### Known limitations of the engineer

- **Wet/mixed-condition races are out of domain.** Step 2's cleaning doesn't filter for laps with active rainfall or laps in the dry-to-wet transition zone. The model treats a damp lap as if it were a dry one, which produces misleading "cliff at next lap" predictions during weather chaos. Scenario 9 in the test harness is a deliberate boundary test demonstrating this. Real F1 strategy software has separate models for wet/inter compounds; building one is its own project.
- **No-cliff stints with low pace baseline.** When a driver's `DriverBaseline` is set by 3 unusually-fast laps, normal mid-stint pace can register as +1.5s degradation when the tire is actually fine. The engineer-tuned thresholds (1.0/1.5/2.0) absorb most of this, but edge cases remain.
- **Gemini-specific quirks**: the model occasionally hallucinates corner numbers ("Turn 3 and Turn 10") that match circuit features but weren't in the prompt. Harmless flavor, but worth knowing if you ever quote the advice verbatim.
- **Free-tier API limits.** Gemini Flash free tier is 5 RPM / 20 RPD. The test harness paces calls to fit, but for the upcoming Streamlit dashboard, expect to hit limits during heavy live-sim use.

---

## Project structure

```
pit-wall-strategist/
├── config/
│   └── settings.py
├── src/
│   ├── pipeline/                      # Stage 1
│   │   ├── loader.py                  # FastF1 session loading
│   │   ├── weather.py                 # Lap–weather time-asof merge
│   │   ├── ingest.py                  # Step 1 orchestration
│   │   ├── pruning.py                 # Lap-quality filtering
│   │   ├── fuel.py                    # Fuel correction
│   │   ├── clean.py                   # Step 2 orchestration
│   │   └── diagnostics.py             # Before/after pace plots
│   ├── models/                        # Stage 2
│   │   ├── features.py                # Feature engineering, baselines
│   │   ├── split.py                   # Stratified race-level split
│   │   ├── train.py                   # Per-compound RF training
│   │   ├── evaluate.py                # MAE breakdowns
│   │   ├── cliff.py                   # Detect + project cliffs
│   │   └── cliff_eval.py              # Cliff metrics + plots
│   └── engineer/                      # Stage 3
│       ├── stint_state.py             # Stint snapshot extraction
│       ├── race_context.py            # Pace/rank/weather trends
│       ├── projection.py              # Single-stint cliff wrapper
│       ├── gemini_client.py           # LLM interface + prompt template
│       ├── engineer.py                # RaceEngineer orchestrator
│       └── formatting.py              # M:SS.mmm lap-time formatter
├── scripts/
│   ├── smoke_test.py                  # Single-race ingest test
│   ├── run_ingest.py                  # Full ingest CLI
│   ├── smoke_test_cleaning.py         # Cleaning logic test
│   ├── run_clean.py                   # Cleaning CLI
│   ├── smoke_test_training.py         # Training pipeline test
│   ├── run_train.py                   # Training CLI
│   ├── smoke_test_cliff.py            # Cliff classifier test
│   ├── run_cliff.py                   # Cliff CLI
│   ├── smoke_test_engineer.py         # Race-engineer test (mock LLM)
│   ├── run_engineer.py                # Race-engineer CLI (Gemini)
│   ├── test_engineer.py               # 10-scenario integration test (real Gemini)
│   └── verify_data.py                 # Quick data integrity check
├── data/
│   ├── cache/                         # FastF1 cache (gitignored)
│   ├── raw/                           # Per-race + combined parquets
│   ├── processed/                     # Cleaned laps, evaluations, plots
│   └── models/                        # Trained per-compound RF models
├── logs/
├── notebooks/
├── requirements.txt
└── README.md
```

## Schema reference

### Raw laps (`data/raw/all_laps.parquet`)

| Column | Meaning |
|---|---|
| `Year`, `RoundNumber`, `EventName`, `Circuit`, `Country` | Race identification |
| `Driver`, `Team` | Who drove it |
| `LapNumber`, `LapTime` (seconds) | Lap index + time |
| `Sector1Time`, `Sector2Time`, `Sector3Time` | Per-sector splits (seconds) |
| `Compound` | SOFT / MEDIUM / HARD / INTERMEDIATE / WET |
| `TyreLife`, `FreshTyre`, `Stint` | Tire metadata |
| `PitInTime`, `PitOutTime` | Pit-lane entry/exit timestamps (seconds) |
| `TrackStatus` | String: `1`=clear, `2`=yellow, `4`=SC, `5`=red, `6`/`7`=VSC |
| `AirTemp`, `TrackTemp`, `Humidity`, `Pressure`, `Rainfall`, `WindSpeed`, `WindDirection` | Weather at lap start |

### Clean laps (`data/processed/clean_laps.parquet`)

Everything in raw, plus:

| Column | Meaning |
|---|---|
| `IsInLap`, `IsOutLap`, `IsFirstLap`, `HasBadStatus`, `HasValidLapTime`, `HasValidCompound`, `IsCleanLap` | Quality flags |
| `FuelCorrectedLapTime_simple`, `FuelCorrectedLapTime_circuit`, `FuelBurnedKg` | Fuel correction |
| `StintLapsSoFar` | Laps INTO current stint (0-indexed) |
| `DriverBaseline` | Median of 3 fastest clean laps per (Year, RoundNumber, Driver, Compound) |
| `DegradationDelta` | `LapTime − DriverBaseline` (the modelling target) |

---

## Troubleshooting

**`RateLimitExceededError` from FastF1.** API throttle (500/hour). Wait 60 minutes, rerun `python -m scripts.run_ingest` — only the missing races retry.

**A 2025 race fails to load.** Not every GP is on the schedule yet at ingest time. `SKIP_ON_ERROR=True` in `config/settings.py` makes the pipeline continue past failed sessions.

**Compound mix shows `'None'` or `'nan'`.** Stale `__pycache__`. Clear with `Get-ChildItem -Path . -Filter "__pycache__" -Recurse -Directory | Remove-Item -Recurse -Force` (PowerShell), then rerun `python -m scripts.run_clean`.

**Sklearn `UserWarning` flood from joblib.** Cosmetic. Already suppressed at the top of `scripts/run_cliff.py` and `scripts/run_engineer.py`. If it returns, run with `$env:PYTHONWARNINGS="ignore::UserWarning"`.

**Gemini response truncated mid-sentence.** Token budget too low. Verify `max_output_tokens=1500` and `thinking_budget=0` in `src/engineer/gemini_client.py`.

**`GOOGLE_API_KEY env var not set`.** Get a free key at https://aistudio.google.com/apikey. Set with `$env:GOOGLE_API_KEY="..."` (PowerShell) or `export GOOGLE_API_KEY="..."` (bash). Or pass `--mock` to skip the API entirely.

---

## Tech stack

- **Data engine:** FastF1 (telemetry, timing, weather, race control)
- **Storage:** Parquet via pyarrow
- **ML:** scikit-learn `RandomForestRegressor`
- **LLM:** Google Gemini 2.5 Flash via `google-genai` SDK
- **Coming in Stage 3 Step 2:** Streamlit dashboard with replay slider + live-sim play/pause