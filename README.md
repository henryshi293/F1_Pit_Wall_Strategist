# Pit Wall Strategist

An ML system for predicting Formula 1 tire degradation and pit-stop windows using telemetry from the FastF1 library. The project follows a three-month roadmap: **Month 1** ingests and cleans 2020–2025 race data, **Month 2** trains per-compound degradation models and a cliff classifier, and **Month 3** (in progress) wraps the model in a Gemini-powered race engineer interface.

This repo is the result of building Months 1 and 2 end-to-end: ~143,000 raw laps cleaned to ~119,000 modelling-ready laps, three Random Forest regressors, and a hybrid cliff-detection pipeline with calibrated thresholds.

## Project Structure

| Stage             | Deliverable |
|-------------------|---|
| Stage 1 Step 1    | FastF1 ingestion pipeline|
| Stage 1 Step 2    | Clean pace baseline + fuel correction|
| Stage 2 Step 1    | Per-compound degradation models |
| Stage 2 Step 2    | Cliff classifier (predict performance cliffs) |
| Stage 3           | Gemini integration + Streamlit dashboard |

## Headline results (v1)

- **Regression test MAE: 0.81 seconds** (HARD 0.73s, MEDIUM 0.85s, SOFT 1.06s)
- **Cliff prediction hit rate: 33.8% within ±2 laps** of historical reality, on 4,365 scoreable stints
- **Cliff bias: −0.26 laps** (the model is unbiased — predictions are not systematically early or late)

## Prerequisites

- Python 3.10 or newer
- ~3 GB free disk for the FastF1 cache
- Internet connection for the first ingest (subsequent runs hit the local cache)

## Local setup

```bash
# Clone and enter the project
cd pit-wall-strategist

# Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate           # macOS/Linux
.venv\Scripts\activate              # Windows PowerShell

# Install dependencies
pip install -r requirements.txt
```

## Pipeline at a glance

```
FastF1 API
    │
    │  scripts.run_ingest
    ▼
data/raw/all_laps.parquet                  (~143k raw laps)
    │
    │  scripts.run_clean
    ▼
data/processed/clean_laps.parquet          (~119k clean laps, fuel-corrected)
    │
    │  scripts.run_train
    ▼
data/models/{SOFT,MEDIUM,HARD}/            (3 trained Random Forest regressors)
    │
    │  scripts.run_cliff
    ▼
data/processed/evaluations/cliff/          (cliff predictions + diagnostics)
```

Each stage caches its output, so you only re-run what changed downstream. Smoke tests exist for every stage to validate logic without needing real data.

---

## Stage 1 — Data pipeline

### Step 1: Ingestion

Pulls race weekend data via FastF1: laps, telemetry, weather, race control messages.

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

The combined parquet is rebuilt from every per-race file in `data/raw/`, so partial runs accumulate correctly across multiple sessions.

### Step 2: Cleaning + fuel correction

```bash
python -m scripts.run_clean
```

Drops laps that are tainted for tire-degradation modelling:

| Filter | Why |
|---|---|
| `IsInLap` | Lap ends in pit stop — the car coasted down the pit lane |
| `IsOutLap` | Lap starts from pit exit — cold tires, no flying start |
| `IsFirstLap` | Race-start chaos, grid positions dominate |
| `HasBadStatus` | TrackStatus contains 2 (yellow), 4 (SC), 5 (red), 6 (VSC), or 7 (VSC ending) |
| `~HasValidLapTime` | LapTime is null or non-positive |
| `~HasValidCompound` | Compound is `None`, `UNKNOWN`, or `nan` (FastF1 occasionally has gaps) |

Typical retention: ~85% of raw laps survive (lower than naive expectations because most races are lightly affected).

Fuel correction adds two columns alongside raw `LapTime`:

- `FuelCorrectedLapTime_simple` — constant 0.055s/lap penalty (industry rule of thumb: 110kg × 0.03s/kg ÷ 60 laps)
- `FuelCorrectedLapTime_circuit` — uses per-circuit fuel-burn rates from `src/pipeline/fuel.py::CIRCUIT_FUEL_BURN_KG_PER_LAP`

Both are kept; `Stage 2`'s features include `FuelBurnedKg` so the model can learn the fuel effect from data rather than relying on a fixed coefficient.

**Diagnostic plots** are written to `data/processed/diagnostics/`:
- `pace_before_after.png` — pace curve raw vs cleaned for a representative race
- `fuel_correction_effect.png` — raw vs simple-corrected vs circuit-corrected for the longest stint

---

## Stage 2 — Modelling

### Step 1: Per-compound degradation models

```bash
# Smoke test on synthetic data (~10 sec)
python -m scripts.smoke_test_training

# Real training run (~2–5 minutes)
python -m scripts.run_train
```

**Three Random Forest regressors**, one each for SOFT / MEDIUM / HARD. INTERMEDIATE and WET are excluded — too few clean laps to model degradation reliably (wet pace is dominated by rain conditions, not tire wear).

**The target is `DegradationDelta`, not raw `LapTime`.**
This was the architectural decision that made the project work. Raw lap time is dominated by car pace (Williams 2020 vs Red Bull 2024 differs by 5+ seconds), circuit (Monaco 75s vs Spa 106s), and era (the 2022 ground-effect regulation change). Even with one-hot Driver/Team/Circuit features, the model can't reliably extrapolate to test races.

Instead we predict:

```
DegradationDelta = LapTime − DriverBaseline
```

where `DriverBaseline` is the median of the 3 fastest clean laps for each `(Year, RoundNumber, Driver, Compound)` group. This strips out absolute car/circuit/compound pace; what remains is pure tire degradation.

This change moved overall test MAE from ~5s to ~0.8s — a 6× improvement from one architectural decision.

**Features (13 total before encoding):**

| Numeric (10) | Categorical (3) |
|---|---|
| TyreLife, LapNumber, FuelBurnedKg | Circuit |
| TrackTemp, AirTemp, Humidity, WindSpeed | Driver |
| Stint, StintLapsSoFar, Year | Team |

**Train/test split: race-level, stratified by circuit.** A naive race-level split puts entire circuits in test by random chance (e.g., all Russian GPs ending up in test, leaving the model blind). Stratifying by `EventName` guarantees every circuit appears in both train and test. Without this fix, per-circuit MAE varied 10× (1.4s–18s); with it, the spread is 2× (0.5s–1.5s) for circuits with adequate sample size.

**Hyperparameters** (in `src/models/train.py`):

```
n_estimators=200, max_depth=20, min_samples_split=10,
min_samples_leaf=5, max_features="sqrt", n_jobs=-1, random_state=42
```

**Outputs** (one directory per compound under `data/models/`):

- `model.joblib` — the trained `RandomForestRegressor`
- `encoders.joblib` — dict of fitted `OneHotEncoder` per categorical column
- `feature_names.json` — ordered list of feature columns after encoding
- `feature_importances.csv` — RF feature importances
- `metadata.json` — training timestamp, sample counts, MAE, hyperparameters

Evaluation outputs go to `data/processed/evaluations/`:

| File | Contents |
|---|---|
| `eval_overall.csv` | Overall MAE per compound |
| `eval_by_circuit.csv` | MAE by `(Compound, Circuit)` |
| `eval_by_stint.csv` | MAE by `(Compound, Stint number)` |
| `eval_by_life.csv` | MAE by `(Compound, TyreLife bucket)` — reveals U-shape: high error at warm-up and at end-of-life |
| `test_predictions.parquet` | Per-lap predictions vs actuals on the test set |

### Step 2: Cliff classifier

```bash
# Smoke test on synthetic data with planted cliffs (~5 sec)
python -m scripts.smoke_test_cliff

# Real run (~3–8 minutes — calibration is the slow part)
python -m scripts.run_cliff
```

**A "cliff"** is the lap where a tire's performance falls off — operationally defined per the roadmap as `Δ Lap Time > 0.5s` lap-over-lap on the same set of tires.

**Two parallel pipelines:**

1. **Detect actual cliffs in observed history.** Scan clean laps stint-by-stint; for each stint, find the first lap where `LapTime[n] − LapTime[n−1] > 0.5s`. Output: ground-truth cliff catalog at `data/processed/evaluations/cliff/actual_cliffs.csv`.

2. **Project cliffs from a seed lap using the trained models.** Pretend you're the race engineer at lap 5 of a stint: take that lap's features, build hypothetical future laps where TyreLife/LapNumber/FuelBurnedKg increment but everything else stays constant, run them through the model.

**Hybrid cliff detection** in projection space. The cliff is the first projected lap where **either** condition fires:

- `PredictedDelta > T` — absolute degradation crosses the cliff regime
- Lap-over-lap predicted Δ `> 0.5s` — the model itself predicts a sudden spike

The lap-over-lap condition rarely fires alone because Random Forest predictions are smoother than real lap-time data; the absolute-delta condition is what actually catches most cliffs.

**Why hybrid:** lap-over-lap matches the roadmap definition exactly, but on its own, smooth ML predictions almost never spike by 0.5s. Absolute delta gives the model a way to say "this tire has fallen into the degraded regime" via cumulative degradation rather than instantaneous spike.

**Threshold T is calibrated per compound** by sweeping a candidate set `{0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0}` against actual cliffs. The chosen thresholds are saved to `data/processed/evaluations/cliff/calibrated_thresholds.csv`.

**Outputs** (`data/processed/evaluations/cliff/`):

| File | Contents |
|---|---|
| `actual_cliffs.csv` | Ground-truth cliffs detected in observed laps |
| `projected_cliffs.csv` | Model-projected cliff lap per stint |
| `calibrated_thresholds.csv` | Per-compound absolute-delta thresholds picked |
| `cliff_eval_overall.json` | Hit rate, MAE in laps, sample count |
| `cliff_eval_per_compound.csv` | Hit rate broken out per compound |
| `cliff_eval_confusion.csv` | Counts of {actual_yes, projected_yes, both, neither} |
| `cliff_predictions_scatter.png` | Projected vs actual cliff lap (with ±2 hit window) |
| `cliff_error_distribution.png` | Histogram of (projected − actual) cliff-lap errors |

### Known limitations of v1

These are real and fixable in future versions, but were intentionally deferred for shipping speed:

1. **Cliff hit rate ~34% vs roadmap-aspirational 100%.** Realistic ceiling without telemetry features is probably 50–60%. Closing the gap likely requires gap-to-car-ahead (which we don't have without telemetry) or driver-aggression scoring (also telemetry).

2. **Street-circuit underperformance.** Monaco / Singapore / Saudi MAE is ~2× higher than permanent tracks. Traffic effects dominate pace there and we have no traffic features.

3. **Calibration may be saturated at the lower bound.** All compounds calibrated to T=0.5 (the lowest candidate). A more sophisticated calibration metric (hit rate instead of MAE) would likely pick higher thresholds.

4. **Train/test gap is moderate.** Train MAE is ~0.6× test MAE — some overfit but not pathological. A regularization sweep could narrow this.

---

## Project structure

```
pit-wall-strategist/
├── config/
│   └── settings.py                    # Paths, seasons, valid compounds
├── src/
│   ├── pipeline/                      # Stage 1
│   │   ├── loader.py                  # FastF1 session loading
│   │   ├── weather.py                 # Lap–weather time-asof merge
│   │   ├── ingest.py                  # Step 1 orchestration
│   │   ├── pruning.py                 # Lap-quality filtering
│   │   ├── fuel.py                    # Fuel correction
│   │   ├── clean.py                   # Step 2 orchestration
│   │   └── diagnostics.py             # Before/after pace plots
│   └── models/                        # Stage 2
│       ├── features.py                # Feature engineering, baselines
│       ├── split.py                   # Stratified race-level split
│       ├── train.py                   # Per-compound RF training
│       ├── evaluate.py                # MAE breakdowns
│       ├── cliff.py                   # Detect + project cliffs
│       └── cliff_eval.py              # Cliff metrics + plots
├── scripts/
│   ├── smoke_test.py                  # Single-race ingest test
│   ├── run_ingest.py                  # Full ingest CLI
│   ├── smoke_test_cleaning.py         # Cleaning logic test
│   ├── run_clean.py                   # Cleaning CLI
│   ├── smoke_test_training.py         # Training pipeline test
│   ├── run_train.py                   # Training CLI
│   ├── smoke_test_cliff.py            # Cliff classifier test
│   ├── run_cliff.py                   # Cliff CLI
│   └── verify_data.py                 # Quick data integrity check
├── data/
│   ├── cache/                         # FastF1 cache (gitignored)
│   ├── raw/                           # Per-race + combined parquets
│   ├── processed/                     # Cleaned laps, evaluations, plots
│   └── models/                        # Trained per-compound RF models
├── logs/                              # Run logs from each CLI
├── notebooks/                         # Exploration / EDA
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
| `TyreLife` | Laps on this set of tires |
| `FreshTyre` | Was this tire new when fitted? |
| `Stint` | Which stint of the race (1, 2, 3…) |
| `PitInTime`, `PitOutTime` | Pit-lane entry/exit timestamps (seconds) |
| `TrackStatus` | String: `1`=clear, `2`=yellow, `4`=SC, `5`=red, `6`/`7`=VSC |
| `AirTemp`, `TrackTemp`, `Humidity`, `Pressure`, `Rainfall`, `WindSpeed`, `WindDirection` | Weather at lap start |

### Clean laps (`data/processed/clean_laps.parquet`)

Everything in raw, plus:

| Column | Meaning |
|---|---|
| `IsInLap`, `IsOutLap`, `IsFirstLap`, `HasBadStatus`, `HasValidLapTime`, `HasValidCompound`, `IsCleanLap` | Quality flags from pruning |
| `FuelCorrectedLapTime_simple` | Lap time minus simple fuel penalty |
| `FuelCorrectedLapTime_circuit` | Lap time minus circuit-aware fuel penalty |
| `FuelBurnedKg` | Estimated kg of fuel burned by start of this lap |
| `StintLapsSoFar` | Laps INTO current stint (0-indexed) |
| `DriverBaseline` | Median of 3 fastest clean laps per (Year, RoundNumber, Driver, Compound) |
| `DegradationDelta` | `LapTime − DriverBaseline` (the modelling target) |

---

## Troubleshooting

**`RateLimitExceededError` from FastF1.** API throttle (500/hour). Wait 60 minutes, rerun `python -m scripts.run_ingest` — cache layer means only the missing races retry.

**A 2025 race fails to load.** Not every GP is on the schedule yet at ingest time. `SKIP_ON_ERROR=True` in `config/settings.py` makes the pipeline continue past failed sessions. Check `logs/ingest.log` for specifics.

**Compound mix shows `'None'` or `'nan'`.** Means the `VALID_COMPOUNDS` filter in `src/pipeline/pruning.py` didn't run — usually a stale `__pycache__`. Clear it with `Get-ChildItem -Path . -Filter "__pycache__" -Recurse -Directory | Remove-Item -Recurse -Force` (PowerShell) or `find . -name __pycache__ -type d -exec rm -rf {} +` (bash), then rerun `python -m scripts.run_clean`.

**Sklearn `UserWarning` flood from joblib.** Cosmetic, not an error — sklearn nudging itself about its own internal parallelization. Already suppressed at the top of `scripts/run_cliff.py`. If it returns, set `$env:PYTHONWARNINGS="ignore::UserWarning"` (PowerShell) before running.

**`IntCastingNaNError` during cliff projection.** A seed lap had NaN in a critical feature. The projector skips these stints with a counter — check `logs/cliff.log` for "skipped K stints with NaN seed-lap features." If K is large, investigate which feature is NaN-prone.

**Out-of-memory on the combine step.** Unlikely with 6 seasons (~150k rows), but if it happens, edit `ingest_all()` in `src/pipeline/ingest.py` to write the combined parquet incrementally using `pyarrow.parquet.ParquetWriter`.

---

## Tech stack

- **Data engine:** FastF1 (telemetry, timing, weather, race control)
- **Storage:** Parquet via pyarrow (preserves dtypes; faster than CSV)
- **ML:** scikit-learn `RandomForestRegressor`
- **Feature pipeline:** pandas
- **Plotting:** matplotlib
- **Coming in Stage 3:** Gemini 3 Flash, Streamlit