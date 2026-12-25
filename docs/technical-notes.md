# Technical notes

Design decisions, options and limitations for each stage. For an overview and setup, start with the [README](../README.md).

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
pytest tests/test_training.py                # synthetic data, a few seconds
python -m scripts.run_train                  # ~2-5 minutes
```

Three Random Forest regressors, one each for SOFT / MEDIUM / HARD. INTERMEDIATE and WET are excluded (insufficient data; wet pace is dominated by rain conditions, not tire wear).

**The target is `DegradationDelta`, not raw `LapTime`.**
This was the architectural decision that made the project work. Raw lap time is dominated by car pace (Williams 2020 vs Red Bull 2024 differs by ~5s), circuit (Monaco 75s vs Spa 106s), and era (the 2022 ground-effect change). Even with one-hot Driver/Team/Circuit features, the model can't reliably extrapolate to test races.

```
DegradationDelta = LapTime − DriverBaseline
```

where `DriverBaseline` is the median of the 3 fastest clean laps for each `(Year, RoundNumber, Driver, Compound)` group. Predicting raw lap time gave a test MAE of about 5s; the delta target gives 0.81s. The two are not directly comparable, because the baseline already removes most of the variance. The fair comparison is against always predicting the training median delta, which scores 0.80s (see the README's results and `scripts/compare_baseline.py`).

**Train/test split: race-level, stratified by circuit.** A naive race-level split puts entire circuits in test by random chance. Stratifying by `EventName` guarantees every circuit appears in both train and test. Without this fix, per-circuit MAE varied 10× (1.4s–18s); with it, the spread is 2× for circuits with adequate sample size.

**Outputs** (one directory per compound under `data/models/`):
- `model.joblib`, `encoders.joblib`, `feature_names.json`, `metadata.json`, `feature_importances.csv`

Evaluation outputs go to `data/processed/evaluations/` (per-circuit, per-stint, per-tyre-life MAE breakdowns).

### Step 2: Cliff classifier

```bash
pytest tests/test_cliff.py                   # synthetic data, ~10 sec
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

- **The models do not yet beat simple baselines on typical laps.** On held-out races the Random Forest's MAE matches a constant prediction. It is better on RMSE, so it helps mainly on unusually slow laps.
- **Cliff projection matches "always guess the next lap".** The hit rate is 31% on held-out races (34% over all stints, most of which were in training). In over half of the scored stints the first 0.5s jump had already happened by the seed lap, so the cliff definition itself needs work.
- **The baseline uses the whole race.** `DriverBaseline` is the median of the driver's 3 fastest laps on that compound, including laps after the one being predicted. A live version would need a baseline built only from past laps.
- **Street-circuit underperformance.** Monaco / Singapore / Saudi MAE is ~2× higher than permanent tracks.
- **Train/test gap is moderate.** Train MAE is ~0.6× test MAE — some overfit but not pathological.

---

## Stage 3 — Race Engineer

### Step 1: CLI race engineer (Gemini-powered)

```bash
# Automated tests with a mock LLM (no API call)
pytest tests/test_engineer.py

# Mock query (loads real data, uses canned LLM response)
python -m scripts.run_engineer --year 2024 --round 1 --driver VER --lap 30 --mock

# Real Gemini query
python -m scripts.run_engineer --year 2024 --round 1 --driver VER --lap 30
```

For each `(year, round, driver, lap)` query, the engineer:

1. **Extracts stint state** — compound, tyre life, current lap time, driver baseline, weather.
2. **Computes race context** — pace trend (last 3 laps), approximate field rank, track-temp trend, historical typical stint length for this compound on this circuit.
3. **Projects the cliff** using the trained model + engineer-tuned thresholds.
4. **Builds a structured prompt** containing all of the above and sends it to Gemini 2.5 Flash with a strict system prompt that enforces F1-engineer style.
5. **Returns 3-5 tactical bullets** in clipped radio voice ("Box this lap, box this lap").

The system prompt is intentionally tight: action-focused output, hyphen bullets only, never invent numbers, distinguish the three cliff regimes (no cliff / future cliff / already past).

**Lap times are formatted as M:SS.mmm** (`1:35.771`) per F1 convention, both in the CLI display and inside the Gemini prompt. Deltas (degradation, gaps) stay in raw seconds (`+0.567s`).

**Useful flags:**
- `--mock` swaps in a `MockLLMClient` for offline testing
- `--show-prompt` prints the full data block sent to Gemini
- `--use-calibrated-thresholds` opts into Stage 2's calibrated values (default uses engineer-tuned)
- `--list-drivers` and `--list-laps` help discover what's available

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
- **Free-tier API limits.** Gemini Flash free tier is 5 RPM / 20 RPD. The test harness paces calls to fit; the dashboard recommends billing-enabled tier 1 for unrestricted use.

### Step 2: Streamlit dashboard

```bash
streamlit run dashboard/app.py
```

Opens an interactive web app at `http://localhost:8501` where you can browse all 130 races by year/round/driver, scrub through laps with a slider, and ask the engineer for advice on demand.

**Layout:**

```
┌─────────────────────────────────────────────────────────────┐
│  Sidebar (controls)         │  Main panel                   │
│  - Year/Race/Driver         │  - 4 metric cards             │
│  - Lap slider               │    (Driver/Compound/Lap/Cliff)│
│  - ▶ Play / ⏸ Pause         │  - Stint pace chart           │
│  - Speed selector           │    (actual / projected /      │
│  - Session Gemini counter   │     baseline / cliff overlay) │
│                             │  - 🏁 Ask Engineer button     │
│                             │  - 3 debug expanders          │
└─────────────────────────────────────────────────────────────┘
```

**Two interaction modes:**

- **Replay mode (default)**: drag the lap slider; the metric cards, chart, and cliff projection update instantly. The engineer panel does NOT auto-update — click "🏁 Ask Engineer" to fire a single Gemini call for the current lap. This keeps API spend predictable.
- **Live-sim mode**: hit ▶ Play and the slider auto-advances to the next clean lap every 0.5–3.0 seconds, skipping pruned laps such as pit stops. The model and chart update on every lap (free); the engineer panel still requires a manual click. Auto-pauses at end of race.

**Cost-conscious design.** Even with billing enabled, every Gemini call costs real money. The dashboard:
- Caches data and models once on app start (`@st.cache_resource`) — first launch ~5s, subsequent interactions instant
- Calls Gemini ONLY when the user clicks "Ask Engineer" — never on slider moves, never during live-sim auto-advance
- Disables the Ask Engineer button when advice is already loaded for the current lap (prevents double-clicks)
- Tracks session API call count in the sidebar
- Falls back gracefully to a `MockLLMClient` if `GOOGLE_API_KEY` isn't set, so the UI works for development/screenshots without burning credits

**Three debug expanders** below the advice (hidden by default):
1. **Show prompt sent to Gemini** — the full data block, useful for debugging weird outputs
2. **Raw model output** — the cliff projection table with predicted future laps
3. **Race context** — computed pace trends, rank, weather trends

**Custom CSS** trims the metric value font to 1.6rem and rebalances the column widths so longer labels like "ALREADY CROSSED" don't get truncated.

**Recommended first run:** Year=2024 → Miami (R06) → Driver RUS → lap 20. The cliff card should read "Lap 48" and the chart should show the projected pace jumping at that lap. For a worn-out tyre, try Monaco (R08) → LEC → lap 45, which reads "ALREADY CROSSED".

---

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

**Saved models fail to load (`Tree.__cinit__` TypeError).** Models pickled with one scikit-learn version may not load in another. Rerun `python -m scripts.run_train`.

**`RateLimitExceededError` from FastF1.** API throttle (500/hour). Wait 60 minutes, rerun `python -m scripts.run_ingest` — only the missing races retry.

**A 2025 race fails to load.** Not every GP is on the schedule yet at ingest time. `SKIP_ON_ERROR=True` in `config/settings.py` makes the pipeline continue past failed sessions.

**Compound mix shows `'None'` or `'nan'`.** Stale `__pycache__`. Clear with `Get-ChildItem -Path . -Filter "__pycache__" -Recurse -Directory | Remove-Item -Recurse -Force` (PowerShell), then rerun `python -m scripts.run_clean`.

**Sklearn `UserWarning` flood from joblib.** Cosmetic. Already suppressed at the top of `scripts/run_cliff.py` and `scripts/run_engineer.py`. If it returns, run with `$env:PYTHONWARNINGS="ignore::UserWarning"`.

**Gemini response truncated mid-sentence.** Token budget too low. Verify `max_output_tokens=1500` and `thinking_budget=0` in `src/engineer/gemini_client.py`.

**`GOOGLE_API_KEY env var not set`.** Get a key at https://aistudio.google.com/apikey. Set with `$env:GOOGLE_API_KEY="..."` (PowerShell) or `export GOOGLE_API_KEY="..."` (bash). Or pass `--mock` to skip the API entirely.

**Streamlit `select_slider` "is not in iterable" error.** Default value not in options list. Make sure the `value` arg matches one of the listed `options`.

**Dashboard cliff card text truncated.** The CSS injection at the top of `dashboard/app.py` should prevent this; if you see it, verify the `[data-testid="stMetricValue"]` block is still present.

**Streamlit live-sim seems to hang.** Streamlit's reruns interleave with `time.sleep`; if you click "Ask Engineer" while Play is active, behavior can be inconsistent. Pause first, then click.

---

## Roadmap (post-v1)

Areas where v1 has known limitations and a v2 could improve:

- **Telemetry features** for the regression model: brake balance, throttle aggression, sector dispersion. Likely the biggest unlock for cliff hit rate.
- **Wet/inter compound model** for handling rain races as a separate domain.
- **Gap-to-car-ahead** as a feature — would let the engineer give traffic-aware advice ("undercut threat from behind").
- **Real-time data ingestion** rather than historical replay — would require a paid F1 timing data source.
- **Strategy optimization** beyond cliff prediction: full race simulator with monte-carlo pit-window optimization.
