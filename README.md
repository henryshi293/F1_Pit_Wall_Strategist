# F1 Pit Wall Strategist

[![tests](https://github.com/henryshi293/F1_Pit_Wall_Strategist/actions/workflows/tests.yml/badge.svg?branch=master)](https://github.com/henryshi293/F1_Pit_Wall_Strategist/actions/workflows/tests.yml)

Predicts Formula 1 tyre degradation from six seasons of race data, and turns the prediction into pit-stop advice through a Gemini-powered race engineer and a Streamlit dashboard.

![Dashboard showing George Russell's stint at the 2024 Miami Grand Prix, with the projected tyre cliff at lap 48](docs/images/dashboard.png)

## Results

**0.81s mean absolute error** on 23,792 laps from 28 held-out races. The dataset is 119,039 clean laps from 130 races (2020–2025).

| Held-out races | MAE | RMSE | R² |
|---|---|---|---|
| Random Forest | 0.81s | 1.50s | 0.05 |
| Baseline: always predict the training median | 0.80s | 1.60s | −0.08 |

By compound, the model's MAE is 0.73s on hard, 0.85s on medium and 1.06s on soft tyres.

The baseline row matters: on a typical lap the model is no better than a constant guess, and its gain is on unusually slow laps, which RMSE weights more. The same is true of tyre-cliff projection, which lands within ±2 laps 31% of the time, the same as always guessing the next lap. Beating these baselines is the next goal. `python -m scripts.compare_baseline` reproduces the numbers.

## What it does

1. **Collects** lap, tyre and weather data for every race with [FastF1](https://github.com/theOehrly/Fast-F1).
2. **Cleans** it, dropping pit laps, first laps and anything under a yellow flag, safety car or red flag. About 143k raw laps become 119k.
3. **Models** degradation with one Random Forest per compound. The target is seconds lost against the driver's own pace in that race, so the model learns tyre wear and not car speed.
4. **Projects** the lap where the tyre "falls off the cliff".
5. **Advises**: Gemini 2.5 Flash gets the stint, the projection and the race context, and answers in short radio-style calls.

For Charles Leclerc on lap 45 at Monaco in 2024, on 44-lap-old hard tyres:

```
- Tyres are gone, degradation is significant at +2.994s.
- Pace is declining rapidly, we should have boxed laps ago.
- Box this lap, box this lap. Prepare for a pit stop.
```

## Design choices

- **Whole races are held out.** Splitting by lap would put lap 12 in training and lap 13 of the same stint in the test set. The split is also stratified by event, so every tested event appears in training.
- **The LLM does not predict.** It only explains numbers the pipeline computed, and it runs behind a small interface with a mock version for tests and offline use.
- **API calls are manual.** The dashboard calls Gemini only when you press the button.

## Run it

Needs Python 3.10 or newer.

```bash
git clone https://github.com/henryshi293/F1_Pit_Wall_Strategist.git
cd F1_Pit_Wall_Strategist
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

The data and models are not in the repository, so build them once:

```bash
python -m scripts.run_ingest     # downloads all races; can take a few hours, resumable
python -m scripts.run_clean
python -m scripts.run_train
python -m scripts.run_cliff
```

FastF1 limits requests per hour. If the download stops on a rate limit, wait an hour and run it again. For a smaller first try, use `--years 2024 2025`.

Then start the dashboard, or ask about one lap from the command line:

```bash
streamlit run dashboard/app.py
python -m scripts.run_engineer --year 2024 --round 8 --driver LEC --lap 45
```

For real advice, set `GOOGLE_API_KEY` to a [Google AI Studio key](https://aistudio.google.com/apikey). Without one, the dashboard uses canned advice, and the command line needs `--mock`.

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

The tests train small models on synthetic laps with known pit stops and tyre cliffs, then check the pipeline from cleaning through to the dashboard. They need no dataset and no API key, and run on every push to `master` and every pull request.

## Project layout

```
config/      paths and seasons
src/
  pipeline/  download, cleaning, fuel correction
  models/    features, split, training, evaluation, cliff projection
  engineer/  stint state, race context, Gemini client
dashboard/   Streamlit app
scripts/     command-line entry points
tests/       pytest suite
docs/        technical notes
```

## Limits

- Wet and drying races are out of scope. A damp lap looks like a worn tyre to the model.
- It replays past races and has no live timing.
- The driver's baseline pace uses the whole race, so a live version would need a different one.

More detail on each stage, the data columns and troubleshooting is in the [technical notes](docs/technical-notes.md).

Built with FastF1, pandas, scikit-learn, Streamlit, Altair and the Gemini API.
