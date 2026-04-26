"""
Synthetic smoke test for the training pipeline.

Builds a fake but realistic clean_laps frame, runs it through:
- Feature engineering
- Race-level split
- Per-compound training
- Evaluation

Asserts the pipeline completes and produces sensible artefacts.
This doesn't validate ML correctness (synthetic data has no real
patterns to learn) — it validates that the plumbing works.
"""
from __future__ import annotations

import sys
import shutil
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd


def build_synthetic_clean() -> pd.DataFrame:
    """
    Build a fake clean_laps.parquet-shaped DataFrame.

    20 races x 10 drivers x ~30 clean laps = 6000 rows. Each lap has
    realistic-ish values; lap times have a planted dependence on
    TyreLife and TrackTemp so the model has SOMETHING to learn.
    """
    rng = np.random.default_rng(7)
    rows = []
    circuits = ["Sakhir", "Jeddah", "Melbourne", "Suzuka", "Shanghai",
                "Miami", "Imola", "Monte Carlo", "Barcelona", "Montreal"]
    drivers = [f"DRV{i}" for i in range(10)]
    teams = [f"Team{i // 2}" for i in range(10)]

    for year in (2023, 2024):
        for rnd in range(1, 11):
            circuit = circuits[(rnd - 1) % len(circuits)]
            track_temp = 25.0 + rng.normal(0, 8)
            for d_idx, drv in enumerate(drivers):
                team = teams[d_idx]
                base_lap_time = 90.0 + rng.normal(0, 1.5)  # circuit/driver baseline
                for stint in (1, 2):
                    compound = rng.choice(["SOFT", "MEDIUM", "HARD"])
                    stint_len = rng.integers(8, 22)
                    for stint_lap in range(stint_len):
                        tyre_life = stint_lap + 1
                        # Realistic-ish: tire degradation grows with life,
                        # plus track-temp effect.
                        deg = 0.05 * tyre_life + 0.01 * (track_temp - 25)
                        lap_time = base_lap_time + deg + rng.normal(0, 0.3)
                        global_lap = (stint - 1) * 20 + stint_lap + 1  # rough lap number
                        rows.append({
                            "Year": year,
                            "RoundNumber": rnd,
                            "EventName": f"{circuit} GP",
                            "Circuit": circuit,
                            "Driver": drv,
                            "Team": team,
                            "Stint": stint,
                            "LapNumber": global_lap,
                            "LapTime": lap_time,
                            "Compound": compound,
                            "TyreLife": tyre_life,
                            "TrackTemp": track_temp,
                            "AirTemp": track_temp - 8,
                            "Humidity": 50.0 + rng.normal(0, 10),
                            "WindSpeed": 5.0 + rng.normal(0, 2),
                            "FuelBurnedKg": global_lap * 1.7,
                        })
    df = pd.DataFrame(rows)
    return df


def main() -> int:
    from src.models.features import engineer_features, build_xy
    from src.models.split import race_level_split
    from src.models.train import train_all_compounds, TRAINABLE_COMPOUNDS
    from src.models.evaluate import evaluate_all

    df = build_synthetic_clean()
    print(f"Built synthetic dataset: {len(df)} laps, "
          f"{df.groupby(['Year','RoundNumber']).ngroups} races")

    featured = engineer_features(df)
    assert "StintLapsSoFar" in featured.columns
    assert "DriverBaseline" in featured.columns
    assert "DegradationDelta" in featured.columns
    print("Engineered features ✓")

    X, y, meta = build_xy(featured)
    assert len(X) == len(y) == len(meta)
    assert "TyreLife" in X.columns
    assert "Circuit" in X.columns
    print(f"X/y/meta built: X={X.shape}, y={y.shape}, meta={meta.shape}")

    X_tr, X_te, y_tr, y_te, m_tr, m_te = race_level_split(
        X, y, meta, test_fraction=0.20, seed=42,
    )
    # Verify no race overlap
    train_races = set(map(tuple, m_tr[["Year", "RoundNumber"]].drop_duplicates().itertuples(index=False)))
    test_races = set(map(tuple, m_te[["Year", "RoundNumber"]].drop_duplicates().itertuples(index=False)))
    assert train_races.isdisjoint(test_races), "Race overlap between train and test!"
    print(f"Race-level split ✓ ({len(train_races)} train / {len(test_races)} test races, no overlap)")

    with tempfile.TemporaryDirectory() as tmpdir:
        models_dir = Path(tmpdir) / "models"
        eval_dir = Path(tmpdir) / "evals"

        results = train_all_compounds(X_tr, y_tr, m_tr, X_te, y_te, m_te, models_dir)
        assert len(results) == len(TRAINABLE_COMPOUNDS)
        for r in results:
            assert (models_dir / r["compound"] / "model.joblib").exists()
            assert (models_dir / r["compound"] / "encoders.joblib").exists()
            assert (models_dir / r["compound"] / "metadata.json").exists()
            assert r["test_mae_seconds"] >= 0  # not nan
            print(f"  {r['compound']}: train MAE={r['train_mae_seconds']:.3f}s  "
                  f"test MAE={r['test_mae_seconds']:.3f}s")
        print("Training ✓")

        eval_result = evaluate_all(X_te, y_te, m_te, models_dir, eval_dir)
        assert eval_result["n_predictions"] > 0
        for name in ("overall", "by_circuit", "by_stint", "by_life"):
            assert (eval_dir / f"eval_{name}.csv").exists()
        print(f"Evaluation ✓ (delta MAE={eval_result['overall_mae_delta']:.4f}s, "
              f"laptime MAE={eval_result['overall_mae_laptime']:.4f}s)")

    print("\nAll training-pipeline smoke tests PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())