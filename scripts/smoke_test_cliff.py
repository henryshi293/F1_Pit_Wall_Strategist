"""
Synthetic smoke test for the cliff classifier.

Builds a fake clean_laps dataset where some stints have an obvious
cliff (lap times jump by 1+ seconds at lap N), trains a tiny model,
and verifies:
  - detect_actual_cliffs finds the planted cliffs
  - project_cliff_for_stint produces a projected lap number
  - evaluate_cliff_predictions runs end to end without error
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd


def build_synthetic_clean_with_cliffs() -> pd.DataFrame:
    """
    Each stint has 25 laps. The first 18 are smooth degradation (~+0.05s/lap).
    Laps 19-25 jump by ~1.0s/lap — a clear cliff at lap 19 of the stint.
    """
    rng = np.random.default_rng(11)
    rows = []
    circuits = ["Sakhir", "Jeddah", "Melbourne", "Suzuka", "Shanghai", "Miami"]
    drivers = [f"DRV{i}" for i in range(8)]
    teams = [f"Team{i // 2}" for i in range(8)]

    for year in (2023, 2024):
        for rnd in range(1, 7):
            circuit = circuits[(rnd - 1) % len(circuits)]
            track_temp = 25.0 + rng.normal(0, 5)
            for d_idx, drv in enumerate(drivers):
                team = teams[d_idx]
                base = 90.0 + rng.normal(0, 1.0)
                for stint in (1, 2):
                    compound = rng.choice(["SOFT", "MEDIUM", "HARD"])
                    cliff_lap_in_stint = 18  # cliff happens at lap 18-19 boundary
                    for lap_in_stint in range(25):
                        tyre_life = lap_in_stint + 1
                        if lap_in_stint < cliff_lap_in_stint:
                            deg = 0.05 * lap_in_stint
                        else:
                            # cliff: 1.0s jump at the boundary, then continued bad
                            deg = 0.05 * cliff_lap_in_stint + 1.0 * (lap_in_stint - cliff_lap_in_stint + 1)
                        lap_time = base + deg + rng.normal(0, 0.10)
                        global_lap = (stint - 1) * 25 + lap_in_stint + 1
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
                            "Humidity": 50.0,
                            "WindSpeed": 5.0,
                            "FuelBurnedKg": global_lap * 1.7,
                        })
    return pd.DataFrame(rows)


def main() -> int:
    from src.models.features import engineer_features, build_xy, NUMERIC_FEATURES, CATEGORICAL_FEATURES
    from src.models.split import race_level_split
    from src.models.train import train_all_compounds, TRAINABLE_COMPOUNDS
    from src.models.cliff import detect_actual_cliffs, project_cliffs_for_all_stints
    from src.models.cliff_eval import evaluate_cliff_predictions, plot_cliff_predictions

    df = build_synthetic_clean_with_cliffs()
    print(f"Built synthetic dataset: {len(df)} laps")

    # Engineer features (need DriverBaseline for both training AND projection)
    featured = engineer_features(df)

    # 1. detect cliffs in synthetic ground truth
    cliffs = detect_actual_cliffs(featured)
    cliff_laps = cliffs["TyreLifeAtCliff"].dropna()
    print(f"Detected actual cliffs: {len(cliff_laps)} stints")
    # We engineered cliffs at lap-in-stint=19 (TyreLife 19), so most should be 19 ± 1.
    if len(cliff_laps) > 0:
        med = float(cliff_laps.median())
        print(f"Median cliff TyreLife: {med}")
        assert 17 <= med <= 21, f"Expected median cliff around tire life 19, got {med}"
    print("Cliff detection ✓")

    # 2. Train models, then project cliffs
    X, y, meta = build_xy(featured)
    X_tr, X_te, y_tr, y_te, m_tr, m_te = race_level_split(X, y, meta, test_fraction=0.20, seed=42)

    with tempfile.TemporaryDirectory() as tmpdir:
        models_dir = Path(tmpdir) / "models"
        train_all_compounds(X_tr, y_tr, m_tr, X_te, y_te, m_te, models_dir)

        import joblib
        models = {c: joblib.load(models_dir / c / "model.joblib") for c in TRAINABLE_COMPOUNDS}
        encoders = {c: joblib.load(models_dir / c / "encoders.joblib") for c in TRAINABLE_COMPOUNDS}

        # Project cliffs from seed lap 5
        projected = project_cliffs_for_all_stints(
            test_predictions=None,
            clean_laps=featured,
            models=models,
            encoders=encoders,
            seed_lap_position=5,
        )
        n_projected = projected["ProjectedCliffLap"].notna().sum()
        print(f"Projected cliffs: {n_projected} / {len(projected)} stints")
        assert n_projected > 0, "Model should have projected SOME cliffs"
        print("Cliff projection ✓")

        # 3. Evaluate
        result = evaluate_cliff_predictions(cliffs, projected)
        print(f"Hit rate: {100.0 * result['hit_rate']:.1f}%  "
              f"MAE: {result['mae_laps']:.2f} laps  "
              f"({result['n_hits']}/{result['n_scoreable']} hits)")
        # On synthetic data with a clean planted cliff, we expect > 50% hit rate
        assert result["hit_rate"] > 0.50, f"Expected >50% on synthetic data, got {result['hit_rate']}"
        print("Cliff evaluation ✓")

        # 4. Plotting
        plot_path = Path(tmpdir) / "scatter.png"
        out = plot_cliff_predictions(result["scored"], plot_path)
        assert out is not None and plot_path.exists()
        print("Cliff plot ✓")

    print("\nAll cliff-classifier smoke tests PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
