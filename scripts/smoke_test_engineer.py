"""
Synthetic smoke test for the race engineer.

Builds fake clean_laps + trains tiny models + queries the engineer with
a MockLLMClient. Verifies the full pipeline end-to-end without any
Gemini API call.
"""
from __future__ import annotations

# Suppress noisy sklearn warnings
import os
os.environ.setdefault("PYTHONWARNINGS", "ignore::UserWarning")
import warnings
warnings.filterwarnings("ignore", category=UserWarning)

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import joblib


def main() -> int:
    # Reuse the synthetic dataset builder from the cliff smoke test
    from scripts.smoke_test_cliff import build_synthetic_clean_with_cliffs
    from src.models.features import engineer_features, build_xy
    from src.models.split import race_level_split
    from src.models.train import train_all_compounds, TRAINABLE_COMPOUNDS
    from src.engineer.engineer import RaceEngineer
    from src.engineer.gemini_client import MockLLMClient

    print("Building synthetic data + training tiny models...")
    df = build_synthetic_clean_with_cliffs()
    featured = engineer_features(df)

    X, y, meta = build_xy(featured)
    X_tr, X_te, y_tr, y_te, m_tr, m_te = race_level_split(X, y, meta, test_fraction=0.20, seed=42)

    with tempfile.TemporaryDirectory() as tmpdir:
        models_dir = Path(tmpdir) / "models"
        train_all_compounds(X_tr, y_tr, m_tr, X_te, y_te, m_te, models_dir)

        models = {c: joblib.load(models_dir / c / "model.joblib") for c in TRAINABLE_COMPOUNDS}
        encoders = {c: joblib.load(models_dir / c / "encoders.joblib") for c in TRAINABLE_COMPOUNDS}

        # Construct engineer with mock LLM
        mock = MockLLMClient(canned_response=(
            "- Tire showing degradation pattern, push for now\n"
            "- Box window: laps 22-26\n"
            "- Track temp stable\n"
            "- Maintain gap to undercut threat"
        ))
        engineer = RaceEngineer(
            featured_laps=featured,
            models=models,
            encoders=encoders,
            llm=mock,
        )
        print("Engineer ready ✓")

        # Pick an arbitrary stint that exists
        first_row = featured.iloc[0]
        year, rnd, drv = int(first_row["Year"]), int(first_row["RoundNumber"]), str(first_row["Driver"])
        # Find a lap that's in the middle of a stint
        driver_laps = featured[(featured["Year"] == year) & (featured["RoundNumber"] == rnd) & (featured["Driver"] == drv)]
        target_lap = int(driver_laps.iloc[len(driver_laps) // 2]["LapNumber"])

        advisory = engineer.advise(year=year, round_number=rnd, driver=drv, lap_number=target_lap)
        assert advisory is not None, "Engineer should return an advisory for a valid lap"
        assert advisory.advice_text == mock.canned, "Advice should be the mock's canned response"
        assert mock.last_user_prompt is not None, "Mock should have received a prompt"
        assert "STINT STATE" in mock.last_user_prompt, "User prompt should contain stint state header"
        assert "CLIFF PROJECTION" in mock.last_user_prompt, "User prompt should contain cliff section"
        assert "RACE CONTEXT" in mock.last_user_prompt, "User prompt should contain race context"
        print(f"Advisory generated for {drv} lap {target_lap} ✓")

        # Verify state extraction returns a sensible structure
        s = advisory.stint_state
        assert s.driver == drv
        assert s.current_lap == target_lap
        assert s.compound in {"SOFT", "MEDIUM", "HARD"}
        assert s.tyre_life >= 0
        print(f"StintState looks correct: {s.compound}, life={s.tyre_life} ✓")

        # Verify cliff projection runs
        c = advisory.cliff_projection
        assert c.horizon_laps > 0
        # Either a cliff was projected, or the table is non-empty (meaning we DID try)
        assert not c.projection_table.empty
        print(f"CliffProjection: cliff at {c.projected_cliff_lap}, "
              f"laps_to_cliff={c.laps_to_cliff} ✓")

        # Verify race context
        rc = advisory.race_context
        assert rc.pace_trend_3_laps in {"improving", "degrading", "steady"}
        assert rc.track_temp_trend_5_laps in {"rising", "falling", "stable"}
        print(f"RaceContext: pace={rc.pace_trend_3_laps}, temp={rc.track_temp_trend_5_laps} ✓")

        # --- Test 2: query a lap that doesn't exist ---
        out = engineer.advise(year=year, round_number=rnd, driver=drv, lap_number=9999)
        assert out is None, "Should return None for a lap that doesn't exist"
        print("Out-of-range lap returns None ✓")

    print("\nAll engineer smoke tests PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
