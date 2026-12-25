"""Stage 2: tyre-cliff detection, projection and scoring."""
from __future__ import annotations

import pytest

from src.models.cliff import detect_actual_cliffs, project_cliffs_for_all_stints
from src.models.cliff_eval import evaluate_cliff_predictions, plot_cliff_predictions


@pytest.fixture(scope="module")
def actual(trained_with_cliffs):
    return detect_actual_cliffs(trained_with_cliffs.featured)


@pytest.fixture(scope="module")
def scored(trained_with_cliffs, actual):
    projected = project_cliffs_for_all_stints(
        test_predictions=None,
        clean_laps=trained_with_cliffs.featured,
        models=trained_with_cliffs.models,
        encoders=trained_with_cliffs.encoders,
        seed_lap_position=5,
    )
    return evaluate_cliff_predictions(actual, projected)


def test_detects_the_planted_cliff(actual):
    # The synthetic stints fall off at tyre life 19.
    assert actual["TyreLifeAtCliff"].notna().all()
    assert actual["TyreLifeAtCliff"].median() == pytest.approx(19, abs=2)


def test_smooth_degradation_is_not_a_cliff(trained_with_cliffs):
    laps = trained_with_cliffs.featured
    # Noise is 0.1s per lap, so nothing before the drop should reach 0.5s.
    before_cliff = detect_actual_cliffs(laps[laps["TyreLife"] < 19])
    assert before_cliff["ActualCliffLap"].isna().mean() > 0.95


def test_projected_cliffs_match_the_planted_ones(scored):
    assert scored["n_scoreable"] > 0
    assert scored["hit_rate"] > 0.5
    assert scored["mae_laps"] < 2


def test_scatter_plot_is_written(scored, tmp_path):
    path = tmp_path / "scatter.png"
    assert plot_cliff_predictions(scored["scored"], path) is not None
    assert path.exists()
