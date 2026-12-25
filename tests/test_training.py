"""Stage 2: feature engineering, race-level split, training and evaluation."""
from __future__ import annotations

import pytest

from src.models.evaluate import evaluate_all
from src.models.train import TRAINABLE_COMPOUNDS


def test_target_is_lap_time_minus_baseline(trained):
    df = trained.featured
    group = df[
        (df["Year"] == 2023) & (df["RoundNumber"] == 1)
        & (df["Driver"] == "DRV0") & (df["Compound"] == df["Compound"].iloc[0])
    ]
    expected = group["LapTime"].nsmallest(3).median()
    assert group["DriverBaseline"].unique() == pytest.approx([expected])
    assert (group["LapTime"] - expected).tolist() == pytest.approx(
        group["DegradationDelta"].tolist()
    )


def test_stint_lap_counter_restarts_each_stint(trained):
    stints = trained.featured.groupby(["Year", "RoundNumber", "Driver", "Stint"])
    assert (stints["StintLapsSoFar"].min() == 0).all()
    assert (stints["StintLapsSoFar"].max() == stints.size() - 1).all()


def test_no_race_is_in_both_train_and_test(trained):
    def races(meta):
        return set(zip(meta["Year"], meta["RoundNumber"]))

    train, test = races(trained.meta_train), races(trained.meta_test)
    assert train and test
    assert train.isdisjoint(test)


def test_every_test_circuit_was_seen_in_training(trained):
    assert set(trained.meta_test["EventName"]) <= set(trained.meta_train["EventName"])


def test_one_model_is_saved_per_compound(trained):
    assert [r["compound"] for r in trained.results] == list(TRAINABLE_COMPOUNDS)
    assert set(trained.models) == set(trained.encoders) == set(TRAINABLE_COMPOUNDS)
    for compound in TRAINABLE_COMPOUNDS:
        assert (trained.models_dir / compound / "metadata.json").exists()


def test_models_learn_the_planted_degradation(trained):
    # Lap noise is N(0, 0.3s), so a working model lands well under 0.5s MAE.
    for result in trained.results:
        assert 0 <= result["test_mae_seconds"] < 0.5


def test_evaluation_writes_every_breakdown(trained, tmp_path):
    result = evaluate_all(
        trained.X_test, trained.y_test, trained.meta_test, trained.models_dir, tmp_path,
    )
    assert result["n_predictions"] == len(trained.X_test)
    for name in ("overall", "by_circuit", "by_stint", "by_life"):
        assert (tmp_path / f"eval_{name}.csv").exists()
