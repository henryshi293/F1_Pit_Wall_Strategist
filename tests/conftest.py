"""Shared fixtures. Tiny models are trained once per session on synthetic laps."""
from __future__ import annotations

from types import SimpleNamespace

import matplotlib

matplotlib.use("Agg")  # no display on CI runners

import pytest

from src.engineer.engineer import load_models_and_encoders
from src.models.features import build_xy, engineer_features
from src.models.split import race_level_split
from src.models.train import train_all_compounds
from tests.synthetic import build_synthetic_clean, build_synthetic_clean_with_cliffs


@pytest.fixture(autouse=True)
def no_gemini_key(monkeypatch):
    """Guarantee that no test can reach the real Gemini API."""
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)


def _train(laps, models_dir):
    featured = engineer_features(laps)
    X, y, meta = build_xy(featured)
    X_tr, X_te, y_tr, y_te, m_tr, m_te = race_level_split(
        X, y, meta, test_fraction=0.20, seed=42,
    )
    results = train_all_compounds(X_tr, y_tr, m_tr, X_te, y_te, m_te, models_dir)
    models, encoders = load_models_and_encoders(models_dir)
    return SimpleNamespace(
        laps=laps, featured=featured, X_test=X_te, y_test=y_te,
        meta_train=m_tr, meta_test=m_te, results=results,
        models_dir=models_dir, models=models, encoders=encoders,
    )


@pytest.fixture(scope="session")
def trained(tmp_path_factory):
    """Models trained on smoothly degrading stints."""
    return _train(build_synthetic_clean(), tmp_path_factory.mktemp("smooth") / "models")


@pytest.fixture(scope="session")
def trained_with_cliffs(tmp_path_factory):
    """Models trained on stints whose pace falls off at tyre life 19."""
    return _train(
        build_synthetic_clean_with_cliffs(),
        tmp_path_factory.mktemp("cliffs") / "models",
    )
