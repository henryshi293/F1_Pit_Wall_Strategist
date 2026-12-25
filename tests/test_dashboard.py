"""Stage 3: the Streamlit dashboard renders and answers with the mock LLM."""
from __future__ import annotations

from pathlib import Path

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

import config.settings

APP = Path(__file__).resolve().parent.parent / "dashboard" / "app.py"


@pytest.fixture
def app(trained_with_cliffs, tmp_path, monkeypatch):
    # The app reads <data>/processed/clean_laps.parquet and <data>/models.
    processed = tmp_path / "processed"
    processed.mkdir()
    trained_with_cliffs.laps.to_parquet(processed / "clean_laps.parquet")
    (tmp_path / "models").symlink_to(trained_with_cliffs.models_dir)
    monkeypatch.setattr(config.settings, "PROCESSED_DIR", processed)
    st.cache_resource.clear()
    yield AppTest.from_file(str(APP), default_timeout=60).run()
    st.cache_resource.clear()


def test_dashboard_renders(app):
    assert not app.exception
    assert [m.label for m in app.metric][:4] == ["Driver", "Compound", "Lap time", "Cliff"]


def test_ask_engineer_falls_back_to_mock_without_a_key(app):
    button = next(b for b in app.button if "Ask Engineer" in b.label)
    button.click().run()
    assert not app.exception
    assert any("using mock advice" in m.value for m in app.markdown)
