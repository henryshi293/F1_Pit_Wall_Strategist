"""Stage 3: the Streamlit dashboard renders and answers with the mock LLM."""
from __future__ import annotations

import time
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
    laps = trained_with_cliffs.laps
    # DRV0 has a pruned lap 48, and DRV1 retires after lap 40.
    missing = (laps["Driver"] == "DRV0") & (laps["LapNumber"] == 48)
    retired = (laps["Driver"] == "DRV1") & (laps["LapNumber"] > 40)
    laps[~(missing | retired)].to_parquet(processed / "clean_laps.parquet")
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


def test_play_advances_to_the_end_and_skips_pruned_laps(app, monkeypatch):
    shown = []
    real_sleep = time.sleep

    def record_lap(seconds):
        # The app sleeps once per lap, for the default speed of 1.5s. Streamlit's
        # test runner also sleeps, for other durations, on its own thread.
        if seconds == 1.5:
            shown.append(st.session_state["lap_slider"])
        else:
            real_sleep(seconds)

    monkeypatch.setattr(time, "sleep", record_lap)
    app.sidebar.slider(key="lap_slider").set_value(46).run()
    next(b for b in app.button if "Play" in b.label).click().run()

    assert not app.exception
    assert shown == [46, 47, 49]  # lap 48 is missing from the data
    assert app.sidebar.slider(key="lap_slider").value == 50
    assert not app.session_state["playing"]


def test_lap_stays_in_range_when_the_race_is_shorter(app):
    app.sidebar.slider(key="lap_slider").set_value(50).run()
    app.sidebar.selectbox[2].select("DRV1").run()
    assert not app.exception
    assert app.sidebar.slider(key="lap_slider").value == 40
