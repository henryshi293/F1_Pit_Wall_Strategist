"""Stage 3: the race engineer, end to end with a mock LLM."""
from __future__ import annotations

import pytest

from src.engineer.engineer import RaceEngineer
from src.engineer.formatting import format_laptime
from src.engineer.gemini_client import GeminiClient, MockLLMClient

RACE = {"year": 2023, "round_number": 1, "driver": "DRV0"}


@pytest.fixture
def llm():
    return MockLLMClient(canned_response="- Box this lap, box this lap")


@pytest.fixture
def engineer(trained_with_cliffs, llm):
    return RaceEngineer(
        featured_laps=trained_with_cliffs.featured,
        models=trained_with_cliffs.models,
        encoders=trained_with_cliffs.encoders,
        llm=llm,
    )


def test_advice_is_grounded_in_the_model_output(engineer, llm):
    advisory = engineer.advise(**RACE, lap_number=26)

    assert advisory.advice_text == "- Box this lap, box this lap"
    assert advisory.stint_state.driver == "DRV0"
    assert advisory.stint_state.current_lap == 26
    for section in ("STINT STATE", "CLIFF PROJECTION", "RACE CONTEXT"):
        assert section in llm.last_user_prompt
    cliff = advisory.cliff_projection
    assert f"Projected cliff: lap {cliff.projected_cliff_lap}" in llm.last_user_prompt


def test_fresh_tyre_projects_a_future_cliff(engineer):
    # Lap 26 opens stint 2, and the planted cliff comes 18 laps later.
    cliff = engineer.advise(**RACE, lap_number=26).cliff_projection
    assert not cliff.already_at_cliff
    assert cliff.laps_to_cliff == pytest.approx(18, abs=2)


def test_worn_out_tyre_is_reported_as_past_the_cliff(engineer, llm):
    cliff = engineer.advise(**RACE, lap_number=25).cliff_projection
    assert cliff.already_at_cliff
    assert cliff.laps_to_cliff == 0
    assert "already crossed" in llm.last_user_prompt


def test_unknown_lap_returns_none(engineer, llm):
    assert engineer.advise(**RACE, lap_number=9999) is None
    assert llm.last_user_prompt is None


def test_gemini_client_requires_a_key():
    with pytest.raises(RuntimeError, match="GOOGLE_API_KEY"):
        GeminiClient()


@pytest.mark.parametrize("seconds, signed, expected", [
    (95.771, False, "1:35.771"),
    (65.0, False, "1:05.000"),
    (0.567, True, "+0.567s"),
    (-0.234, True, "-0.234s"),
    (None, False, "—"),
    (float("nan"), False, "—"),
])
def test_lap_time_format(seconds, signed, expected):
    assert format_laptime(seconds, signed=signed) == expected
