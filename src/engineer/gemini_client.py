"""
Gemini client + prompt construction.

We define a small abstract `LLMClient` interface and two concrete
implementations:

  - `GeminiClient`     : real API, requires GOOGLE_API_KEY env var
  - `MockLLMClient`    : returns canned responses, used by smoke tests
                         and offline development

The prompt template is centralized here so it's easy to iterate on
without touching the rest of the engineer pipeline. Prompt engineering
is half the work of an LLM-backed feature; isolating it makes that
work tractable.
"""
from __future__ import annotations

import logging
import os
import textwrap
from abc import ABC, abstractmethod
from typing import Protocol

from src.engineer.formatting import format_laptime

logger = logging.getLogger(__name__)

# Default Gemini model. The roadmap mentioned "Gemini 3 Flash" but that
# was deprecated in March 2026; gemini-2.5-flash is the current free-tier
# option with comparable performance. Easy to swap if needs change.
DEFAULT_GEMINI_MODEL = "gemini-2.5-flash"


# --- The system prompt: who Gemini is, how to behave -----------------
SYSTEM_PROMPT = textwrap.dedent("""\
    You are an experienced Formula 1 race engineer talking to your driver
    over team radio. Your job: take the telemetry and degradation data
    given to you and translate it into 3 to 5 short, tactical bullet
    points the driver can act on immediately.

    Hard rules:
    - Output exactly 3 to 5 bullet points, each one line, action-focused.
    - Each bullet starts with "- " (a hyphen and a space). Do NOT use
      asterisks, numbers, or any other bullet style.
    - Use the clipped, urgent style of a real race engineer ("Box this
      lap", "Push for two more laps", "Save the rears").
    - Never invent numbers. If you cite a number, it must come from the
      data block.
    - When the cliff projection says "no cliff in horizon", DO NOT claim
      the tire is about to fall off. Frame the advice as continuing the
      stint.
    - When the cliff projection says "already crossed", the cliff is in
      the PAST, not the future. Treat the tire as already dead — the
      driver has been losing pace and needs to box. Don't say "cliff in
      N laps"; say something like "tire is gone" or "we should have
      boxed laps ago".
    - When a future cliff is projected, recommend a pit window AROUND
      the projected cliff lap, not necessarily ON the cliff lap.
      The confidence window is wide (~±4 laps); don't claim the cliff
      lap is exact.
    - Be terse. No preamble, no sign-off, no "Hope this helps".
    - When the user is asking about a 2024 or 2025 event, treat it as a
      historical event, not a live race. Use past tense for what
      happened, present tense for the recommendation.
""").strip()


# --- The user-prompt builder -----------------------------------------
def build_user_prompt(
    stint_state,           # StintState
    race_context,          # RaceContext
    cliff_projection,      # CliffProjection
) -> str:
    """
    Build the data-rich user prompt that Gemini sees.

    We give Gemini the *numbers* in a clearly-labelled block, then ask
    for advice. This is the "RAG" the roadmap mentions — we're feeding
    Gemini retrieved context (from our model + featured data) instead
    of relying on its general F1 knowledge.
    """
    # Frame the cliff section to clearly distinguish three regimes:
    #   1. Already past the cliff       -> tire is dead, urgent box
    #   2. Future cliff projected       -> plan a pit window
    #   3. No cliff in horizon          -> stint is healthy, push
    if cliff_projection.already_at_cliff:
        cliff_section = (
            f"  - CLIFF: already crossed. Tire is in the degraded regime NOW.\n"
            f"  - Current degradation ({cliff_projection.seed_lap_delta:+.3f}s) is "
            f"past the {cliff_projection.abs_delta_threshold:.1f}s cliff threshold "
            f"for {stint_state.compound}.\n"
            f"  - Pace will continue to decline if we stay out."
        )
    elif cliff_projection.projected_cliff_lap is not None:
        cliff_section = (
            f"  - Projected cliff: lap {cliff_projection.projected_cliff_lap} "
            f"({cliff_projection.laps_to_cliff} laps from now)\n"
            f"  - Confidence window: laps {cliff_projection.confidence_window[0]}–"
            f"{cliff_projection.confidence_window[1]}\n"
            f"  - Cliff threshold for {stint_state.compound}: "
            f"{cliff_projection.abs_delta_threshold:.1f}s past baseline"
        )
    else:
        cliff_section = (
            f"  - Projected cliff: NONE within next {cliff_projection.horizon_laps} laps\n"
            f"  - Tire is degrading normally, no acute fall-off forecast"
        )

    rank_str = (
        f"~P{race_context.rank_at_lap} of {race_context.drivers_in_race}"
        if race_context.rank_at_lap else "unknown"
    )
    avg_stint_str = (
        f"{race_context.avg_stint_length_compound_circuit:.0f} laps"
        if race_context.avg_stint_length_compound_circuit else "n/a"
    )

    # Lap times are shown in F1's standard M:SS.mmm format. Deltas
    # (degradation, pace trend) stay in seconds — they're small numbers
    # and the M:SS format would be misleading for sub-1s values.
    last_n_str = ", ".join(
        format_laptime(t) for t in stint_state_safe_last_3(stint_state, race_context)
    )

    prompt = textwrap.dedent(f"""\
        STINT STATE
          - Race: {stint_state.event_name} ({stint_state.year}, R{stint_state.round_number:02d})
          - Driver: {stint_state.driver} ({stint_state.team})
          - Current lap: {stint_state.current_lap}
          - Compound: {stint_state.compound}
          - Tyre life: {stint_state.tyre_life} laps
          - Stint #: {stint_state.stint}
          - Latest lap time: {format_laptime(stint_state.current_lap_time)}
          - Driver baseline (this race, this compound): {format_laptime(stint_state.driver_baseline)}
          - Current degradation delta: {format_laptime(stint_state.degradation_delta, signed=True)}

        CLIFF PROJECTION
        {cliff_section}

        RACE CONTEXT
          - Pace trend (last 3 laps): {race_context.pace_trend_3_laps} ({race_context.pace_trend_value:+.3f}s/lap)
          - Recent lap times: {last_n_str}
          - Field median lap time at this lap: {format_laptime(race_context.field_median_laptime_at_lap)}
          - Approximate rank: {rank_str}
          - Track temp trend (last 5 laps): {race_context.track_temp_trend_5_laps} ({race_context.track_temp_change_value:+.1f}°C)
          - Current track temp: {stint_state.track_temp:.1f}°C
          - Typical {stint_state.compound} stint at this circuit: {avg_stint_str}

        TASK
        Give the driver 3-5 tactical bullets covering:
        1. Whether to push, manage tires, or prepare for a stop.
        2. If pitting: target window in laps (use the cliff projection if available).
        3. Tire management points (track temp, wear pattern) if relevant.
        4. Anything notable about position or pace trend the driver should know.
    """).strip()
    return prompt


def stint_state_safe_last_3(stint_state, race_context) -> list[float]:
    """Return up to 3 most recent lap times for printing in the prompt."""
    if race_context.last_n_laptimes:
        return race_context.last_n_laptimes
    return [stint_state.current_lap_time]


# --- LLM Client interface --------------------------------------------
class LLMClient(Protocol):
    """A minimal interface — anything that can take a prompt and return text."""
    def generate(self, system: str, user: str) -> str: ...


class MockLLMClient:
    """
    Returns a canned response. Used in smoke tests and when no API
    key is configured.
    """
    def __init__(self, canned_response: str | None = None):
        self.canned = canned_response or (
            "- Tires showing normal wear, push for now\n"
            "- Box window: laps 28-32 if cliff materializes\n"
            "- Track temp stable, no thermal concerns\n"
            "- Hold position, undercut threat from behind is minimal"
        )
        self.last_user_prompt: str | None = None
        self.last_system_prompt: str | None = None

    def generate(self, system: str, user: str) -> str:
        self.last_system_prompt = system
        self.last_user_prompt = user
        return self.canned


class GeminiClient:
    """Real Gemini API client. Lazily imports the SDK so the rest of the engineer
    module can be tested without `google-genai` installed."""

    def __init__(self, model: str = DEFAULT_GEMINI_MODEL):
        # Lazy import: only required if we actually call the API.
        try:
            from google import genai
            from google.genai import types
        except ImportError as exc:
            raise RuntimeError(
                "google-genai SDK not installed. Run "
                "`pip install google-genai` and try again."
            ) from exc

        api_key = os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY")
        if not api_key:
            raise RuntimeError(
                "GOOGLE_API_KEY (or GEMINI_API_KEY) env var not set. "
                "Get a free key from https://aistudio.google.com/apikey."
            )
        # Per current SDK: Client() picks up the env var automatically,
        # but passing it explicitly is also fine and more legible.
        self._client = genai.Client(api_key=api_key)
        self._types = types
        self.model = model

    def generate(self, system: str, user: str) -> str:
        """Send the prompt to Gemini and return the text response."""
        response = self._client.models.generate_content(
            model=self.model,
            contents=user,
            config=self._types.GenerateContentConfig(
                system_instruction=system,
                # Lower temp = more deterministic, more tactical.
                # Race engineering is not a creative-writing task.
                temperature=0.4,
                # Generous output budget. Gemini 2.5 Flash uses internal
                # "thinking" tokens that count against max_output_tokens
                # BEFORE producing visible text — so a low cap (e.g. 400)
                # can leave the visible response truncated mid-sentence.
                # 1500 tokens leaves plenty of room for thinking + a
                # 5-bullet response.
                max_output_tokens=1500,
                # Disable extended reasoning. Race engineering is a
                # data-translation task, not a reasoning puzzle, and
                # thinking tokens just eat budget. Setting thinking_budget=0
                # keeps responses fast and focused on the visible output.
                thinking_config=self._types.ThinkingConfig(thinking_budget=0),
            ),
        )
        text = response.text or ""
        if not text.strip():
            logger.warning("Gemini returned empty response")
            return "(no response from model)"
        return text.strip()