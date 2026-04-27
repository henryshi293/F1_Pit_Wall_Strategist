"""
Race-engineer orchestrator.

Glues together:
  - StintState extraction        (where is the driver right now)
  - RaceContext computation      (what's happening around them)
  - CliffProjection              (when does the tire fall off)
  - LLM generation               (turn numbers into advice)

Public API: `RaceEngineer.advise(year, round_number, driver, lap_number)`
returns an `Advisory` with all four pieces.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, asdict
from pathlib import Path

import joblib
import pandas as pd

from src.engineer.stint_state import StintState, get_stint_state
from src.engineer.race_context import RaceContext, get_race_context
from src.engineer.projection import CliffProjection, project_cliff
from src.engineer.gemini_client import LLMClient, build_user_prompt, SYSTEM_PROMPT
from src.models.train import TRAINABLE_COMPOUNDS

logger = logging.getLogger(__name__)


@dataclass
class Advisory:
    """The complete output of one race-engineer query."""
    stint_state: StintState
    race_context: RaceContext
    cliff_projection: CliffProjection
    advice_text: str          # the LLM's bullet-point response
    raw_user_prompt: str      # for debugging / dashboard "show prompt" feature


class RaceEngineer:
    """The agentic-pit-wall orchestrator."""

    def __init__(
        self,
        featured_laps: pd.DataFrame,
        models: dict,
        encoders: dict,
        llm: LLMClient,
        abs_delta_thresholds: dict | None = None,
    ):
        self.featured_laps = featured_laps
        self.models = models
        self.encoders = encoders
        self.llm = llm
        self.abs_delta_thresholds = abs_delta_thresholds or {}

    def advise(
        self,
        year: int,
        round_number: int,
        driver: str,
        lap_number: int,
    ) -> Advisory | None:
        """Return an Advisory for the requested situation, or None if no clean lap exists."""
        state = get_stint_state(self.featured_laps, year, round_number, driver, lap_number)
        if state is None:
            logger.warning(
                "No clean lap found for %s R%s %s lap %d",
                year, round_number, driver, lap_number,
            )
            return None

        ctx = get_race_context(self.featured_laps, year, round_number, driver, lap_number)

        proj = project_cliff(
            stint_state=state,
            models=self.models,
            encoders=self.encoders,
            abs_delta_thresholds=self.abs_delta_thresholds,
        )

        user_prompt = build_user_prompt(state, ctx, proj)
        advice_text = self.llm.generate(system=SYSTEM_PROMPT, user=user_prompt)

        return Advisory(
            stint_state=state,
            race_context=ctx,
            cliff_projection=proj,
            advice_text=advice_text,
            raw_user_prompt=user_prompt,
        )


def load_models_and_encoders(models_dir: Path) -> tuple[dict, dict]:
    """Load all trained per-compound models and encoders from disk."""
    models: dict = {}
    encoders: dict = {}
    for compound in TRAINABLE_COMPOUNDS:
        compound_dir = models_dir / compound
        model_path = compound_dir / "model.joblib"
        enc_path = compound_dir / "encoders.joblib"
        if not model_path.exists() or not enc_path.exists():
            logger.warning(
                "Missing model artefacts for %s in %s — skipping that compound",
                compound, compound_dir,
            )
            continue
        models[compound] = joblib.load(model_path)
        encoders[compound] = joblib.load(enc_path)
    return models, encoders


def load_calibrated_thresholds(thresholds_csv: Path) -> dict[str, float]:
    """Load per-compound calibrated thresholds from the cliff eval output."""
    if not thresholds_csv.exists():
        return {}
    df = pd.read_csv(thresholds_csv)
    return dict(zip(df["Compound"], df["AbsDeltaThreshold"]))
