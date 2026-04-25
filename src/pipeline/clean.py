"""
Step 2 orchestration: clean pace baseline.

Reads the combined raw parquet produced by Step 1 (data/raw/all_laps.parquet),
runs it through:

1. Lap-quality tagging (pruning.tag_lap_quality)
2. Pruning to clean laps only
3. Fuel correction (both simple and circuit-aware)

Writes:
- data/processed/clean_laps.parquet      : the model-ready dataset
- data/processed/tagged_laps.parquet     : everything + flags, for audit
- data/processed/pruning_summary.csv     : per-race + overall counts
- data/processed/diagnostics/*.png       : before/after plots

The tagged file is kept because when Month 2's model behaves weirdly,
the first question is 'what did we throw away?' — and that question
is cheap to answer only if we saved the decision layer.
"""
from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from config.settings import RAW_DIR, PROCESSED_DIR
from src.pipeline.pruning import tag_lap_quality, summarize_pruning
from src.pipeline.fuel import add_fuel_corrections
from src.pipeline.diagnostics import (
    plot_pace_before_after,
    plot_fuel_correction_effect,
)

logger = logging.getLogger(__name__)

DIAGNOSTICS_DIR = PROCESSED_DIR / "diagnostics"
DIAGNOSTICS_DIR.mkdir(parents=True, exist_ok=True)


def _per_race_summary(tagged: pd.DataFrame) -> pd.DataFrame:
    """One row per race: totals and drop reasons."""
    group = tagged.groupby(["Year", "RoundNumber", "EventName"], dropna=False)
    rows = group.agg(
        total_laps=("LapNumber", "size"),
        in_laps=("IsInLap", "sum"),
        out_laps=("IsOutLap", "sum"),
        first_laps=("IsFirstLap", "sum"),
        bad_status=("HasBadStatus", "sum"),
        invalid_time=("HasValidLapTime", lambda s: (~s).sum()),
        invalid_compound=("HasValidCompound", lambda s: (~s).sum()),
        clean_laps=("IsCleanLap", "sum"),
    ).reset_index()
    rows["retention_pct"] = 100.0 * rows["clean_laps"] / rows["total_laps"]
    return rows.sort_values(["Year", "RoundNumber"]).reset_index(drop=True)


def run_cleaning(raw_parquet: Path | None = None) -> dict:
    """
    Full Step 2 pipeline.

    Returns a dict of output paths for the caller to log / display.
    """
    raw_path = raw_parquet or (RAW_DIR / "all_laps.parquet")
    if not raw_path.exists():
        raise FileNotFoundError(
            f"Expected Step 1 output at {raw_path}. Run `python -m scripts.run_ingest` first."
        )

    logger.info("Loading raw laps from %s", raw_path)
    raw = pd.read_parquet(raw_path)
    logger.info("Loaded %d raw laps across %d races",
                len(raw), raw.groupby(["Year", "RoundNumber"]).ngroups)

    # 1. Tag every lap with quality flags (no filtering yet).
    tagged = tag_lap_quality(raw)
    tagged_path = PROCESSED_DIR / "tagged_laps.parquet"
    tagged.to_parquet(tagged_path, index=False)
    logger.info("Wrote %s (%d laps, with flags)", tagged_path, len(tagged))

    # 2. Filter to clean laps and apply fuel corrections.
    clean = tagged[tagged["IsCleanLap"]].copy()
    clean = add_fuel_corrections(clean)
    clean_path = PROCESSED_DIR / "clean_laps.parquet"
    clean.to_parquet(clean_path, index=False)
    logger.info("Wrote %s (%d clean laps)", clean_path, len(clean))

    # 3. Summaries.
    overall = summarize_pruning(tagged)
    overall_path = PROCESSED_DIR / "pruning_summary_overall.csv"
    overall.to_csv(overall_path, index=False)

    per_race = _per_race_summary(tagged)
    per_race_path = PROCESSED_DIR / "pruning_summary_per_race.csv"
    per_race.to_csv(per_race_path, index=False)

    # 4. Diagnostic plots.
    plot_a = plot_pace_before_after(
        tagged, DIAGNOSTICS_DIR / "pace_before_after.png"
    )
    plot_b = plot_fuel_correction_effect(
        clean, DIAGNOSTICS_DIR / "fuel_correction_effect.png"
    )

    return {
        "clean_parquet": clean_path,
        "tagged_parquet": tagged_path,
        "overall_summary": overall_path,
        "per_race_summary": per_race_path,
        "pace_plot": plot_a,
        "fuel_plot": plot_b,
        "n_raw": len(raw),
        "n_clean": len(clean),
    }