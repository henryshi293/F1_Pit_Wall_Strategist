"""
Cliff-prediction evaluation.

Headline metric (from the roadmap):
  'Predicting a tire cliff within a ±2 lap window of historical reality.'

For each stint that has BOTH an actual cliff and a projected cliff:
  error = projected_cliff_lap - actual_cliff_lap
  hit   = abs(error) <= 2

Reports:
  - Total hit rate
  - Hit rate per compound
  - Distribution of errors (-N to +N laps)

Diagnostic plot:
  - Scatter of projected vs actual cliff laps
  - Diagonal y=x line; the closer points hug it, the better
  - Color-coded by compound
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

logger = logging.getLogger(__name__)

CLIFF_HIT_WINDOW = 2  # ±2 laps, the roadmap success criterion


def evaluate_cliff_predictions(
    actual_cliffs: pd.DataFrame,
    projected_cliffs: pd.DataFrame,
) -> dict:
    """
    Merge actual and projected on stint key, compute hit rate.

    Returns a dict with:
      'merged'     : per-stint DataFrame of actual vs projected
      'hit_rate'   : fraction of stints where prediction is within ±2 laps
      'per_compound': hit rate per compound
      'mae_laps'   : mean absolute error in lap units
    """
    join_keys = ["Year", "RoundNumber", "Driver", "Stint"]
    merged = actual_cliffs.merge(
        projected_cliffs[join_keys + ["ProjectedCliffLap", "SeedLapNumber"]],
        on=join_keys,
        how="inner",
    )

    # Only stints where BOTH had a cliff are scoreable.
    both_cliffs = merged.dropna(subset=["ActualCliffLap", "ProjectedCliffLap"]).copy()
    both_cliffs["Error"] = both_cliffs["ProjectedCliffLap"] - both_cliffs["ActualCliffLap"]
    both_cliffs["AbsError"] = both_cliffs["Error"].abs()
    both_cliffs["IsHit"] = both_cliffs["AbsError"] <= CLIFF_HIT_WINDOW

    n_actual = int(merged["ActualCliffLap"].notna().sum())
    n_projected = int(merged["ProjectedCliffLap"].notna().sum())
    n_both = len(both_cliffs)
    n_hits = int(both_cliffs["IsHit"].sum())

    hit_rate = float(n_hits) / max(n_both, 1)
    mae_laps = float(both_cliffs["AbsError"].mean()) if n_both > 0 else float("nan")

    per_compound = (
        both_cliffs.groupby("Compound")
        .agg(
            n_stints=("IsHit", "size"),
            n_hits=("IsHit", "sum"),
            mae_laps=("AbsError", "mean"),
        )
        .reset_index()
    )
    per_compound["hit_rate"] = per_compound["n_hits"] / per_compound["n_stints"]

    # Confusion-style breakdown of "did we predict a cliff at all"
    confusion = pd.DataFrame([
        ["actual_yes_projected_yes", n_both],
        ["actual_yes_projected_no",  n_actual - n_both],
        ["actual_no_projected_yes",  n_projected - n_both],
        ["total_stints_in_test",     len(merged)],
    ], columns=["case", "count"])

    logger.info(
        "Cliff predictions: %d hits / %d scoreable stints = %.1f%% hit rate, MAE=%.2f laps",
        n_hits, n_both, 100.0 * hit_rate, mae_laps,
    )

    return {
        "merged": merged,
        "scored": both_cliffs,
        "per_compound": per_compound,
        "confusion": confusion,
        "hit_rate": hit_rate,
        "mae_laps": mae_laps,
        "n_hits": n_hits,
        "n_scoreable": n_both,
    }


def plot_cliff_predictions(scored: pd.DataFrame, output_path: Path) -> Path | None:
    """
    Scatter of projected vs actual cliff lap, color-coded by compound.

    Visual sanity check:
      - Points on the diagonal = perfect predictions
      - Points within ±2 of diagonal = roadmap-success predictions
      - Points off-diagonal = systematic over/under-prediction
    """
    if scored.empty:
        logger.warning("No scoreable stints; skipping plot")
        return None

    colors = {"SOFT": "#e10600", "MEDIUM": "#ffd700", "HARD": "#ffffff"}
    edge_colors = {"SOFT": "#660000", "MEDIUM": "#cc9900", "HARD": "#666666"}

    fig, ax = plt.subplots(figsize=(9, 9))

    # Diagonal: perfect prediction line
    lo = min(scored["ActualCliffLap"].min(), scored["ProjectedCliffLap"].min()) - 2
    hi = max(scored["ActualCliffLap"].max(), scored["ProjectedCliffLap"].max()) + 2
    ax.plot([lo, hi], [lo, hi], color="#888888", linestyle="--", linewidth=1, label="Perfect prediction")
    # ±2 lap success band
    ax.fill_between([lo, hi], [lo - 2, hi - 2], [lo + 2, hi + 2],
                    color="#888888", alpha=0.15, label="±2 lap window (roadmap target)")

    for compound in ["HARD", "MEDIUM", "SOFT"]:
        sub = scored[scored["Compound"] == compound]
        if len(sub) == 0:
            continue
        ax.scatter(
            sub["ActualCliffLap"], sub["ProjectedCliffLap"],
            s=30, alpha=0.6,
            color=colors.get(compound, "#888"),
            edgecolors=edge_colors.get(compound, "#333"),
            linewidth=0.5,
            label=f"{compound} (n={len(sub)})",
        )

    ax.set_xlabel("Actual cliff lap (historical reality)")
    ax.set_ylabel("Projected cliff lap (model prediction)")
    ax.set_title("Cliff prediction: projected vs actual")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal")
    ax.legend(loc="lower right")
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(output_path, dpi=120)
    plt.close(fig)
    logger.info("Saved cliff plot: %s", output_path)
    return output_path


def plot_error_distribution(scored: pd.DataFrame, output_path: Path) -> Path | None:
    """
    Histogram of (projected - actual) cliff-lap errors.

    Shape interpretation:
      - Centered on 0, narrow → unbiased and accurate
      - Centered on 0, wide → unbiased but noisy
      - Shifted positive → systematically projects cliff too late
      - Shifted negative → systematically projects cliff too early
    """
    if scored.empty:
        return None

    fig, ax = plt.subplots(figsize=(10, 5))

    errors = scored["Error"].values
    bins = np.arange(errors.min() - 0.5, errors.max() + 1.5, 1.0)
    ax.hist(errors, bins=bins, color="#0090d0", edgecolor="#003e5c", alpha=0.8)
    ax.axvline(0, color="black", linewidth=1.0, label="Perfect prediction (Δ=0)")
    ax.axvspan(-CLIFF_HIT_WINDOW, CLIFF_HIT_WINDOW, alpha=0.15, color="#33aa33",
               label=f"Hit window (±{CLIFF_HIT_WINDOW} laps)")

    mae = float(np.abs(errors).mean())
    bias = float(errors.mean())
    ax.set_title(
        f"Cliff prediction error distribution\n"
        f"MAE = {mae:.2f} laps   Bias = {bias:+.2f} laps   N = {len(errors)}"
    )
    ax.set_xlabel("Predicted cliff lap − Actual cliff lap (laps)")
    ax.set_ylabel("Count")
    ax.legend()
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(output_path, dpi=120)
    plt.close(fig)
    logger.info("Saved error distribution plot: %s", output_path)
    return output_path
