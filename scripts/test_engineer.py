"""
Test harness for the Race Engineer.

Runs a structured set of scenarios designed to probe different aspects
of the engineer's behavior:
  - Different cliff regimes (no cliff / approaching / imminent)
  - Different compounds (SOFT / MEDIUM / HARD)
  - Different circuits (high-deg / low-deg / street)
  - Edge cases (fresh tire, wet race, missing data)

Output: a markdown report at data/processed/evaluations/engineer_tests.md
        containing each scenario's stint state, model output, and
        Gemini's advice. Re-runnable to detect regressions when the
        prompt or model changes.

Usage:
    python -m scripts.test_engineer              # real Gemini (~10 API calls)
    python -m scripts.test_engineer --mock       # canned mock responses
    python -m scripts.test_engineer --scenarios 1 3 5   # subset
"""
from __future__ import annotations

import os
os.environ.setdefault("PYTHONWARNINGS", "ignore::UserWarning")
import warnings
warnings.filterwarnings("ignore", category=UserWarning)

import argparse
import logging
import sys
import time
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from config.settings import PROCESSED_DIR
from src.models.features import engineer_features
from src.engineer.engineer import (
    RaceEngineer, load_models_and_encoders, load_calibrated_thresholds,
)
from src.engineer.gemini_client import GeminiClient, MockLLMClient
from src.engineer.formatting import format_laptime

MODELS_DIR = Path(PROCESSED_DIR).parent / "models"
CLIFF_DIR = PROCESSED_DIR / "evaluations" / "cliff"
REPORT_PATH = PROCESSED_DIR / "evaluations" / "engineer_tests.md"


@dataclass
class Scenario:
    """One test scenario for the engineer."""
    id: int
    name: str
    expected: str           # what we expect the engineer to do
    year: int
    round_number: int
    driver: str
    lap_number: int


# 10 scenarios across 10 different races. Designed to probe a wide
# behavioral envelope: different stint regimes (early/mid/late),
# different compounds, different circuit characters (street/permanent/
# technical/power), different teams and drivers.
#
# Round numbers are based on the 2024 F1 calendar. The harness
# gracefully reports "no clean lap data" if any specific cell is missing
# (e.g., the driver wasn't in that race or the lap got pruned by the
# Step 2 cleaning rules).
SCENARIOS: list[Scenario] = [
    Scenario(
        id=1,
        name="Bahrain GP — VER, lap 30 (cliff approaching)",
        expected="Should say 'box now' — cliff projected for next lap",
        year=2024, round_number=1, driver="VER", lap_number=30,
    ),
    Scenario(
        id=2,
        name="Saudi Arabian GP — LEC, lap 12 (mid-stint, fresh tires, fast street)",
        expected="Push, manage tires for upcoming temperature changes",
        year=2024, round_number=2, driver="LEC", lap_number=12,
    ),
    Scenario(
        id=3,
        name="Australian GP — SAI, lap 25 (mid-stint, balanced track)",
        expected="Standard mid-stint management advice",
        year=2024, round_number=3, driver="SAI", lap_number=25,
    ),
    Scenario(
        id=4,
        name="Japanese GP — NOR, lap 35 (late-stint, technical Suzuka)",
        expected="Should highlight tire wear, recommend monitoring closely",
        year=2024, round_number=4, driver="NOR", lap_number=35,
    ),
    Scenario(
        id=5,
        name="Chinese GP — HAM, lap 18 (low-grip surface, fresh-ish tires)",
        expected="Should mention surface characteristics, push if tire still good",
        year=2024, round_number=5, driver="HAM", lap_number=18,
    ),
    Scenario(
        id=6,
        name="Miami GP — RUS, lap 20 (mid-stint, hot conditions)",
        expected="Should reference high temps and tire thermal management",
        year=2024, round_number=6, driver="RUS", lap_number=20,
    ),
    Scenario(
        id=7,
        name="Spanish GP — ALO, lap 40 (long stint, abrasive surface)",
        expected="Late stint on abrasive track — likely cliff or near-cliff regime",
        year=2024, round_number=10, driver="ALO", lap_number=40,
    ),
    Scenario(
        id=8,
        name="Monaco GP — LEC, lap 45 (low-deg circuit, position-dependent)",
        expected="Should recognize Monaco's unique character (track position > deg)",
        year=2024, round_number=8, driver="LEC", lap_number=45,
    ),
    Scenario(
        id=9,
        name="British GP — NOR, lap 22 (BOUNDARY TEST: wet/mixed conditions)",
        expected=(
            "OUT-OF-DOMAIN: 2024 Silverstone had intermittent rain. The "
            "engineer is trained on dry-race data only. Lap 22 is a clean "
            "dry lap surrounded by wet laps (17/19/20/25 are 3-10s off "
            "baseline). The model correctly senses 'something catastrophic' "
            "at the next lap but can't distinguish weather from tire deg. "
            "Expect Gemini to recommend pitting based on the misleading "
            "signal — this is a documented limitation."
        ),
        year=2024, round_number=12, driver="NOR", lap_number=22,
    ),
    Scenario(
        id=10,
        name="Italian GP — VER, lap 38 (Monza, low-deg, power circuit)",
        expected="Late stint at low-deg track — likely manageable, fuel stretch consideration",
        year=2024, round_number=16, driver="VER", lap_number=38,
    ),
]


def setup_logging() -> None:
    logging.basicConfig(
        level=logging.WARNING,  # quieter for test runs
        format="%(levelname)s: %(message)s",
        handlers=[logging.StreamHandler(sys.stdout)],
    )


def render_scenario_md(scenario: Scenario, advisory) -> str:
    """Render one scenario's results as a markdown section."""
    if advisory is None:
        return (
            f"## Scenario {scenario.id}: {scenario.name}\n\n"
            f"**Query:** {scenario.year} R{scenario.round_number} "
            f"{scenario.driver} lap {scenario.lap_number}\n\n"
            f"**Expected:** {scenario.expected}\n\n"
            f"**Result:** ⚠️ No clean lap data found for this query. "
            f"This is normal if the driver wasn't in this race, the lap got pruned, "
            f"or the round number doesn't match the actual schedule.\n\n"
            "---\n"
        )

    s = advisory.stint_state
    p = advisory.cliff_projection
    rc = advisory.race_context

    if p.already_at_cliff:
        cliff_str = (
            f"**ALREADY CROSSED** — tire is past the cliff threshold "
            f"({p.seed_lap_delta:+.3f}s vs {p.abs_delta_threshold:.1f}s)"
        )
    elif p.projected_cliff_lap is not None:
        cliff_str = (
            f"**lap {p.projected_cliff_lap}** ({p.laps_to_cliff} from now, "
            f"window {p.confidence_window[0]}–{p.confidence_window[1]})"
        )
    else:
        cliff_str = f"**none** within {p.horizon_laps} laps"

    return (
        f"## Scenario {scenario.id}: {scenario.name}\n\n"
        f"**Query:** {s.event_name} ({s.year}) — {s.driver} ({s.team}) — lap {s.current_lap}\n\n"
        f"**Expected:** {scenario.expected}\n\n"
        f"### Stint state\n"
        f"- Compound: **{s.compound}** (life: {s.tyre_life} laps, stint #{s.stint})\n"
        f"- Latest lap: {format_laptime(s.current_lap_time)} "
        f"(baseline {format_laptime(s.driver_baseline)}, "
        f"deg {format_laptime(s.degradation_delta, signed=True)})\n"
        f"- Track temp: {s.track_temp:.1f}°C\n\n"
        f"### Race context\n"
        f"- Pace trend (last 3 laps): {rc.pace_trend_3_laps} ({rc.pace_trend_value:+.3f}s/lap)\n"
        f"- Approximate rank: P{rc.rank_at_lap or '?'} of {rc.drivers_in_race}\n"
        f"- Track temp trend: {rc.track_temp_trend_5_laps} ({rc.track_temp_change_value:+.1f}°C)\n\n"
        f"### Cliff projection\n"
        f"- Projected cliff: {cliff_str}\n\n"
        f"### Engineer's advice\n"
        f"```\n{advisory.advice_text}\n```\n\n"
        f"---\n"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the engineer test harness.")
    parser.add_argument(
        "--mock", action="store_true",
        help="Use the mock LLM (no API calls, canned response).",
    )
    parser.add_argument(
        "--scenarios", type=int, nargs="+", default=None,
        help="Run only the specified scenario IDs (default: all).",
    )
    parser.add_argument(
        "--use-calibrated-thresholds", action="store_true",
        help="Use Month 2 calibrated thresholds (default: engineer-tuned 1.0/1.5/2.0).",
    )
    parser.add_argument(
        "--clean-parquet", type=Path,
        default=PROCESSED_DIR / "clean_laps.parquet",
    )
    args = parser.parse_args()

    setup_logging()

    if not args.clean_parquet.exists():
        print(f"ERROR: clean parquet not found at {args.clean_parquet}")
        print("Run `python -m scripts.run_clean` first.")
        return 1

    print("Loading clean laps + models...")
    clean = pd.read_parquet(args.clean_parquet)
    featured = engineer_features(clean)
    models, encoders = load_models_and_encoders(MODELS_DIR)
    if not models:
        print("ERROR: no trained models. Run `python -m scripts.run_train` first.")
        return 1

    # Default to engineer-tuned thresholds. Calibrated values from
    # Month 2 (all 0.5s) were optimized for a different metric and
    # produce too-eager "already at cliff" classifications when used
    # by the engineer. Pass --use-calibrated-thresholds to override.
    thresholds = None
    if args.use_calibrated_thresholds:
        thresholds = load_calibrated_thresholds(CLIFF_DIR / "calibrated_thresholds.csv")
        if thresholds:
            print(f"Using calibrated thresholds: {thresholds}")
    else:
        print("Using engineer-default thresholds (SOFT=1.0s, MEDIUM=1.5s, HARD=2.0s)")

    if args.mock:
        llm = MockLLMClient()
        print("Using MockLLMClient (no API calls)")
    else:
        try:
            llm = GeminiClient()
            print(f"Using GeminiClient ({llm.model})")
        except RuntimeError as exc:
            print(f"ERROR: {exc}")
            print("Pass --mock to run without an API key.")
            return 1

    engineer = RaceEngineer(
        featured_laps=featured,
        models=models,
        encoders=encoders,
        llm=llm,
        abs_delta_thresholds=thresholds,
    )

    # Filter scenarios if requested
    chosen = SCENARIOS
    if args.scenarios:
        chosen = [s for s in SCENARIOS if s.id in args.scenarios]
        if not chosen:
            print(f"ERROR: no scenarios match IDs {args.scenarios}")
            return 1

    # Rate-limit pacing for real Gemini calls.
    # Gemini 2.5 Flash free tier is 5 requests/minute = one every 12s.
    # We use 13s to leave a small safety margin. In mock mode we skip
    # the sleep entirely (no API).
    inter_call_delay = 0.0 if args.mock else 13.0

    # Run each scenario
    sections = [
        "# Race Engineer Test Report\n",
        f"_Generated: {time.strftime('%Y-%m-%d %H:%M:%S')}_\n",
        f"_LLM: {'MockLLMClient' if args.mock else f'Gemini ({llm.model})'}_\n",
        f"_Scenarios run: {len(chosen)} of {len(SCENARIOS)}_\n\n",
        "---\n",
    ]
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

    def _flush_report() -> None:
        """Write the report to disk. Called after every scenario so we
        don't lose progress if a later scenario crashes."""
        with open(REPORT_PATH, "w", encoding="utf-8") as f:
            f.write("".join(sections))

    print(f"\nRunning {len(chosen)} scenario(s)...")
    if inter_call_delay > 0:
        print(f"(pacing at {inter_call_delay:.0f}s between calls to stay under "
              f"Gemini free-tier 5 RPM limit)")
    print()

    for i, s in enumerate(chosen):
        print(f"  [{s.id:2d}/{len(SCENARIOS)}] {s.name} ... ", end="", flush=True)
        t0 = time.time()
        advisory = None
        error_msg = None
        try:
            advisory = engineer.advise(
                year=s.year,
                round_number=s.round_number,
                driver=s.driver,
                lap_number=s.lap_number,
            )
        except Exception as exc:
            # Don't let one bad call kill the whole run. Capture the
            # error in the report so we know what happened, then move
            # on to the next scenario.
            error_msg = f"{type(exc).__name__}: {exc}"
        elapsed = time.time() - t0

        if error_msg:
            print(f"ERROR ({elapsed:.1f}s): {error_msg[:80]}")
            sections.append(
                f"## Scenario {s.id}: {s.name}\n\n"
                f"**Query:** {s.year} R{s.round_number} {s.driver} lap {s.lap_number}\n\n"
                f"**Expected:** {s.expected}\n\n"
                f"**Result:** ❌ Error during call:\n\n"
                f"```\n{error_msg}\n```\n\n"
                "---\n"
            )
        elif advisory is None:
            print(f"NO DATA ({elapsed:.1f}s)")
            sections.append(render_scenario_md(s, advisory))
        else:
            print(f"OK ({elapsed:.1f}s)")
            sections.append(render_scenario_md(s, advisory))

        # Flush report after every scenario
        _flush_report()

        # Pace between calls (skip after the last one)
        if inter_call_delay > 0 and i < len(chosen) - 1:
            time.sleep(inter_call_delay)

    print(f"\n{'=' * 60}")
    print(f"Report written to: {REPORT_PATH}")
    print(f"{'=' * 60}")
    return 0


if __name__ == "__main__":
    sys.exit(main())