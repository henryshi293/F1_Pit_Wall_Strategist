"""
Pit Wall Strategist — Streamlit dashboard.

Run with:
    streamlit run dashboard/app.py

Architecture:
  - Sidebar: race/driver/lap controls + play/pause + session metrics
  - Main: stint cards, lap-time chart with cliff overlay, engineer advice
  - Gemini calls are MANUAL (button-triggered) to keep API spend predictable
  - Debug panels (full prompt, raw model output) are hidden behind expanders

Caching:
  - @st.cache_resource for clean_laps DataFrame, models, encoders
    (loads once, lives in memory for the app's lifetime)
  - Per-query state goes through st.session_state, never recomputed unless
    the lap actually changes
"""
from __future__ import annotations

import os

# Suppress sklearn/joblib UserWarning before any sklearn import.
os.environ.setdefault("PYTHONWARNINGS", "ignore::UserWarning")
import warnings
warnings.filterwarnings("ignore", category=UserWarning)

import sys
import time
from pathlib import Path

# Make project root importable when running via `streamlit run`.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
import streamlit as st

from config.settings import PROCESSED_DIR
from src.models.features import engineer_features
from src.engineer.engineer import RaceEngineer, load_models_and_encoders
from src.engineer.gemini_client import GeminiClient, MockLLMClient
from src.engineer.stint_state import (
    get_stint_state, list_available_drivers, list_available_laps,
)
from src.engineer.race_context import get_race_context
from src.engineer.projection import project_cliff
from src.engineer.formatting import format_laptime

MODELS_DIR = Path(PROCESSED_DIR).parent / "models"


# ---------------------------------------------------------------------
# Cached loaders — these run once per app session
# ---------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading clean lap data...")
def load_featured_laps() -> pd.DataFrame:
    """Load and feature-engineer the clean parquet. Cached for app lifetime."""
    clean = pd.read_parquet(PROCESSED_DIR / "clean_laps.parquet")
    return engineer_features(clean)


@st.cache_resource(show_spinner="Loading trained models...")
def load_models() -> tuple[dict, dict]:
    """Load all three per-compound RF models. Cached for app lifetime."""
    return load_models_and_encoders(MODELS_DIR)


@st.cache_resource(show_spinner="Connecting to Gemini...")
def get_llm(use_mock: bool = False):
    """Create the LLM client. Cached so we don't re-init on every interaction."""
    if use_mock:
        return MockLLMClient()
    try:
        return GeminiClient()
    except RuntimeError:
        # Gracefully degrade to mock if no API key.
        return MockLLMClient(canned_response=(
            "- (Gemini key not configured — using mock advice)\n"
            "- Pace looks normal, continue the stint\n"
            "- Set GOOGLE_API_KEY env var to enable real LLM\n"
        ))


# ---------------------------------------------------------------------
# Helpers — lookup races, drivers, laps from the cached frame
# ---------------------------------------------------------------------
def list_years(featured: pd.DataFrame) -> list[int]:
    return sorted(featured["Year"].unique().astype(int).tolist(), reverse=True)


def list_races_for_year(featured: pd.DataFrame, year: int) -> list[tuple[int, str]]:
    sub = featured[featured["Year"] == year][["RoundNumber", "EventName"]].drop_duplicates()
    sub = sub.sort_values("RoundNumber")
    return [(int(r), str(n)) for r, n in zip(sub["RoundNumber"], sub["EventName"])]


# ---------------------------------------------------------------------
# Page setup
# ---------------------------------------------------------------------
st.set_page_config(
    page_title="Pit Wall Strategist",
    page_icon="🏎️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Initialize session state for tracking persistent things
if "advisory" not in st.session_state:
    st.session_state.advisory = None
if "advisory_for_lap" not in st.session_state:
    # Records the (year, round, driver, lap) the current advisory is for —
    # so we can detect when the user has moved the slider since the last call.
    st.session_state.advisory_for_lap = None
if "gemini_call_count" not in st.session_state:
    st.session_state.gemini_call_count = 0
if "playing" not in st.session_state:
    st.session_state.playing = False


# Load data
featured = load_featured_laps()
models, encoders = load_models()
llm = get_llm(use_mock=False)


# ---------------------------------------------------------------------
# Sidebar — controls
# ---------------------------------------------------------------------
st.sidebar.title("🏎️ Pit Wall Strategist")
st.sidebar.caption(
    f"Loaded: {len(featured):,} clean laps · "
    f"{featured.groupby(['Year','RoundNumber']).ngroups} races · "
    f"{len(models)} compound models"
)

# Race selection
years = list_years(featured)
selected_year = st.sidebar.selectbox("Season", years, index=0)

races = list_races_for_year(featured, selected_year)
if not races:
    st.sidebar.error(f"No races found for {selected_year}")
    st.stop()
race_options = [f"R{r:02d} — {n}" for r, n in races]
selected_race_idx = st.sidebar.selectbox(
    "Race", range(len(race_options)), format_func=lambda i: race_options[i],
)
selected_round, selected_event_name = races[selected_race_idx]

# Driver selection
drivers = list_available_drivers(featured, selected_year, selected_round)
if not drivers:
    st.sidebar.error("No drivers found for this race")
    st.stop()
default_driver_idx = drivers.index("VER") if "VER" in drivers else 0
selected_driver = st.sidebar.selectbox("Driver", drivers, index=default_driver_idx)

# Lap selection — only show laps where the driver has clean data
available_laps = list_available_laps(featured, selected_year, selected_round, selected_driver)
if not available_laps:
    st.sidebar.warning(
        f"No clean laps for {selected_driver} in this race. "
        "All their laps were pruned (likely DNF or rain race)."
    )
    st.stop()

min_lap, max_lap = min(available_laps), max(available_laps)
# Streamlit ignores a slider's `value` once its key has state, and forbids
# writing to that key after the slider exists. So live-sim leaves the next
# lap in `next_lap`, and it is applied here, before the slider is created.
lap = st.session_state.pop(
    "next_lap", st.session_state.get("lap_slider", min_lap + 5)
)
st.session_state.lap_slider = min(max(lap, min_lap), max_lap)
selected_lap = st.sidebar.slider(
    "Lap", min_value=min_lap, max_value=max_lap, key="lap_slider",
)

# Live-sim play/pause controls
st.sidebar.divider()
st.sidebar.subheader("Live-sim mode")
col_play, col_pause = st.sidebar.columns(2)
if col_play.button("▶ Play", use_container_width=True, disabled=st.session_state.playing):
    st.session_state.playing = True
    st.rerun()
if col_pause.button("⏸ Pause", use_container_width=True, disabled=not st.session_state.playing):
    st.session_state.playing = False
    st.rerun()
play_speed = st.sidebar.select_slider(
    "Speed (sec/lap)", options=[0.5, 1.0, 1.5, 2.0, 3.0], value=1.5,
)
st.sidebar.caption(
    "💡 Live-sim auto-advances the slider; the engineer's advice "
    "panel does NOT auto-update (saves API calls). "
    "Click 'Ask Engineer' on any lap you want advice for."
)

# Session metrics
st.sidebar.divider()
st.sidebar.subheader("Session")
st.sidebar.metric("Gemini calls this session", st.session_state.gemini_call_count)


# ---------------------------------------------------------------------
# Main panel — stint cards
# ---------------------------------------------------------------------
st.title(f"{selected_event_name} — {selected_year}")

stint_state = get_stint_state(
    featured, selected_year, selected_round, selected_driver, selected_lap,
)

if stint_state is None:
    st.error(
        f"No clean lap data for {selected_driver} on lap {selected_lap}. "
        "This lap was likely pruned (pit, SC, yellow flag, etc.)."
    )
    st.stop()

# Project cliff for this stint state. Cheap (no API call), so we always
# update on lap change.
projection = project_cliff(stint_state, models, encoders)

# Race context — also cheap, always updates
race_ctx = get_race_context(
    featured, selected_year, selected_round, selected_driver, selected_lap,
)

# Stint cards: 4 columns of key metrics. The cliff card holds longer
# strings ("ALREADY CROSSED", "None in horizon") than the others, so
# we give it ~30% more width than the rest. We also inject CSS to
# shrink the metric value font from Streamlit's default ~2.25rem to
# 1.6rem — keeps "ALREADY CROSSED" from getting truncated.
st.markdown(
    """
    <style>
    /* Shrink st.metric value text so longer labels fit without truncation */
    [data-testid="stMetricValue"] {
        font-size: 1.6rem !important;
        line-height: 1.2 !important;
    }
    /* Tighten the label/caption rows too */
    [data-testid="stMetricLabel"] {
        font-size: 0.9rem !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)
# Column ratios sum to 1; cliff (last) gets a bit more room.
c1, c2, c3, c4 = st.columns([1.0, 1.0, 1.0, 1.3])
c1.metric(
    "Driver",
    f"{stint_state.driver}",
    f"{stint_state.team}",
)
c2.metric(
    "Compound",
    stint_state.compound,
    f"Life: {stint_state.tyre_life} laps · stint #{stint_state.stint}",
)
c3.metric(
    "Lap time",
    format_laptime(stint_state.current_lap_time),
    f"{stint_state.degradation_delta:+.3f}s vs baseline",
    delta_color="inverse",  # positive deg = bad
)
# Cliff status card
if projection.already_at_cliff:
    cliff_label = "ALREADY CROSSED"
    cliff_detail = (
        f"+{projection.seed_lap_delta:.3f}s past "
        f"{projection.abs_delta_threshold:.1f}s threshold"
    )
elif projection.projected_cliff_lap is not None:
    cliff_label = f"Lap {projection.projected_cliff_lap}"
    cliff_detail = f"in {projection.laps_to_cliff} laps · window {projection.confidence_window[0]}-{projection.confidence_window[1]}"
else:
    cliff_label = "None in horizon"
    cliff_detail = f"Tire healthy for next {projection.horizon_laps}+ laps"
c4.metric("Cliff", cliff_label, cliff_detail)


# ---------------------------------------------------------------------
# Lap-time chart
# ---------------------------------------------------------------------
st.subheader("Stint pace")

# Build the chart frame: actual past laps + projected future laps
driver_race = featured[
    (featured["Year"] == selected_year)
    & (featured["RoundNumber"] == selected_round)
    & (featured["Driver"] == selected_driver)
].sort_values("LapNumber")

# Limit to current stint
current_stint_laps = driver_race[driver_race["Stint"] == stint_state.stint]
past = current_stint_laps[current_stint_laps["LapNumber"] <= selected_lap].copy()
past["Series"] = "Actual"
past_chart = past[["LapNumber", "LapTime", "Series"]].rename(columns={"LapTime": "Lap time (s)"})

# Future projection (if we have one and aren't already-at-cliff)
projection_chart = pd.DataFrame()
if not projection.projection_table.empty:
    pt = projection.projection_table.copy()
    pt["Series"] = "Projected"
    projection_chart = pt.rename(columns={"PredictedLapTime": "Lap time (s)"})[
        ["LapNumber", "Lap time (s)", "Series"]
    ]

# Baseline reference line
baseline_chart = pd.DataFrame({
    "LapNumber": list(past_chart["LapNumber"]) + (
        list(projection_chart["LapNumber"]) if not projection_chart.empty else []
    ),
    "Lap time (s)": stint_state.driver_baseline,
    "Series": "Baseline",
})

chart_data = pd.concat([past_chart, projection_chart, baseline_chart], ignore_index=True)

# Use altair for color control (st.line_chart's color story is limited)
import altair as alt

chart = (
    alt.Chart(chart_data)
    .mark_line(point=True)
    .encode(
        x=alt.X("LapNumber:Q", title="Lap"),
        y=alt.Y("Lap time (s):Q", title="Lap time (s)", scale=alt.Scale(zero=False)),
        color=alt.Color(
            "Series:N",
            scale=alt.Scale(
                domain=["Actual", "Projected", "Baseline"],
                range=["#E10600", "#3FA9F5", "#888888"],
            ),
        ),
        strokeDash=alt.condition(
            alt.datum.Series == "Baseline",
            alt.value([5, 5]),
            alt.value([0]),
        ),
    )
    .properties(height=320)
)

# Vertical rule at projected cliff lap (if any)
if projection.projected_cliff_lap is not None and not projection.already_at_cliff:
    cliff_rule = (
        alt.Chart(pd.DataFrame({"LapNumber": [projection.projected_cliff_lap]}))
        .mark_rule(color="#FFD700", strokeWidth=2, strokeDash=[3, 3])
        .encode(x="LapNumber:Q")
    )
    chart = chart + cliff_rule

st.altair_chart(chart, use_container_width=True)


# ---------------------------------------------------------------------
# Engineer panel — manual Gemini call
# ---------------------------------------------------------------------
st.subheader("Race engineer")

current_query = (selected_year, selected_round, selected_driver, selected_lap)
already_have_advice = st.session_state.advisory_for_lap == current_query

col_btn, col_status = st.columns([1, 3])
ask_clicked = col_btn.button(
    "🏁 Ask Engineer",
    type="primary",
    use_container_width=True,
    disabled=already_have_advice,
    help="Sends the current stint state to Gemini. One API call.",
)
if already_have_advice:
    col_status.success("✓ Advice loaded for this lap")
else:
    col_status.info(
        "Click to query the engineer for advice on this stint state. "
        "Saves API calls — no auto-refresh."
    )

if ask_clicked:
    engineer = RaceEngineer(
        featured_laps=featured,
        models=models,
        encoders=encoders,
        llm=llm,
        # No abs_delta_thresholds → uses ENGINEER_DEFAULT_THRESHOLDS
    )
    with st.spinner("Engineer is analysing..."):
        advisory = engineer.advise(
            year=selected_year,
            round_number=selected_round,
            driver=selected_driver,
            lap_number=selected_lap,
        )
    st.session_state.advisory = advisory
    st.session_state.advisory_for_lap = current_query
    if advisory is not None and not isinstance(llm, MockLLMClient):
        st.session_state.gemini_call_count += 1
    st.rerun()

# Render advice if we have it for the CURRENT lap
if (
    st.session_state.advisory is not None
    and st.session_state.advisory_for_lap == current_query
):
    advisory = st.session_state.advisory
    st.markdown("**Engineer says:**")
    st.markdown(advisory.advice_text)

    # Debug expanders
    with st.expander("🔍 Show prompt sent to Gemini"):
        st.code(advisory.raw_user_prompt, language="text")

    with st.expander("📊 Raw model output (cliff projection table)"):
        if advisory.cliff_projection.projection_table.empty:
            st.info("No projection table — already-at-cliff or no model for this compound.")
        else:
            st.dataframe(
                advisory.cliff_projection.projection_table.assign(
                    PredictedLapTime=lambda d: d["PredictedLapTime"].apply(format_laptime),
                ),
                use_container_width=True,
                hide_index=True,
            )

    with st.expander("📋 Race context (computed, not from model)"):
        ctx = advisory.race_context
        st.write({
            "Pace trend (last 3 laps)": f"{ctx.pace_trend_3_laps} ({ctx.pace_trend_value:+.3f}s/lap)",
            "Last 3 laptimes": [format_laptime(t) for t in ctx.last_n_laptimes],
            "Approximate rank": f"P{ctx.rank_at_lap or '?'} of {ctx.drivers_in_race}",
            "Track temp trend": f"{ctx.track_temp_trend_5_laps} ({ctx.track_temp_change_value:+.1f}°C)",
            "Field median lap time": format_laptime(ctx.field_median_laptime_at_lap),
            "Typical stint length here": (
                f"{ctx.avg_stint_length_compound_circuit:.0f} laps"
                if ctx.avg_stint_length_compound_circuit else "n/a"
            ),
        })


# ---------------------------------------------------------------------
# Live-sim auto-advance
# ---------------------------------------------------------------------
# At the bottom because Streamlit re-runs the whole script on each rerun,
# and we want the sleep + lap advance to happen AFTER everything else
# has rendered for the current lap.
if st.session_state.playing:
    if selected_lap < max_lap:
        time.sleep(play_speed)
        # Skip pruned laps (pit stops, safety car): they have nothing to
        # show, and the page would stop there and end the playback.
        st.session_state.next_lap = min(
            lap for lap in available_laps if lap > selected_lap
        )
        st.rerun()
    else:
        # End of race — auto-pause
        st.session_state.playing = False
        st.toast("End of race — paused.", icon="🏁")
        st.rerun()