"""
FastF1 session loader.

Responsibilities:
- Initialize FastF1's cache (downloads are slow; cache makes reruns free).
- Enumerate every race in a season.
- Load a session with telemetry + weather + laps.
- Handle the real-world failure modes gracefully:
    * Network hiccups
    * Races that haven't happened yet (future 2025/2026 rounds)
    * Sessions with missing telemetry channels
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Iterator

import fastf1
import pandas as pd

from config.settings import FASTF1_CACHE, SKIP_ON_ERROR

logger = logging.getLogger(__name__)

# FastF1 must be configured ONCE per process. Calling enable_cache again
# is harmless but noisy in logs.
_CACHE_INITIALIZED = False


def init_cache() -> None:
    """Point FastF1 at our on-disk cache. Idempotent."""
    global _CACHE_INITIALIZED
    if _CACHE_INITIALIZED:
        return
    fastf1.Cache.enable_cache(FASTF1_CACHE)
    _CACHE_INITIALIZED = True
    logger.info("FastF1 cache initialized at %s", FASTF1_CACHE)


@dataclass
class SessionHandle:
    """Lightweight descriptor for a race we want to load."""
    year: int
    round_number: int
    event_name: str
    session_type: str = "R"

    def __str__(self) -> str:
        return f"{self.year} R{self.round_number:02d} {self.event_name} ({self.session_type})"


def iter_season_races(year: int) -> Iterator[SessionHandle]:
    """
    Yield a SessionHandle for every race on a season's schedule.

    Uses `get_event_schedule(..., include_testing=False)` so we skip
    pre-season testing events, which have no race.
    """
    init_cache()
    try:
        schedule = fastf1.get_event_schedule(year, include_testing=False)
    except Exception as exc:
        logger.error("Could not fetch %s schedule: %s", year, exc)
        return

    for _, event in schedule.iterrows():
        # RoundNumber == 0 is reserved for testing weekends; belt-and-
        # braces guard even though include_testing=False should filter
        # them out.
        if event["RoundNumber"] == 0:
            continue
        yield SessionHandle(
            year=year,
            round_number=int(event["RoundNumber"]),
            event_name=event["EventName"],
            session_type="R",
        )


def load_session(handle: SessionHandle):
    """
    Load a single race session with laps, telemetry, and weather.

    Returns the FastF1 Session object, or None if loading fails and
    SKIP_ON_ERROR is True. Raises otherwise.
    """
    init_cache()
    try:
        session = fastf1.get_session(
            handle.year, handle.round_number, handle.session_type
        )
        # load() downloads everything we'll need downstream. Passing
        # explicit flags makes the intent legible in code reviews even
        # though these are the defaults.
        session.load(laps=True, telemetry=True, weather=True, messages=True)
        return session
    except Exception as exc:
        msg = f"Failed to load {handle}: {exc}"
        if SKIP_ON_ERROR:
            logger.warning(msg)
            return None
        raise RuntimeError(msg) from exc


def session_to_laps_frame(session, handle: SessionHandle) -> pd.DataFrame | None:
    """
    Extract a lap-level DataFrame from a loaded session, enriched with
    the metadata we'll need to join across races later.

    This is the raw data - no pruning yet. Pruning happens in the
    cleaning stage so we preserve the ability to inspect what was
    removed.
    """
    if session is None or session.laps is None or len(session.laps) == 0:
        return None

    laps = session.laps.copy()

    # Stamp every lap with race identifiers. Without these, we can't
    # concat multiple races together and keep them distinguishable.
    laps["Year"] = handle.year
    laps["RoundNumber"] = handle.round_number
    laps["EventName"] = handle.event_name
    laps["SessionType"] = handle.session_type

    # Attach track-level metadata we'll want for the degradation model.
    # Circuit abrasiveness matters - Silverstone chews tires, Monaco
    # barely warms them.
    try:
        laps["Circuit"] = session.event.get("Location", "")
        laps["Country"] = session.event.get("Country", "")
    except Exception:
        laps["Circuit"] = ""
        laps["Country"] = ""

    return laps
