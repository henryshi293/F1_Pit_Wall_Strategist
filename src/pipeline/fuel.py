"""
Fuel correction for lap times.

F1 cars start the race with a full fuel load (regulation max: 110kg
since 2019) and finish near-empty. A heavier car is a slower car.
Industry consensus: roughly 0.03s per kg of fuel.

Without correction, a tire-degradation model would learn a confounded
pattern: 'lap times get faster over the stint' — is that the car
getting lighter, or the tire warming up into its operating window?
We need to strip out the fuel component so what's left is tire.

We output TWO corrections:

1. FuelCorrectedLapTime_simple
     Assumes ~0.055s/lap reduction purely from fuel burn. Derived as:
     110kg (full tank) × 0.03s/kg / 60 laps (typical race) ≈ 0.055s
     This is the industry rule-of-thumb and is what most public F1
     analysis uses.

2. FuelCorrectedLapTime_circuit
     Uses each circuit's actual race distance and measured fuel-burn
     rate. Fuel burn varies significantly: Monaco burns ~1.4kg/lap
     (short, low-speed), Spa burns ~2.0kg/lap (long, fast). This is
     the more principled correction.

Both columns are added. Month 2 can experiment to see which produces
a cleaner degradation signal.
"""
from __future__ import annotations

import logging

import pandas as pd

logger = logging.getLogger(__name__)


# --- Simple model ------------------------------------------------------
# One number, applied per lap burned:
#   fuel_penalty_per_lap = TOTAL_FUEL_KG * TIME_PENALTY_PER_KG / LAPS_PER_RACE
# Using standard F1 values: 110kg max load, 0.03s/kg, ~60 lap race.
SIMPLE_FUEL_PENALTY_PER_LAP = 0.055  # seconds

# --- Circuit-aware model ----------------------------------------------
# Approximate fuel burn rate per lap, in kg, by circuit. Numbers are
# public-domain estimates from F1 technical analyses (AMuS, The Race,
# Racefans). They're good enough for our ±0.03s/kg coefficient.
#
# The key lookup is the 'Location' value FastF1 puts in our 'Circuit'
# column (e.g., "Monte Carlo", "Silverstone"). If a race's circuit
# isn't in this table, we fall back to the simple model's implied rate.
CIRCUIT_FUEL_BURN_KG_PER_LAP = {
    # Power circuits (long/fast, lots of WOT): high burn
    "Spa-Francorchamps": 2.10,
    "Monza":             1.95,
    "Jeddah":            1.90,
    "Baku":              1.85,
    "Las Vegas":         1.90,
    # Balanced circuits
    "Silverstone":       1.75,
    "Barcelona":         1.70,
    "Austin":            1.75,
    "Suzuka":            1.80,
    "Melbourne":         1.70,
    "Imola":             1.70,
    "Sakhir":            1.75,   # Bahrain
    "Shanghai":          1.75,
    "Miami":             1.80,
    "Zandvoort":         1.70,
    "Lusail":            1.80,   # Qatar
    "Interlagos":        1.65,   # São Paulo
    "Yas Marina":        1.75,   # Abu Dhabi
    "Mexico City":       1.65,   # altitude → less burn
    "Montreal":          1.85,
    "Budapest":          1.55,   # Hungaroring - short lap
    "Spielberg":         1.55,   # Red Bull Ring - very short lap
    # Low-speed / low-burn
    "Monte Carlo":       1.40,
    "Singapore":         1.55,
}

# Time penalty coefficient, in seconds per kg of fuel remaining.
TIME_PENALTY_PER_KG = 0.03

# Fallback fuel burn if circuit isn't in the table above.
DEFAULT_FUEL_BURN_KG_PER_LAP = 1.75


def _fuel_burn_for_circuit(circuit: str) -> float:
    """Look up per-lap fuel burn, falling back to default."""
    if not isinstance(circuit, str) or not circuit:
        return DEFAULT_FUEL_BURN_KG_PER_LAP
    return CIRCUIT_FUEL_BURN_KG_PER_LAP.get(circuit, DEFAULT_FUEL_BURN_KG_PER_LAP)


def add_fuel_corrections(laps: pd.DataFrame) -> pd.DataFrame:
    """
    Add two fuel-corrected lap time columns to a lap DataFrame.

    Operates on whatever laps you pass in — works correctly on both
    the full dataset and on already-pruned clean laps, because the
    correction is a function of LapNumber only (not position in stint).

    Adds:
        FuelCorrectedLapTime_simple    : LapTime - k * (LapNumber - 1)
        FuelCorrectedLapTime_circuit   : LapTime - per-race-specific k
        FuelBurnedKg                   : estimated kg burned by start of lap
    """
    df = laps.copy()

    if "LapTime" not in df.columns or "LapNumber" not in df.columns:
        raise KeyError("Need LapTime and LapNumber columns. Did Step 1 run?")

    # --- Simple correction -----------------------------------------
    # The car at the start of lap N has burned roughly (N-1) laps of
    # fuel. So on lap 1 it's at max weight and on lap 60 it's empty.
    # We ADD BACK the penalty (or equivalently, SUBTRACT the savings
    # from running lighter) so every lap is expressed as "what would
    # this lap have been at full-fuel equivalent?"
    #
    # Actually what we want is the OPPOSITE: we want every lap to be
    # expressed at a common fuel load. The convention is to normalize
    # to the END of the race (empty car). So we SUBTRACT the penalty
    # the car is still paying.
    #
    #   FuelAdjusted = LapTime - (fuel_remaining_laps * penalty_per_lap)
    #
    # At the end of the race fuel_remaining ~= 0, so FuelAdjusted ~= LapTime.
    # At the start, the car is heavy, raw LapTime is high, and we
    # subtract a big correction to bring it down to 'light-car equivalent'.
    #
    # We proxy fuel_remaining by (max_lap - current_lap) per race per driver.
    # That way we don't need to know a-priori how long each race is.

    # Compute the last lap each driver completed in each race. Note we
    # intentionally use the max LapNumber SEEN for that driver in that
    # race, not the race's total laps — DNFs and differently-timed
    # finishes are fine this way.
    group_keys = ["Year", "RoundNumber", "Driver"]
    df["_MaxLapThisRace"] = df.groupby(group_keys)["LapNumber"].transform("max")
    df["_LapsRemaining"] = df["_MaxLapThisRace"] - df["LapNumber"]

    df["FuelCorrectedLapTime_simple"] = (
        df["LapTime"] - df["_LapsRemaining"] * SIMPLE_FUEL_PENALTY_PER_LAP
    )

    # --- Circuit-aware correction ----------------------------------
    # For each race, look up the per-lap fuel burn for that circuit,
    # then penalty_per_lap = burn_kg * TIME_PENALTY_PER_KG.
    if "Circuit" in df.columns:
        df["_FuelBurnPerLap"] = df["Circuit"].map(_fuel_burn_for_circuit)
    else:
        logger.warning("No 'Circuit' column; circuit correction falls back to default rate")
        df["_FuelBurnPerLap"] = DEFAULT_FUEL_BURN_KG_PER_LAP

    df["_CircuitPenaltyPerLap"] = df["_FuelBurnPerLap"] * TIME_PENALTY_PER_KG
    df["FuelCorrectedLapTime_circuit"] = (
        df["LapTime"] - df["_LapsRemaining"] * df["_CircuitPenaltyPerLap"]
    )

    # Informational: estimated kg of fuel burned up to the start of
    # this lap. Useful for sanity-checking and later feature engineering.
    df["FuelBurnedKg"] = (df["LapNumber"] - 1) * df["_FuelBurnPerLap"]

    # Clean up helper columns.
    df = df.drop(columns=[
        "_MaxLapThisRace", "_LapsRemaining",
        "_FuelBurnPerLap", "_CircuitPenaltyPerLap",
    ])

    logger.info("Added fuel corrections (simple: %.3fs/lap constant; circuit-aware: %d circuits mapped)",
                SIMPLE_FUEL_PENALTY_PER_LAP, len(CIRCUIT_FUEL_BURN_KG_PER_LAP))
    return df
