"""
Race-level train/test split, stratified by circuit.

Why race-level (not random lap-level):
  A random lap split would put some laps from a race in train and
  others in test. The model would see a driver's lap 12 in training
  and predict their lap 13 in test — almost identical conditions.
  That's data leakage.

Why STRATIFIED by circuit:
  A naive race-level split treats all 131 races as interchangeable.
  But F1 has many oddly-distributed circuits:
    - Russian GP only existed 2020-2021 (4 races total)
    - "70th Anniversary GP" was a 2020 one-off
    - Abu Dhabi appears every year (6 races)
    - São Paulo only exists from 2021+ (Brazilian GP before that)
  A random race-level shuffle can easily put ALL Russian races in
  test, leaving the model blind to that circuit's lap times.
  Result: catastrophic per-circuit MAE for under-represented venues.

  Stratifying by circuit guarantees: for each circuit, ~20% of its
  races go to test and the remaining ~80% go to train. Every circuit
  in the test set has been seen in training. Single-occurrence circuits
  (only 1 race in the dataset) go to train by default — predicting
  a circuit you've never seen at all is a different problem.

Implementation:
  Group races by EventName, shuffle within each group, take 20% to test.
"""
from __future__ import annotations

import logging
import random

import pandas as pd

logger = logging.getLogger(__name__)


def race_level_split(
    X: pd.DataFrame,
    y: pd.Series,
    meta: pd.DataFrame,
    test_fraction: float = 0.20,
    seed: int = 42,
    stratify_by: str = "EventName",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.DataFrame, pd.DataFrame]:
    """
    Split data so entire races go to either train or test, never both,
    AND every circuit appears in both train and test.

    Returns: X_train, X_test, y_train, y_test, meta_train, meta_test
    """
    if not (0.0 < test_fraction < 1.0):
        raise ValueError(f"test_fraction must be in (0,1), got {test_fraction}")
    if stratify_by not in meta.columns:
        raise KeyError(f"meta has no column '{stratify_by}'")

    # Identify unique races, with their circuit
    race_keys = (
        meta[["Year", "RoundNumber", stratify_by]]
        .drop_duplicates()
        .reset_index(drop=True)
    )

    rng = random.Random(seed)
    test_race_tuples: set[tuple] = set()

    # Stratify: within each circuit, take ~test_fraction of its races
    n_circuits = race_keys[stratify_by].nunique()
    n_singletons = 0
    for circuit, group in race_keys.groupby(stratify_by):
        group_races = list(map(tuple, group[["Year", "RoundNumber"]].itertuples(index=False)))
        n_in_group = len(group_races)

        # Single-race circuits default to TRAIN: testing on a circuit
        # the model has zero training examples for is testing the
        # wrong thing. Better to keep these out of the test set.
        if n_in_group < 2:
            n_singletons += 1
            continue

        # For circuits with 2+ races, take at least 1 to test.
        # round(0.2 * 2) = 0, so we use max(1, ...) for small groups.
        n_to_test = max(1, int(round(n_in_group * test_fraction)))
        # ...but never take ALL the races — keep at least one for training
        n_to_test = min(n_to_test, n_in_group - 1)

        rng.shuffle(group_races)
        test_race_tuples.update(group_races[:n_to_test])

    is_test = (
        meta[["Year", "RoundNumber"]]
        .apply(tuple, axis=1)
        .isin(test_race_tuples)
    )

    X_train = X.loc[~is_test].reset_index(drop=True)
    X_test = X.loc[is_test].reset_index(drop=True)
    y_train = y.loc[~is_test].reset_index(drop=True)
    y_test = y.loc[is_test].reset_index(drop=True)
    meta_train = meta.loc[~is_test].reset_index(drop=True)
    meta_test = meta.loc[is_test].reset_index(drop=True)

    n_train_races = meta_train[["Year", "RoundNumber"]].drop_duplicates().shape[0]
    n_test_races = meta_test[["Year", "RoundNumber"]].drop_duplicates().shape[0]
    n_test_circuits = meta_test[stratify_by].nunique()
    test_circuits_set = set(meta_test[stratify_by].unique())
    train_circuits_set = set(meta_train[stratify_by].unique())
    leak_check = test_circuits_set - train_circuits_set

    logger.info(
        "Stratified race-level split: %d train races / %d test races "
        "(%d / %d laps, %.1f%% test)",
        n_train_races, n_test_races,
        len(X_train), len(X_test),
        100.0 * len(X_test) / max(len(X), 1),
    )
    logger.info(
        "Coverage: %d circuits total, %d in test, %d singletons forced to train",
        n_circuits, n_test_circuits, n_singletons,
    )
    if leak_check:
        # Should never happen with our stratification logic, but guard
        # against future changes that break the invariant.
        logger.warning(
            "Test circuits with NO training data: %s", sorted(leak_check)
        )

    return X_train, X_test, y_train, y_test, meta_train, meta_test