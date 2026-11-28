from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


@dataclass(frozen=True)
class DatasetSplits:
    train: pd.DataFrame
    validation: pd.DataFrame
    calibration: pd.DataFrame
    test: pd.DataFrame

    def indices(self) -> dict[str, list[int]]:
        return {
            name: getattr(self, name).index.astype(int).tolist()
            for name in ("train", "validation", "calibration", "test")
        }


def make_stratified_splits(
    frame: pd.DataFrame,
    target: str,
    fractions: dict[str, float],
    random_state: int,
) -> DatasetSplits:
    """Create disjoint train/validation/calibration/test partitions."""
    required = {"train", "validation", "calibration", "test"}
    if set(fractions) != required:
        raise ValueError(f"Split fractions must have keys {sorted(required)}")
    if not np.isclose(sum(fractions.values()), 1.0):
        raise ValueError("Split fractions must sum to 1")
    if any(value <= 0 for value in fractions.values()):
        raise ValueError("Every split fraction must be positive")

    development, test = train_test_split(
        frame,
        test_size=fractions["test"],
        stratify=frame[target],
        random_state=random_state,
    )
    calibration_fraction = fractions["calibration"] / (1.0 - fractions["test"])
    development, calibration = train_test_split(
        development,
        test_size=calibration_fraction,
        stratify=development[target],
        random_state=random_state + 1,
    )
    validation_fraction = fractions["validation"] / (
        fractions["train"] + fractions["validation"]
    )
    train, validation = train_test_split(
        development,
        test_size=validation_fraction,
        stratify=development[target],
        random_state=random_state + 2,
    )
    return DatasetSplits(
        train=train.sort_index(),
        validation=validation.sort_index(),
        calibration=calibration.sort_index(),
        test=test.sort_index(),
    )


def make_temporal_splits(
    frame: pd.DataFrame,
    target: str,
    fractions: dict[str, float],
    time_column: str,
) -> DatasetSplits:
    """Create chronological partitions without splitting equal timestamps."""
    required = {"train", "validation", "calibration", "test"}
    if set(fractions) != required or not np.isclose(sum(fractions.values()), 1.0):
        raise ValueError("Temporal split requires train/validation/calibration/test summing to 1")
    if time_column not in frame:
        raise ValueError(f"Temporal split column is missing: {time_column}")
    if frame[time_column].isna().any():
        raise ValueError(f"Temporal split column contains missing values: {time_column}")

    ordered = frame.sort_values(time_column, kind="stable")
    times = ordered[time_column].to_numpy()
    cumulative = np.cumsum(
        [fractions["train"], fractions["validation"], fractions["calibration"]]
    )
    boundaries: list[int] = []
    previous = 0
    for fraction in cumulative:
        boundary = min(max(int(round(len(ordered) * fraction)), previous + 1), len(ordered) - 1)
        while boundary < len(ordered) and times[boundary] == times[boundary - 1]:
            boundary += 1
        boundaries.append(boundary)
        previous = boundary
    train = ordered.iloc[: boundaries[0]]
    validation = ordered.iloc[boundaries[0] : boundaries[1]]
    calibration = ordered.iloc[boundaries[1] : boundaries[2]]
    test = ordered.iloc[boundaries[2] :]
    parts = (train, validation, calibration, test)
    if any(part.empty or part[target].nunique() < 2 for part in parts):
        raise ValueError("Every temporal partition must be non-empty and contain both classes")
    return DatasetSplits(
        train=train,
        validation=validation,
        calibration=calibration,
        test=test,
    )
