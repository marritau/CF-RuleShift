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

