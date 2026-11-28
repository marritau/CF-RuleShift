from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd


POSITIVE_TARGETS = {"true", "1", "yes", "y"}
NEGATIVE_TARGETS = {"false", "0", "no", "n"}


def _normalise_binary_target(series: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(series):
        return series.astype("int8")
    if pd.api.types.is_numeric_dtype(series):
        values = set(series.dropna().unique().tolist())
        if not values.issubset({0, 1}):
            raise ValueError(f"Revenue must be binary; found {sorted(values)}")
        return series.astype("int8")

    normalised = series.astype("string").str.strip().str.lower()
    unknown = set(normalised.dropna().unique()) - POSITIVE_TARGETS - NEGATIVE_TARGETS
    if unknown:
        raise ValueError(f"Unrecognised Revenue values: {sorted(unknown)}")
    mapping = {value: 1 for value in POSITIVE_TARGETS} | {
        value: 0 for value in NEGATIVE_TARGETS
    }
    return normalised.map(mapping).astype("int8")


def load_online_shoppers(
    path: str | Path,
    target: str = "Revenue",
    drop_exact_duplicates: bool = True,
) -> pd.DataFrame:
    """Load and validate the Online Shoppers Purchasing Intention CSV."""
    csv_path = Path(path)
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {csv_path}. Place the CSV there or update the config."
        )
    frame = pd.read_csv(csv_path)
    if frame.empty:
        raise ValueError("Dataset is empty")
    if target not in frame.columns:
        raise ValueError(f"Target column {target!r} is missing")
    frame = frame.copy()
    frame[target] = _normalise_binary_target(frame[target])
    if frame[target].isna().any():
        raise ValueError("Target contains missing values")
    duplicate_rows = int(frame.duplicated().sum())
    if drop_exact_duplicates:
        frame = frame.drop_duplicates().reset_index(drop=True)
    frame.attrs["source_rows"] = int(len(frame) + (duplicate_rows if drop_exact_duplicates else 0))
    frame.attrs["removed_exact_duplicates"] = (
        duplicate_rows if drop_exact_duplicates else 0
    )
    return frame


def summarise_dataset(
    frame: pd.DataFrame, target: str, excluded_columns: list[str] | None = None
) -> dict[str, Any]:
    """Return serialisable characteristics used by the experimental report."""
    return {
        "dataset": frame.attrs.get("dataset", "online_shoppers"),
        "source_rows": int(frame.attrs.get("source_rows", len(frame))),
        "pre_sampling_rows": int(frame.attrs.get("pre_sampling_rows", len(frame))),
        "sampling_strategy": frame.attrs.get("sampling_strategy"),
        "n_rows": int(len(frame)),
        "n_features": int(
            frame.shape[1] - 1 - len([c for c in (excluded_columns or []) if c in frame])
        ),
        "target": target,
        "positive_rate": float(frame[target].mean()),
        "duplicate_rows": int(frame.duplicated().sum()),
        "removed_exact_duplicates": int(
            frame.attrs.get("removed_exact_duplicates", 0)
        ),
        "missing_values": {key: int(value) for key, value in frame.isna().sum().items()},
        "dtypes": {column: str(dtype) for column, dtype in frame.dtypes.items()},
        "unique_values": {
            column: int(frame[column].nunique(dropna=True)) for column in frame.columns
        },
    }
