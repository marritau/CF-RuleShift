from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .load_online_shoppers import load_online_shoppers


IEEE_CATEGORICAL_COLUMNS = (
    "ProductCD",
    "card1",
    "card2",
    "card3",
    "card4",
    "card5",
    "card6",
    "addr1",
    "addr2",
    "P_emaildomain",
    "R_emaildomain",
    *(f"M{i}" for i in range(1, 10)),
    "DeviceType",
    "DeviceInfo",
    *(f"id_{i:02d}" for i in range(12, 39)),
)


def _ensure_binary_numeric(frame: pd.DataFrame, target: str) -> pd.DataFrame:
    result = frame.copy()
    values = set(result[target].dropna().unique().tolist())
    if not values.issubset({0, 1, False, True}):
        raise ValueError(f"Target {target!r} is not binary: {sorted(values)}")
    if result[target].isna().any():
        raise ValueError(f"Target {target!r} contains missing values")
    result[target] = result[target].astype("int8")
    return result


def load_hotel_booking(path: str | Path, target: str = "is_canceled") -> pd.DataFrame:
    frame = pd.read_csv(path)
    if target not in frame:
        raise ValueError(f"Target {target!r} is missing")
    frame = _ensure_binary_numeric(frame, target)
    months = {
        month: number
        for number, month in enumerate(
            (
                "January",
                "February",
                "March",
                "April",
                "May",
                "June",
                "July",
                "August",
                "September",
                "October",
                "November",
                "December",
            ),
            start=1,
        )
    }
    frame["__split_time"] = pd.to_datetime(
        {
            "year": frame["arrival_date_year"],
            "month": frame["arrival_date_month"].map(months),
            "day": frame["arrival_date_day_of_month"],
        },
        errors="raise",
    )
    frame.attrs.update(
        source_rows=len(frame), removed_exact_duplicates=0, dataset="hotel_booking"
    )
    return frame


def load_ieee_cis(directory: str | Path, target: str = "isFraud") -> pd.DataFrame:
    root = Path(directory)
    transaction = pd.read_csv(root / "train_transaction.csv")
    identity = pd.read_csv(root / "train_identity.csv")
    frame = transaction.merge(
        identity, on="TransactionID", how="left", validate="one_to_one"
    )
    frame = _ensure_binary_numeric(frame, target)
    frame.attrs.update(source_rows=len(frame), removed_exact_duplicates=0, dataset="ieee_cis")
    return frame


def temporal_uniform_sample(
    frame: pd.DataFrame, time_column: str, max_rows: int | None
) -> pd.DataFrame:
    """Select reproducible evenly spaced rows while preserving the full time range."""
    if max_rows is None or len(frame) <= max_rows:
        return frame
    if max_rows < 4:
        raise ValueError("max_rows must be at least four")
    ordered = frame.sort_values(time_column, kind="stable")
    positions = np.linspace(0, len(ordered) - 1, num=max_rows, dtype=int)
    sampled = ordered.iloc[np.unique(positions)].copy()
    sampled.attrs.update(frame.attrs)
    sampled.attrs["sampling_strategy"] = "temporal_uniform"
    sampled.attrs["pre_sampling_rows"] = len(frame)
    return sampled


def load_configured_dataset(data_config: dict[str, Any]) -> pd.DataFrame:
    dataset = str(data_config.get("dataset", "online_shoppers"))
    target = str(data_config["target"])
    if dataset == "online_shoppers":
        frame = load_online_shoppers(
            data_config["path"],
            target,
            drop_exact_duplicates=bool(data_config.get("drop_exact_duplicates", True)),
        )
        frame.attrs["dataset"] = dataset
    elif dataset == "hotel_booking":
        frame = load_hotel_booking(data_config["path"], target)
    elif dataset == "ieee_cis":
        frame = load_ieee_cis(data_config["path"], target)
    else:
        raise ValueError(f"Unsupported dataset: {dataset}")

    sampling = data_config.get("sampling", {})
    strategy = sampling.get("strategy")
    if strategy is None:
        return frame
    if strategy != "temporal_uniform":
        raise ValueError(f"Unsupported sampling strategy: {strategy}")
    return temporal_uniform_sample(
        frame,
        str(data_config["split"]["time_column"]),
        int(sampling["max_rows"]),
    )


def default_categorical_columns(dataset: str, frame: pd.DataFrame) -> list[str]:
    if dataset == "ieee_cis":
        return [column for column in IEEE_CATEGORICAL_COLUMNS if column in frame]
    inferred = frame.select_dtypes(
        include=["object", "string", "category", "bool"]
    ).columns.tolist()
    if dataset == "hotel_booking":
        inferred.extend(column for column in ("agent", "company") if column in frame)
    return list(dict.fromkeys(inferred))
