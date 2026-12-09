from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Mapping

import numpy as np
import pandas as pd

PARTITIONS = ("train", "validation", "calibration", "test")


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_splits(candidate: Mapping, reference: Mapping) -> None:
    """Require exact row identity and ordering, not just equal split sizes."""
    if set(candidate) != set(PARTITIONS) or set(reference) != set(PARTITIONS):
        raise ValueError("All four partitions are required")
    seen: set[int] = set()
    for name in PARTITIONS:
        values = list(candidate[name])
        if not values or values != list(reference[name]):
            raise ValueError(f"Split indices or order differ: {name}")
        if len(set(values)) != len(values) or seen.intersection(values):
            raise ValueError(f"Duplicate or overlapping row indices: {name}")
        seen.update(values)


def validate_probability(values, expected_size: int) -> np.ndarray:
    probability = np.asarray(values, dtype=float)
    if probability.ndim != 1 or probability.size != expected_size:
        raise ValueError("Probability shape differs from expected rows")
    if not np.all(np.isfinite(probability)) or np.any((probability < 0) | (probability > 1)):
        raise ValueError("Probabilities must be finite and in [0, 1]")
    return probability


def aligned_predictions(path: Path, indices, labels, column: str) -> np.ndarray:
    frame = pd.read_csv(path, float_precision="round_trip")
    if not {"row_index", "y_true", column}.issubset(frame):
        raise ValueError(f"Prediction schema is incomplete: {path}")
    if not np.array_equal(frame.row_index.to_numpy(), np.asarray(indices)):
        raise ValueError(f"Prediction row indices or order differ: {path}")
    if not np.array_equal(frame.y_true.to_numpy(), np.asarray(labels)):
        raise ValueError(f"Prediction labels differ: {path}")
    return validate_probability(frame[column], len(indices))


def validate_reused_probabilities(reference, candidate) -> float:
    reference = np.asarray(reference)
    candidate = np.asarray(candidate)
    if reference.shape != candidate.shape:
        raise ValueError("Teacher cache shapes differ")
    difference = float(np.max(np.abs(reference - candidate)))
    # Legacy transfer branches reserialized default-pandas parsed CSV values.
    # Permit round-trip-level differences only, never meaningful probability changes.
    if not np.isfinite(difference) or difference > 1e-15:
        raise ValueError(f"Teacher cache probabilities differ: max_abs={difference}")
    return difference


def verify_preflight(path: Path) -> dict:
    record = read_json(path)
    if record.get("status") != "data_and_artifact_alignment_verified_no_model_training":
        raise ValueError("Preparation has not passed")
    for group in ("source_artifact_sha256", "raw_data_sha256", "source_code_sha256"):
        if not record.get(group):
            raise ValueError(f"Preparation misses {group}")
        for filename, expected in record[group].items():
            if file_sha256(Path(filename)) != expected:
                raise ValueError(f"Input changed since preparation: {filename}")
    return record


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))
