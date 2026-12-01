from __future__ import annotations

import importlib.metadata
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import pandas as pd

from .cross_fitting import TeacherPredictionBundle


TEACHER_COMPARISON_FIELDS = (
    "type",
    "model_version",
    "device",
    "n_estimators",
    "ignore_pretraining_limits",
    "max_context_rows",
    "prediction_batch_size",
    "cross_fitting_folds",
)


def teacher_config_signature(config: Mapping[str, object]) -> dict[str, object]:
    """Return the fields that must match across methods on one dataset."""

    defaults: dict[str, object] = {
        "type": "tabpfn",
        "model_version": "v3.5-fast",
        "device": "auto",
        "n_estimators": None,
        "ignore_pretraining_limits": False,
        "max_context_rows": None,
        "prediction_batch_size": None,
        "cross_fitting_folds": 3,
    }
    return {field: config.get(field, defaults[field]) for field in TEACHER_COMPARISON_FIELDS}


def validate_matching_teacher_configs(
    configs: Mapping[str, Mapping[str, object]],
) -> dict[str, object]:
    """Fail when methods would compare students trained by different teachers."""

    signatures = {name: teacher_config_signature(config) for name, config in configs.items()}
    if not signatures:
        raise ValueError("At least one teacher configuration is required")
    reference_name, reference = next(iter(signatures.items()))
    mismatches = {
        name: signature
        for name, signature in signatures.items()
        if signature != reference
    }
    if mismatches:
        names = ", ".join([reference_name, *mismatches])
        raise ValueError(f"Teacher configurations do not match across methods: {names}")
    return reference


def teacher_metadata(
    teacher_config: Mapping[str, object],
    predictions: TeacherPredictionBundle,
) -> dict[str, object]:
    """Build the method-independent audit record for a teacher run."""

    teacher_type = str(teacher_config.get("type", "tabpfn"))
    try:
        package_version = (
            importlib.metadata.version("tabpfn") if teacher_type == "tabpfn" else None
        )
    except importlib.metadata.PackageNotFoundError:
        package_version = None
    return {
        "type": teacher_type,
        "package_version": package_version,
        "model_version": teacher_config.get("model_version", "v3.5-fast"),
        "device": teacher_config.get("device", "auto"),
        "n_estimators": teacher_config.get("n_estimators"),
        "cross_fitting_folds": teacher_config.get("cross_fitting_folds", 3),
        "ignore_pretraining_limits": bool(
            teacher_config.get("ignore_pretraining_limits", False)
        ),
        "max_context_rows": teacher_config.get("max_context_rows"),
        "prediction_batch_size": teacher_config.get("prediction_batch_size"),
        "training_predictions": "out_of_fold",
        "held_out_context": "training partition only, subject to context cap",
        "fold_context_rows_received": list(predictions.fold_context_rows_received),
        "fold_context_rows_used": list(predictions.fold_context_rows_used),
        "final_context_rows_received": predictions.final_context_rows_received,
        "final_context_rows_used": predictions.final_context_rows_used,
        "cross_fitting_seconds": predictions.cross_fitting_seconds,
        "held_out_fit_predict_seconds": predictions.held_out_fit_predict_seconds,
        "total_teacher_seconds": predictions.total_teacher_seconds,
    }


def write_teacher_prediction_tables(
    output_dir: Path,
    predictions: TeacherPredictionBundle,
    *,
    train_row_indices: Sequence[object],
    train_labels: np.ndarray,
    held_out_row_indices: Mapping[str, Sequence[object]],
    held_out_labels: Mapping[str, np.ndarray],
) -> None:
    """Write one stable prediction-table schema for every transfer method."""

    output_dir.mkdir(parents=True, exist_ok=True)
    n_train = predictions.train_oof.size
    if len(train_row_indices) != n_train or len(train_labels) != n_train:
        raise ValueError("Train indices, labels, and teacher predictions must align")
    pd.DataFrame(
        {
            "row_index": train_row_indices,
            "y_true": np.asarray(train_labels),
            "teacher_probability": predictions.train_oof,
            "cross_fit_fold": predictions.fold_ids,
        }
    ).to_csv(output_dir / "teacher_predictions_train_oof.csv", index=False)

    if set(predictions.held_out) != set(held_out_row_indices):
        raise ValueError("Held-out prediction and row-index partitions must match")
    if set(predictions.held_out) != set(held_out_labels):
        raise ValueError("Held-out prediction and label partitions must match")
    for partition, probability in predictions.held_out.items():
        indices = held_out_row_indices[partition]
        labels = np.asarray(held_out_labels[partition])
        if len(indices) != probability.size or labels.size != probability.size:
            raise ValueError(f"Held-out partition {partition!r} is misaligned")
        pd.DataFrame(
            {
                "row_index": indices,
                "y_true": labels,
                "teacher_probability": probability,
            }
        ).to_csv(output_dir / f"teacher_predictions_{partition}.csv", index=False)
