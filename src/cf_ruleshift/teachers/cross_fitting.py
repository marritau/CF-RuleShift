from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.model_selection import StratifiedKFold

from .protocol import TeacherFactory


def _positive_probability(probabilities: np.ndarray) -> np.ndarray:
    values = np.asarray(probabilities, dtype=float)
    if values.ndim == 1:
        positive = values
    elif values.ndim == 2 and values.shape[1] == 2:
        positive = values[:, 1]
    else:
        raise ValueError("Teacher probabilities must have shape (n,) or (n, 2)")
    if not np.all(np.isfinite(positive)):
        raise ValueError("Teacher returned non-finite probabilities")
    if np.any((positive < 0.0) | (positive > 1.0)):
        raise ValueError("Teacher probabilities must lie in [0, 1]")
    return np.clip(positive, 1e-7, 1.0 - 1e-7)


@dataclass(frozen=True)
class TeacherPredictionBundle:
    """Teacher signals for student training and held-out evaluation."""

    train_oof: np.ndarray
    fold_ids: np.ndarray
    held_out: dict[str, np.ndarray]
    fold_context_rows_received: tuple[int, ...]
    fold_context_rows_used: tuple[int, ...]
    final_context_rows_received: int
    final_context_rows_used: int
    cross_fitting_seconds: float
    held_out_fit_predict_seconds: float
    total_teacher_seconds: float


def generate_teacher_predictions(
    factory: TeacherFactory,
    train_features: Any,
    train_labels: np.ndarray,
    held_out_features: dict[str, Any],
    *,
    cv_folds: int = 3,
    random_state: int = 42,
) -> TeacherPredictionBundle:
    """Generate leakage-controlled teacher probabilities.

    A fresh teacher is fitted for every fold, so each queried training row and
    its label are absent from the context used for its out-of-fold prediction.
    A final fresh teacher is fitted on all training rows only to predict the
    held-out validation, calibration, and test partitions.
    """

    started_at = time.perf_counter()
    labels = np.asarray(train_labels, dtype=int).ravel()
    if train_features.shape[0] != labels.size:
        raise ValueError("Teacher features and labels have incompatible sizes")
    if cv_folds < 2:
        raise ValueError("cv_folds must be at least two")
    if set(np.unique(labels)) != {0, 1}:
        raise ValueError("Teacher cross-fitting requires binary labels {0, 1}")
    class_counts = np.bincount(labels, minlength=2)
    if np.min(class_counts) < cv_folds:
        raise ValueError("Every class must contain at least cv_folds observations")

    splitter = StratifiedKFold(
        n_splits=cv_folds, shuffle=True, random_state=random_state
    )
    oof = np.empty(labels.size, dtype=float)
    fold_ids = np.full(labels.size, -1, dtype=int)
    fold_context_rows_received: list[int] = []
    fold_context_rows_used: list[int] = []
    for fold_id, (context_index, query_index) in enumerate(
        splitter.split(np.zeros(labels.size), labels)
    ):
        if np.intersect1d(context_index, query_index).size:
            raise RuntimeError("Teacher context and query rows overlap")
        teacher = factory(random_state + fold_id)
        teacher.fit(train_features[context_index], labels[context_index])
        fold_context_rows_received.append(
            int(getattr(teacher, "n_context_rows_received_", context_index.size))
        )
        fold_context_rows_used.append(
            int(getattr(teacher, "n_context_rows_used_", context_index.size))
        )
        oof[query_index] = _positive_probability(
            teacher.predict_proba(train_features[query_index])
        )
        fold_ids[query_index] = fold_id

    if np.any(fold_ids < 0):
        raise RuntimeError("Cross-fitting did not predict every training row")

    cross_fitting_seconds = time.perf_counter() - started_at
    held_out_started_at = time.perf_counter()
    final_teacher = factory(random_state + cv_folds)
    final_teacher.fit(train_features, labels)
    held_out = {
        name: _positive_probability(final_teacher.predict_proba(features))
        for name, features in held_out_features.items()
    }
    held_out_fit_predict_seconds = time.perf_counter() - held_out_started_at
    return TeacherPredictionBundle(
        train_oof=oof,
        fold_ids=fold_ids,
        held_out=held_out,
        fold_context_rows_received=tuple(fold_context_rows_received),
        fold_context_rows_used=tuple(fold_context_rows_used),
        final_context_rows_received=int(
            getattr(final_teacher, "n_context_rows_received_", labels.size)
        ),
        final_context_rows_used=int(
            getattr(final_teacher, "n_context_rows_used_", labels.size)
        ),
        cross_fitting_seconds=cross_fitting_seconds,
        held_out_fit_predict_seconds=held_out_fit_predict_seconds,
        total_teacher_seconds=time.perf_counter() - started_at,
    )
