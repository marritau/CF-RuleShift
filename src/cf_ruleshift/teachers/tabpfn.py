from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np
from scipy import sparse
from sklearn.model_selection import StratifiedShuffleSplit

from .protocol import TeacherFactory


def _dense_float32(features: Any) -> np.ndarray:
    dense = features.toarray() if sparse.issparse(features) else np.asarray(features)
    return np.asarray(dense, dtype=np.float32)


class TabPFNTeacher:
    """Lazy local TabPFN adapter implementing the project teacher protocol."""

    def __init__(
        self,
        *,
        random_state: int,
        device: str = "auto",
        model_version: str = "v3.5-fast",
        n_estimators: int | None = None,
        ignore_pretraining_limits: bool = False,
        max_context_rows: int | None = None,
        prediction_batch_size: int | None = None,
    ) -> None:
        self.random_state = int(random_state)
        self.device = str(device)
        self.model_version = str(model_version)
        self.n_estimators = None if n_estimators is None else int(n_estimators)
        self.ignore_pretraining_limits = bool(ignore_pretraining_limits)
        self.max_context_rows = (
            None if max_context_rows is None else int(max_context_rows)
        )
        self.prediction_batch_size = (
            None if prediction_batch_size is None else int(prediction_batch_size)
        )
        if self.max_context_rows is not None and self.max_context_rows < 2:
            raise ValueError("max_context_rows must be at least two")
        if self.prediction_batch_size is not None and self.prediction_batch_size < 1:
            raise ValueError("prediction_batch_size must be positive")

    def _build_model(self):
        cache_root = (Path("outputs") / ".cache").resolve()
        os.environ.setdefault("SKB_DATA_DIRECTORY", str(cache_root / "skrub"))
        os.environ.setdefault(
            "TABPFN_MODEL_CACHE_DIR", str(cache_root / "tabpfn")
        )
        try:
            from tabpfn import TabPFNClassifier
        except ImportError as error:
            raise RuntimeError(
                "TabPFN is required for transfer runs. "
                "Install the project with the 'tabpfn' extra."
            ) from error

        kwargs: dict[str, Any] = {
            "device": self.device,
            "random_state": self.random_state,
            "ignore_pretraining_limits": self.ignore_pretraining_limits,
        }
        if self.n_estimators is not None:
            kwargs["n_estimators"] = self.n_estimators

        if self.model_version in {"default", "v3.5"}:
            return TabPFNClassifier(**kwargs)
        try:
            from tabpfn.constants import ModelVersion

            version = {
                "v3.5-fast": ModelVersion.V3_5_FAST,
                "v3": ModelVersion.V3,
                "v2": ModelVersion.V2,
            }[self.model_version]
            return TabPFNClassifier.create_default_for_version(version, **kwargs)
        except (ImportError, AttributeError, KeyError, TypeError) as error:
            raise RuntimeError(
                f"Installed TabPFN does not support model version "
                f"{self.model_version!r}"
            ) from error

    def fit(self, features: Any, labels: np.ndarray) -> "TabPFNTeacher":
        target = np.asarray(labels, dtype=int)
        self.n_context_rows_received_ = int(target.size)
        if self.max_context_rows is not None and target.size > self.max_context_rows:
            splitter = StratifiedShuffleSplit(
                n_splits=1,
                train_size=self.max_context_rows,
                random_state=self.random_state,
            )
            selected, _ = next(splitter.split(np.zeros(target.size), target))
            features = features[selected]
            target = target[selected]
        dense = _dense_float32(features)
        self.n_context_rows_used_ = int(target.size)
        self.model_ = self._build_model()
        self.model_.fit(dense, target)
        return self

    def predict_proba(self, features: Any) -> np.ndarray:
        if self.prediction_batch_size is None:
            return np.asarray(
                self.model_.predict_proba(_dense_float32(features)), dtype=float
            )
        batches = [
            self.model_.predict_proba(
                _dense_float32(features[start : start + self.prediction_batch_size])
            )
            for start in range(0, features.shape[0], self.prediction_batch_size)
        ]
        return np.asarray(np.vstack(batches), dtype=float)


def build_tabpfn_factory(config: dict[str, Any]) -> TeacherFactory:
    """Build a fresh-model factory from a transfer-method configuration."""

    def factory(seed: int) -> TabPFNTeacher:
        return TabPFNTeacher(
            random_state=seed,
            device=str(config.get("device", "auto")),
            model_version=str(config.get("model_version", "v3.5-fast")),
            n_estimators=config.get("n_estimators"),
            ignore_pretraining_limits=bool(
                config.get("ignore_pretraining_limits", False)
            ),
            max_context_rows=config.get("max_context_rows"),
            prediction_batch_size=config.get("prediction_batch_size"),
        )

    return factory
