from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import expit
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedKFold


@dataclass(frozen=True)
class CalibrationCVResult:
    method: str
    log_loss: float


class ProbabilityCalibrator:
    """Select identity, Platt, or isotonic calibration by OOF log loss."""

    METHODS = ("identity", "platt", "isotonic")

    def __init__(self, cv_folds: int = 3, random_state: int = 42) -> None:
        if cv_folds < 2:
            raise ValueError("cv_folds must be at least two")
        self.cv_folds = int(cv_folds)
        self.random_state = int(random_state)

    @staticmethod
    def _fit_method(method: str, scores: np.ndarray, labels: np.ndarray):
        if method == "identity":
            return None
        if method == "platt":
            model = LogisticRegression(C=1e6, solver="lbfgs", max_iter=2000)
            return model.fit(scores.reshape(-1, 1), labels)
        if method == "isotonic":
            return IsotonicRegression(out_of_bounds="clip").fit(scores, labels)
        raise ValueError(f"Unknown calibration method: {method}")

    @staticmethod
    def _predict_method(method: str, model, scores: np.ndarray) -> np.ndarray:
        if method == "identity":
            return expit(scores)
        if method == "platt":
            return model.predict_proba(scores.reshape(-1, 1))[:, 1]
        if method == "isotonic":
            return np.asarray(model.predict(scores), dtype=float)
        raise ValueError(f"Unknown calibration method: {method}")

    def fit(self, scores: np.ndarray, labels: np.ndarray) -> "ProbabilityCalibrator":
        scores = np.asarray(scores, dtype=float).ravel()
        labels = np.asarray(labels, dtype=int).ravel()
        if scores.size != labels.size:
            raise ValueError("Calibration scores and labels have incompatible sizes")
        class_counts = np.bincount(labels, minlength=2)
        if np.min(class_counts) < self.cv_folds:
            raise ValueError("Every class must contain at least cv_folds observations")

        splitter = StratifiedKFold(
            n_splits=self.cv_folds, shuffle=True, random_state=self.random_state
        )
        results: list[CalibrationCVResult] = []
        for method in self.METHODS:
            oof_probability = np.empty(scores.size, dtype=float)
            for train_index, validation_index in splitter.split(scores, labels):
                model = self._fit_method(
                    method, scores[train_index], labels[train_index]
                )
                oof_probability[validation_index] = self._predict_method(
                    method, model, scores[validation_index]
                )
            results.append(
                CalibrationCVResult(
                    method=method,
                    log_loss=float(log_loss(labels, oof_probability, labels=[0, 1])),
                )
            )

        best = min(results, key=lambda item: (item.log_loss, self.METHODS.index(item.method)))
        self.method_ = best.method
        self.model_ = self._fit_method(self.method_, scores, labels)
        self.cv_results_ = {item.method: item.log_loss for item in results}
        return self

    def fit_fixed(
        self, scores: np.ndarray, labels: np.ndarray, *, method: str
    ) -> "ProbabilityCalibrator":
        """Fit one prespecified method without selecting among calibrators."""
        scores = np.asarray(scores, dtype=float).ravel()
        labels = np.asarray(labels, dtype=int).ravel()
        if scores.size != labels.size:
            raise ValueError("Calibration scores and labels have incompatible sizes")
        if method not in self.METHODS:
            raise ValueError(f"Unknown calibration method: {method}")
        self.method_ = method
        self.model_ = self._fit_method(method, scores, labels)
        self.cv_results_ = None
        return self

    def predict(self, scores: np.ndarray) -> np.ndarray:
        return self._predict_method(
            self.method_, self.model_, np.asarray(scores, dtype=float).ravel()
        )
