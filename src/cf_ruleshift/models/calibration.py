from __future__ import annotations

import numpy as np
from scipy.special import expit
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression


class ProbabilityCalibrator:
    """Fit one prespecified identity, Platt, or isotonic calibrator."""

    METHODS = ("identity", "platt", "isotonic")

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
        return self

    def predict(self, scores: np.ndarray) -> np.ndarray:
        return self._predict_method(
            self.method_, self.model_, np.asarray(scores, dtype=float).ravel()
        )
