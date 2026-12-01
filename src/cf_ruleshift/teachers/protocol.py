from __future__ import annotations

from typing import Any, Callable, Protocol

import numpy as np


class ProbabilityTeacher(Protocol):
    """Minimal interface required from an in-context probability teacher."""

    def fit(self, features: Any, labels: np.ndarray) -> "ProbabilityTeacher": ...

    def predict_proba(self, features: Any) -> np.ndarray: ...


TeacherFactory = Callable[[int], ProbabilityTeacher]
