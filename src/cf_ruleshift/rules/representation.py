from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable

import numpy as np
from scipy import sparse


@dataclass(frozen=True, order=True)
class Condition:
    feature_index: int
    feature_name: str
    operator: str
    threshold: float

    def __post_init__(self) -> None:
        if self.operator not in {"<", "<=", ">", ">="}:
            raise ValueError(f"Unsupported operator: {self.operator}")

    def evaluate(self, matrix: np.ndarray | sparse.spmatrix) -> np.ndarray:
        if sparse.issparse(matrix):
            values = matrix.getcol(self.feature_index).toarray().ravel()
        else:
            values = np.asarray(matrix)[:, self.feature_index]
        operations = {
            "<": values < self.threshold,
            "<=": values <= self.threshold,
            ">": values > self.threshold,
            ">=": values >= self.threshold,
        }
        return operations[self.operator]

    def signature(self) -> tuple[int, str, float]:
        return (self.feature_index, self.operator, round(float(self.threshold), 12))

    def __str__(self) -> str:
        return f"{self.feature_name} {self.operator} {self.threshold:.6g}"


@dataclass(frozen=True)
class Rule:
    conditions: tuple[Condition, ...]
    source: str
    tree_index: int | None = None
    node_index: int | None = None
    metadata: dict[str, object] = field(default_factory=dict, compare=False, hash=False)

    def __post_init__(self) -> None:
        if not self.conditions:
            raise ValueError("A rule must contain at least one condition")

    @property
    def length(self) -> int:
        return len(self.conditions)

    def evaluate(self, matrix: np.ndarray | sparse.spmatrix) -> np.ndarray:
        result = np.ones(matrix.shape[0], dtype=bool)
        for condition in self.conditions:
            result &= condition.evaluate(matrix)
        return result.astype(np.int8)

    def signature(self) -> tuple[tuple[int, str, float], ...]:
        return tuple(sorted(condition.signature() for condition in self.conditions))

    def is_contradictory(self) -> bool:
        bounds: dict[int, dict[str, float]] = {}
        for condition in self.conditions:
            feature = bounds.setdefault(
                condition.feature_index, {"lower": -np.inf, "upper": np.inf}
            )
            if condition.operator in {">", ">="}:
                feature["lower"] = max(feature["lower"], condition.threshold)
            else:
                feature["upper"] = min(feature["upper"], condition.threshold)
        return any(bound["lower"] >= bound["upper"] for bound in bounds.values())

    def __str__(self) -> str:
        return " AND ".join(str(condition) for condition in self.conditions)


def deduplicate_rules(rules: Iterable[Rule]) -> list[Rule]:
    unique: dict[tuple[tuple[int, str, float], ...], Rule] = {}
    for rule in rules:
        unique.setdefault(rule.signature(), rule)
    return list(unique.values())
