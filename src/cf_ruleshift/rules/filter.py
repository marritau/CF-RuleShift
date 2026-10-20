from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import sparse

from .representation import Rule, deduplicate_rules


@dataclass(frozen=True)
class RuleFilterResult:
    rules: list[Rule]
    supports: np.ndarray
    removed: dict[str, int]


def filter_rules(
    rules: list[Rule],
    matrix: np.ndarray | sparse.spmatrix,
    min_support: float,
    max_support: float,
    max_conditions: int,
) -> RuleFilterResult:
    if not 0 <= min_support < max_support <= 1:
        raise ValueError("Support bounds must satisfy 0 <= min < max <= 1")

    removed = {
        "syntactic_duplicate": 0,
        "activation_duplicate": 0,
        "too_long": 0,
        "contradictory": 0,
        "support": 0,
    }
    deduplicated = deduplicate_rules(rules)
    removed["syntactic_duplicate"] = len(rules) - len(deduplicated)
    by_activation: dict[bytes, tuple[Rule, float]] = {}
    for rule in deduplicated:
        if rule.length > max_conditions:
            removed["too_long"] += 1
            continue
        if rule.is_contradictory():
            removed["contradictory"] += 1
            continue
        activation = rule.evaluate(matrix)
        support = float(activation.mean())
        if support < min_support or support > max_support:
            removed["support"] += 1
            continue
        activation_key = np.packbits(activation).tobytes()
        existing = by_activation.get(activation_key)
        if existing is None:
            by_activation[activation_key] = (rule, support)
            continue
        removed["activation_duplicate"] += 1
        existing_rule = existing[0]
        if (rule.length, str(rule), rule.source) < (
            existing_rule.length,
            str(existing_rule),
            existing_rule.source,
        ):
            by_activation[activation_key] = (rule, support)
    kept = [item[0] for item in by_activation.values()]
    supports = [item[1] for item in by_activation.values()]
    return RuleFilterResult(kept, np.asarray(supports, dtype=float), removed)
