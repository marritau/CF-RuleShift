from __future__ import annotations

import time
from collections import Counter
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
from scipy import sparse
from sklearn.ensemble import ExtraTreesRegressor

from cf_ruleshift.pipelines.common import PARTITIONS, PreparedExperiment, RuleMatrixBundle
from cf_ruleshift.rules import (
    RuleFilterResult,
    RuleTransformer,
    extract_extratrees_rules,
    extract_xgboost_rules,
    filter_rules,
)


@dataclass(frozen=True)
class StructuralPoolDiagnostics:
    label_rules_entering_merge: int
    teacher_raw_rules: int
    teacher_raw_by_source: dict[str, int]
    common_filtered_rules: int
    common_filtered_by_source: dict[str, int]
    added_teacher_rules_after_filtering: int


def _teacher_auxiliary_rules(
    experiment: PreparedExperiment,
    teacher_probability: np.ndarray,
    config: dict[str, Any],
) -> list:
    """Fit shallow regressors to OOF teacher probabilities and extract paths."""

    targets = np.asarray(teacher_probability, dtype=float).ravel()
    if targets.size != experiment.labels["train"].size:
        raise ValueError("Teacher targets and training rows have incompatible sizes")
    if not np.all(np.isfinite(targets)) or np.any((targets < 0) | (targets > 1)):
        raise ValueError("Teacher probabilities must be finite and lie in [0, 1]")

    rules: list = []
    extra_config = config["generators"]["extratrees"]
    if extra_config.get("enabled", True):
        extra = ExtraTreesRegressor(
            n_estimators=int(extra_config["n_estimators"]),
            max_depth=int(extra_config["max_depth"]),
            min_samples_leaf=int(extra_config["min_samples_leaf"]),
            random_state=experiment.seed,
            n_jobs=-1,
        )
        extra.fit(experiment.features["train"], targets)
        rules.extend(
            replace(rule, source="teacher_extratrees")
            for rule in extract_extratrees_rules(
                extra,
                experiment.feature_names,
                int(config["max_conditions"]),
            )
        )

    xgb_config = config["generators"].get("xgboost", {})
    if xgb_config.get("enabled", False):
        try:
            from xgboost import XGBRegressor
        except ImportError as error:
            raise RuntimeError("XGBoost is required for teacher-guided rule generation") from error
        model = XGBRegressor(
            n_estimators=int(xgb_config["n_estimators"]),
            max_depth=int(xgb_config["max_depth"]),
            learning_rate=float(xgb_config["learning_rate"]),
            min_child_weight=float(xgb_config["min_child_weight"]),
            subsample=float(xgb_config["subsample"]),
            colsample_bytree=float(xgb_config["colsample_bytree"]),
            objective="reg:squarederror",
            random_state=experiment.seed,
            n_jobs=-1,
        )
        features = experiment.features["train"]
        dense = features.toarray() if sparse.issparse(features) else features
        model.fit(dense, targets)
        rules.extend(
            replace(rule, source="teacher_xgboost")
            for rule in extract_xgboost_rules(
                model.get_booster(),
                experiment.feature_names,
                int(config["max_conditions"]),
            )
        )
    return rules


def build_teacher_guided_rule_matrices(
    experiment: PreparedExperiment,
    baseline_bundle: RuleMatrixBundle,
    teacher_probability: np.ndarray,
    structural_config: dict[str, Any],
) -> tuple[RuleMatrixBundle, StructuralPoolDiagnostics]:
    """Merge label-derived and teacher-derived rules, then filter once jointly."""

    started = time.perf_counter()
    strategy = structural_config.get("strategy", "auxiliary_pool")
    if strategy != "auxiliary_pool":
        raise ValueError(f"Unsupported structural strategy: {strategy}")
    auxiliary = _teacher_auxiliary_rules(
        experiment, teacher_probability, structural_config
    )
    label_rules = list(baseline_bundle.filtered.rules)
    merged = [*label_rules, *auxiliary]
    filtered = filter_rules(
        merged,
        experiment.features["train"],
        float(structural_config["min_support"]),
        float(structural_config["max_support"]),
        int(structural_config["max_conditions"]),
    )
    transformer = RuleTransformer(filtered.rules)
    matrices = {
        name: transformer.transform(experiment.features[name])
        for name in PARTITIONS
    }
    filtered_sources = dict(Counter(rule.source for rule in filtered.rules))
    teacher_sources = dict(Counter(rule.source for rule in auxiliary))
    diagnostics = StructuralPoolDiagnostics(
        label_rules_entering_merge=len(label_rules),
        teacher_raw_rules=len(auxiliary),
        teacher_raw_by_source=teacher_sources,
        common_filtered_rules=len(filtered.rules),
        common_filtered_by_source=filtered_sources,
        added_teacher_rules_after_filtering=sum(
            count for source, count in filtered_sources.items() if source.startswith("teacher_")
        ),
    )
    bundle = RuleMatrixBundle(
        filtered=filtered,
        transformer=transformer,
        matrices=matrices,
        raw_rule_count=len(merged),
        raw_source_counts=dict(Counter(rule.source for rule in merged)),
        unique_rule_count=len(merged) - filtered.removed["syntactic_duplicate"],
        unique_source_counts=dict(Counter(rule.source for rule in merged)),
        generation_seconds=baseline_bundle.generation_seconds
        + (time.perf_counter() - started),
    )
    return bundle, diagnostics


def build_length_matched_structural_control(
    experiment: PreparedExperiment,
    baseline_bundle: RuleMatrixBundle,
    structural_bundle: RuleMatrixBundle,
) -> RuleMatrixBundle:
    """Create a teacher-guided pool with the baseline length histogram.

    Within every rule length, teacher-derived candidates are retained first and
    remaining slots are filled by label-derived rules. Thus candidate count and
    length distribution match the baseline while candidate identity may change.
    This is a capacity control, not the primary structural variant.
    """
    baseline_counts = Counter(rule.length for rule in baseline_bundle.filtered.rules)
    rules = structural_bundle.filtered.rules
    supports = structural_bundle.filtered.supports
    selected_indices: list[int] = []
    for length, target_count in sorted(baseline_counts.items()):
        eligible = [index for index, rule in enumerate(rules) if rule.length == length]
        teacher = [index for index in eligible if rules[index].source.startswith("teacher_")]
        label = [index for index in eligible if not rules[index].source.startswith("teacher_")]
        chosen = teacher[:target_count]
        chosen.extend(label[: max(0, target_count - len(chosen))])
        if len(chosen) != target_count:
            raise RuntimeError(
                f"Cannot match baseline capacity for rule length {length}: "
                f"required {target_count}, found {len(chosen)}"
            )
        selected_indices.extend(chosen)
    selected_indices.sort()
    selected_rules = [rules[index] for index in selected_indices]
    selected_supports = supports[selected_indices]
    filtered = RuleFilterResult(
        rules=selected_rules,
        supports=np.asarray(selected_supports, dtype=float),
        removed={"capacity_control_excluded": len(rules) - len(selected_rules)},
    )
    transformer = RuleTransformer(selected_rules)
    matrices = {
        name: transformer.transform(experiment.features[name]) for name in PARTITIONS
    }
    return RuleMatrixBundle(
        filtered=filtered,
        transformer=transformer,
        matrices=matrices,
        raw_rule_count=structural_bundle.raw_rule_count,
        raw_source_counts=structural_bundle.raw_source_counts,
        unique_rule_count=structural_bundle.unique_rule_count,
        unique_source_counts=structural_bundle.unique_source_counts,
        generation_seconds=structural_bundle.generation_seconds,
    )
