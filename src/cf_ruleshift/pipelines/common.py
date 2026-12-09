from __future__ import annotations

import json
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy import sparse
from sklearn.ensemble import ExtraTreesClassifier

from cf_ruleshift.config import load_config
from cf_ruleshift.data import (
    DatasetSplits,
    build_preprocessor,
    default_categorical_columns,
    load_configured_dataset,
    make_stratified_splits,
    make_temporal_splits,
    summarise_dataset,
)
from cf_ruleshift.rules import (
    RuleFilterResult,
    RuleTransformer,
    deduplicate_rules,
    extract_extratrees_rules,
    extract_xgboost_rules,
    filter_rules,
)


PARTITIONS = ("train", "validation", "calibration", "test")


def write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")


@dataclass(frozen=True)
class PreparedExperiment:
    """Shared, leakage-controlled inputs used by every transfer method."""

    config: dict[str, Any]
    seed: int
    output_dir: Path
    target: str
    splits: DatasetSplits
    labels: dict[str, np.ndarray]
    features: dict[str, Any]
    feature_names: np.ndarray
    preprocessor: Any
    started_at: float

    def __post_init__(self) -> None:
        required = set(PARTITIONS)
        if set(self.labels) != required or set(self.features) != required:
            raise ValueError(f"Prepared experiment requires partitions {sorted(required)}")
        for name in PARTITIONS:
            if self.features[name].shape[0] != self.labels[name].size:
                raise ValueError(f"Feature and label row counts differ for {name}")


@dataclass(frozen=True)
class RuleMatrixBundle:
    """A fixed candidate dictionary and its matrices for all data partitions."""

    filtered: RuleFilterResult
    transformer: RuleTransformer
    matrices: dict[str, sparse.csr_matrix]
    raw_rule_count: int
    raw_source_counts: dict[str, int]
    unique_rule_count: int
    unique_source_counts: dict[str, int]
    generation_seconds: float

    def __post_init__(self) -> None:
        if set(self.matrices) != set(PARTITIONS):
            raise ValueError(f"Rule matrices require partitions {sorted(PARTITIONS)}")
        expected_columns = len(self.filtered.rules)
        for name in PARTITIONS:
            if self.matrices[name].shape[1] != expected_columns:
                raise ValueError(
                    f"Rule matrix for {name} has {self.matrices[name].shape[1]} columns; "
                    f"expected {expected_columns}"
                )


def prepare_experiment(config_path: str | Path) -> PreparedExperiment:
    """Load, split, and preprocess data without exposing held-out information."""

    return prepare_experiment_config(load_config(config_path))


def prepare_experiment_config(config: dict[str, Any]) -> PreparedExperiment:
    """Prepare an explicit configuration using the same baseline data protocol."""

    started_at = time.perf_counter()
    seed = int(config["project"]["random_seed"])
    output_dir = Path(config["project"]["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    data_config = config["data"]
    target = str(data_config["target"])
    frame = load_configured_dataset(data_config)
    excluded_columns = list(data_config.get("excluded_columns", []))
    split_config = dict(data_config["split"])
    split_strategy = split_config.pop("strategy", "stratified")
    time_column = split_config.pop("time_column", None)
    if time_column and time_column not in excluded_columns:
        excluded_columns.append(time_column)

    write_json(
        output_dir / "data_summary.json",
        summarise_dataset(frame, target, excluded_columns=excluded_columns),
    )
    if split_strategy == "stratified":
        splits = make_stratified_splits(frame, target, split_config, seed)
    elif split_strategy == "temporal":
        if not time_column:
            raise ValueError("Temporal split requires data.split.time_column")
        splits = make_temporal_splits(frame, target, split_config, time_column)
    else:
        raise ValueError(f"Unsupported split strategy: {split_strategy}")
    write_json(output_dir / "split_indices.json", splits.indices())

    drop_columns = [target, *excluded_columns]
    raw_features = {
        name: getattr(splits, name).drop(columns=drop_columns)
        for name in PARTITIONS
    }
    labels = {
        name: getattr(splits, name)[target].to_numpy()
        for name in PARTITIONS
    }

    dataset_name = str(data_config.get("dataset", "online_shoppers"))
    configured_categorical = data_config.get("categorical_columns")
    categorical_columns = (
        default_categorical_columns(dataset_name, raw_features["train"])
        if configured_categorical in (None, "auto")
        else configured_categorical
    )
    preprocessor = build_preprocessor(
        raw_features["train"],
        categorical_columns=categorical_columns,
        max_categories=data_config.get("max_categories"),
    )
    transformed = {
        "train": preprocessor.fit_transform(raw_features["train"]),
    }
    for name in PARTITIONS[1:]:
        transformed[name] = preprocessor.transform(raw_features[name])

    return PreparedExperiment(
        config=config,
        seed=seed,
        output_dir=output_dir,
        target=target,
        splits=splits,
        labels=labels,
        features=transformed,
        feature_names=preprocessor.get_feature_names_out(),
        preprocessor=preprocessor,
        started_at=started_at,
    )


def build_baseline_rule_matrices(experiment: PreparedExperiment) -> RuleMatrixBundle:
    """Generate the label-derived rule representation shared by baseline-like methods."""

    rules_config = experiment.config["rules"]
    extra_config = rules_config["generators"]["extratrees"]
    if not extra_config.get("enabled", True):
        raise ValueError("The baseline rule representation requires ExtraTrees")

    started_at = time.perf_counter()
    generator = ExtraTreesClassifier(
        n_estimators=int(extra_config["n_estimators"]),
        max_depth=int(extra_config["max_depth"]),
        min_samples_leaf=int(extra_config["min_samples_leaf"]),
        class_weight=extra_config.get("class_weight"),
        random_state=experiment.seed,
        n_jobs=-1,
    )
    generator.fit(experiment.features["train"], experiment.labels["train"])
    candidates = extract_extratrees_rules(
        generator,
        experiment.feature_names,
        int(rules_config["max_conditions"]),
    )

    xgb_config = rules_config["generators"].get("xgboost", {})
    if xgb_config.get("enabled", False):
        try:
            from xgboost import XGBClassifier
        except ImportError as error:
            raise RuntimeError(
                "XGBoost rule generation is enabled but xgboost is not installed. "
                "Install the project with the xgboost extra."
            ) from error
        train_labels = experiment.labels["train"]
        positive = max(int(train_labels.sum()), 1)
        negative = max(int(len(train_labels) - train_labels.sum()), 1)
        xgb_model = XGBClassifier(
            n_estimators=int(xgb_config["n_estimators"]),
            max_depth=int(xgb_config["max_depth"]),
            learning_rate=float(xgb_config["learning_rate"]),
            min_child_weight=float(xgb_config["min_child_weight"]),
            subsample=float(xgb_config["subsample"]),
            colsample_bytree=float(xgb_config["colsample_bytree"]),
            scale_pos_weight=negative / positive,
            objective="binary:logistic",
            eval_metric="logloss",
            random_state=experiment.seed,
            n_jobs=-1,
        )
        # XGBoost treats implicit sparse zeros as missing values. One-hot zeros
        # are real values, so dense input preserves the intended rule semantics.
        train_features = experiment.features["train"]
        xgb_train = train_features.toarray() if sparse.issparse(train_features) else train_features
        xgb_model.fit(xgb_train, train_labels)
        candidates.extend(
            extract_xgboost_rules(
                xgb_model.get_booster(),
                experiment.feature_names,
                int(rules_config["max_conditions"]),
            )
        )

    raw_source_counts = dict(Counter(rule.source for rule in candidates))
    syntactically_unique = deduplicate_rules(candidates)
    unique_source_counts = dict(Counter(rule.source for rule in syntactically_unique))
    filtered = filter_rules(
        candidates,
        experiment.features["train"],
        float(rules_config["min_support"]),
        float(rules_config["max_support"]),
        int(rules_config["max_conditions"]),
    )
    transformer = RuleTransformer(filtered.rules)
    matrices = {
        name: transformer.transform(experiment.features[name])
        for name in PARTITIONS
    }
    return RuleMatrixBundle(
        filtered=filtered,
        transformer=transformer,
        matrices=matrices,
        raw_rule_count=len(candidates),
        raw_source_counts=raw_source_counts,
        unique_rule_count=len(syntactically_unique),
        unique_source_counts=unique_source_counts,
        generation_seconds=time.perf_counter() - started_at,
    )
