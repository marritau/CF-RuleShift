from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.ensemble import ExtraTreesClassifier

from cf_ruleshift.config import load_config
from cf_ruleshift.data import (
    build_preprocessor,
    load_online_shoppers,
    make_stratified_splits,
    summarise_dataset,
)
from cf_ruleshift.evaluation import classification_metrics
from cf_ruleshift.models import SparseRuleLogisticBaseline
from cf_ruleshift.rules import (
    RuleTransformer,
    extract_extratrees_rules,
    extract_xgboost_rules,
    filter_rules,
)


def _write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")


def run(config_path: str | Path) -> None:
    total_start = time.perf_counter()
    config = load_config(config_path)
    seed = int(config["project"]["random_seed"])
    output_dir = Path(config["project"]["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    data_config = config["data"]
    target = data_config["target"]
    frame = load_online_shoppers(
        data_config["path"],
        target,
        drop_exact_duplicates=bool(data_config.get("drop_exact_duplicates", True)),
    )
    _write_json(output_dir / "data_summary.json", summarise_dataset(frame, target))
    splits = make_stratified_splits(frame, target, data_config["split"], seed)
    _write_json(output_dir / "split_indices.json", splits.indices())

    train_x = splits.train.drop(columns=[target])
    train_y = splits.train[target].to_numpy()
    validation_x = splits.validation.drop(columns=[target])
    validation_y = splits.validation[target].to_numpy()
    test_x = splits.test.drop(columns=[target])
    test_y = splits.test[target].to_numpy()

    preprocessor = build_preprocessor(
        train_x, categorical_columns=data_config.get("categorical_columns")
    )
    transformed_train = preprocessor.fit_transform(train_x)
    transformed_validation = preprocessor.transform(validation_x)
    transformed_test = preprocessor.transform(test_x)
    feature_names = preprocessor.get_feature_names_out()

    rules_config = config["rules"]
    extra_config = rules_config["generators"]["extratrees"]
    if not extra_config.get("enabled", True):
        raise ValueError("The current baseline pipeline requires ExtraTrees")
    rule_generation_start = time.perf_counter()
    generator = ExtraTreesClassifier(
        n_estimators=int(extra_config["n_estimators"]),
        max_depth=int(extra_config["max_depth"]),
        min_samples_leaf=int(extra_config["min_samples_leaf"]),
        class_weight=extra_config.get("class_weight"),
        random_state=seed,
        n_jobs=-1,
    )
    generator.fit(transformed_train, train_y)
    candidates = extract_extratrees_rules(
        generator, feature_names, int(rules_config["max_conditions"])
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
        positive = max(int(train_y.sum()), 1)
        negative = max(int(len(train_y) - train_y.sum()), 1)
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
            random_state=seed,
            n_jobs=-1,
        )
        # With scipy sparse input, XGBoost treats implicit zeros as missing values.
        # One-hot zeros are real values, so use a dense matrix to preserve their
        # meaning and make extracted split conditions exactly reproducible.
        xgb_train = (
            transformed_train.toarray()
            if sparse.issparse(transformed_train)
            else transformed_train
        )
        xgb_model.fit(xgb_train, train_y)
        candidates.extend(
            extract_xgboost_rules(
                xgb_model.get_booster(),
                feature_names,
                int(rules_config["max_conditions"]),
            )
        )
    filtered = filter_rules(
        candidates,
        transformed_train,
        float(rules_config["min_support"]),
        float(rules_config["max_support"]),
        int(rules_config["max_conditions"]),
    )
    rule_transformer = RuleTransformer(filtered.rules)
    train_rules = rule_transformer.transform(transformed_train)
    validation_rules = rule_transformer.transform(transformed_validation)
    test_rules = rule_transformer.transform(transformed_test)
    rule_generation_seconds = time.perf_counter() - rule_generation_start

    student_config = config["student"]
    student_fit_start = time.perf_counter()
    baseline = SparseRuleLogisticBaseline(
        max_active_rules=int(student_config["max_active_rules"]),
        regularization_grid=tuple(float(v) for v in student_config["regularization_grid"]),
        max_iter=int(student_config["max_iter"]),
        tolerance=float(student_config.get("tolerance", 1e-3)),
        random_state=seed,
    ).fit(train_rules, train_y, validation_rules, validation_y)
    student_fit_seconds = time.perf_counter() - student_fit_start

    validation_probability = baseline.predict_proba(validation_rules)[:, 1]
    inference_start = time.perf_counter()
    test_probability = baseline.predict_proba(test_rules)[:, 1]
    test_inference_seconds = time.perf_counter() - inference_start
    if not np.allclose(baseline.predict_logit(test_rules), baseline.reconstructed_logit(test_rules)):
        raise RuntimeError("Prediction reconstruction check failed")

    _write_json(
        output_dir / "metrics_validation.json",
        classification_metrics(validation_y, validation_probability),
    )
    _write_json(
        output_dir / "metrics_test.json", classification_metrics(test_y, test_probability)
    )
    _write_json(
        output_dir / "complexity.json",
        {
            "candidate_rules": len(filtered.rules),
            "active_rules": int(len(baseline.active_rule_indices_)),
            "total_active_conditions": int(
                sum(filtered.rules[index].length for index in baseline.active_rule_indices_)
            ),
            "filter_removed": filtered.removed,
            "selected_regularization_c": float(baseline.selected_c_),
            "student_solver_iterations": int(baseline.n_iter_),
        },
    )
    _write_json(
        output_dir / "timing.json",
        {
            "rule_generation_seconds": rule_generation_seconds,
            "student_fit_seconds": student_fit_seconds,
            "test_inference_seconds": test_inference_seconds,
            "test_inference_ms_per_1000_rows": (
                test_inference_seconds / len(test_y) * 1_000_000
            ),
            "total_pipeline_seconds": time.perf_counter() - total_start,
        },
    )
    pd.DataFrame(
        {
            "row_index": splits.test.index,
            "y_true": test_y,
            "probability": test_probability,
        }
    ).to_csv(output_dir / "predictions_test.csv", index=False)
    pd.DataFrame(
        [
            {
                "rule_index": index,
                "rule": str(filtered.rules[index]),
                "source": filtered.rules[index].source,
                "length": filtered.rules[index].length,
                "support": float(filtered.supports[index]),
                "coefficient": float(coefficient),
            }
            for index, coefficient in zip(
                baseline.active_rule_indices_, baseline.active_coefficients_, strict=True
            )
        ]
    ).to_csv(output_dir / "active_rules.csv", index=False)
    joblib.dump(
        {
            "preprocessor": preprocessor,
            "rule_transformer": rule_transformer,
            "baseline": baseline,
        },
        output_dir / "model.joblib",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the label-only rule baseline")
    parser.add_argument("--config", required=True, help="Path to the YAML configuration")
    arguments = parser.parse_args()
    run(arguments.config)


if __name__ == "__main__":
    main()
