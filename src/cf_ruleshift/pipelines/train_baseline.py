from __future__ import annotations

import argparse
import time
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from cf_ruleshift.evaluation import (
    CALIBRATION_PROTOCOL,
    calibration_methods_from_config,
    classification_metrics,
    fit_prespecified_calibrators,
    validate_common_run_records,
)
from cf_ruleshift.models import SparseRuleLogisticBaseline
from cf_ruleshift.pipelines.common import (
    build_baseline_rule_matrices,
    prepare_experiment,
    write_json,
)


def run(config_path: str | Path) -> None:
    experiment = prepare_experiment(config_path)
    rule_bundle = build_baseline_rule_matrices(experiment)
    config = experiment.config
    output_dir = experiment.output_dir
    splits = experiment.splits
    train_y = experiment.labels["train"]
    validation_y = experiment.labels["validation"]
    calibration_y = experiment.labels["calibration"]
    test_y = experiment.labels["test"]
    train_rules = rule_bundle.matrices["train"]
    validation_rules = rule_bundle.matrices["validation"]
    calibration_rules = rule_bundle.matrices["calibration"]
    test_rules = rule_bundle.matrices["test"]
    filtered = rule_bundle.filtered
    rules_config = config["rules"]

    student_config = config["student"]
    student_fit_start = time.perf_counter()
    baseline = SparseRuleLogisticBaseline(
        max_active_rules=int(student_config["max_active_rules"]),
        group_lasso_lambda=float(student_config["group_lasso_lambda"]),
        ridge_rho=float(student_config["ridge_rho"]),
        max_iter=int(student_config["max_iter"]),
        tolerance=float(student_config.get("tolerance", 1e-6)),
        coefficient_tolerance=float(
            student_config.get("coefficient_tolerance", 1e-10)
        ),
    ).fit(
        train_rules,
        train_y,
        np.asarray([rule.length for rule in filtered.rules], dtype=int),
    )
    calibration_config = student_config.get("calibration", {})
    calibration_methods = calibration_methods_from_config(calibration_config)
    calibration_score = baseline.predict_logit(calibration_rules)
    calibrators = fit_prespecified_calibrators(
        calibration_score, calibration_y, calibration_methods
    )
    student_fit_seconds = time.perf_counter() - student_fit_start

    validation_score = baseline.predict_logit(validation_rules)
    validation_full_score = baseline.predict_full_logit(validation_rules)
    validation_probability_raw = baseline.predict_proba(validation_rules)[:, 1]
    validation_probabilities = {
        method: calibrator.predict(validation_score)
        for method, calibrator in calibrators.items()
    }
    inference_start = time.perf_counter()
    test_score = baseline.predict_logit(test_rules)
    test_probability_raw = baseline.predict_proba(test_rules)[:, 1]
    test_probabilities = {
        method: calibrator.predict(test_score)
        for method, calibrator in calibrators.items()
    }
    test_inference_seconds = time.perf_counter() - inference_start
    if not np.allclose(baseline.predict_logit(test_rules), baseline.reconstructed_logit(test_rules)):
        raise RuntimeError("Prediction reconstruction check failed")

    validation_metrics = {
        method: classification_metrics(validation_y, probability)
        for method, probability in validation_probabilities.items()
    }
    test_metrics = {
        method: classification_metrics(test_y, probability)
        for method, probability in test_probabilities.items()
    }
    write_json(output_dir / "metrics_validation_by_calibration.json", validation_metrics)
    write_json(output_dir / "metrics_test_by_calibration.json", test_metrics)
    for method in calibration_methods:
        write_json(output_dir / f"metrics_validation_{method}.json", validation_metrics[method])
        write_json(output_dir / f"metrics_test_{method}.json", test_metrics[method])
    write_json(
        output_dir / "metrics_validation_uncalibrated.json",
        classification_metrics(validation_y, validation_probability_raw),
    )
    selection_config = student_config.get("selection", {})
    equivalence_threshold = float(
        selection_config.get("auroc_equivalence_threshold", 0.002)
    )
    full_auroc = float(roc_auc_score(validation_y, validation_full_score))
    top_k_auroc = float(roc_auc_score(validation_y, validation_score))
    write_json(
        output_dir / "selection_diagnostics.json",
        {
            "partition": "validation_as_D_select",
            "full_penalised_model_auroc": full_auroc,
            "top_k_model_auroc": top_k_auroc,
            "auroc_drop_after_top_k": full_auroc - top_k_auroc,
            "auroc_equivalence_threshold": equivalence_threshold,
            "top_k_is_equivalent": full_auroc - top_k_auroc <= equivalence_threshold,
            "note": "Diagnostic only; the fixed rule budget is not relaxed.",
        },
    )
    write_json(
        output_dir / "metrics_validation_full_uncalibrated.json",
        classification_metrics(
            validation_y,
            1.0 / (1.0 + np.exp(-np.clip(validation_full_score, -709.0, 709.0))),
        ),
    )
    test_full_score = baseline.predict_full_logit(test_rules)
    write_json(
        output_dir / "metrics_test_full_uncalibrated.json",
        classification_metrics(
            test_y,
            1.0 / (1.0 + np.exp(-np.clip(test_full_score, -709.0, 709.0))),
        ),
    )
    write_json(
        output_dir / "metrics_test_uncalibrated.json",
        classification_metrics(test_y, test_probability_raw),
    )
    complexity = {
        "candidate_rules": len(filtered.rules),
        "candidate_rule_matrix_columns": int(train_rules.shape[1]),
        "expected_candidate_range": rules_config.get("expected_candidate_range"),
        "candidate_range_check": (
            int(rules_config["expected_candidate_range"][0])
            <= len(filtered.rules)
            <= int(rules_config["expected_candidate_range"][1])
            if rules_config.get("expected_candidate_range")
            else None
        ),
        "raw_rules": rule_bundle.raw_rule_count,
        "raw_rules_by_source": rule_bundle.raw_source_counts,
        "syntactically_unique_rules": rule_bundle.unique_rule_count,
        "syntactically_unique_rules_by_source": rule_bundle.unique_source_counts,
        "filtered_rules_by_source": dict(
            Counter(rule.source for rule in filtered.rules)
        ),
        "active_rules": int(len(baseline.active_rule_indices_)),
        "max_active_rules": int(student_config["max_active_rules"]),
        "max_conditions_per_candidate_rule": int(
            max((rule.length for rule in filtered.rules), default=0)
        ),
        "max_conditions_per_active_rule": int(
            max(
                (
                    filtered.rules[index].length
                    for index in baseline.active_rule_indices_
                ),
                default=0,
            )
        ),
        "max_conditions_per_rule": int(rules_config["max_conditions"]),
        "active_rules_by_source": dict(
            Counter(
                filtered.rules[index].source
                for index in baseline.active_rule_indices_
            )
        ),
        "nonzero_rules_before_top_k": baseline.full_nonzero_count_,
        "total_active_conditions": int(
            sum(
                filtered.rules[index].length
                for index in baseline.active_rule_indices_
            )
        ),
        "filter_removed": filtered.removed,
        "group_lasso_lambda": baseline.group_lasso_lambda,
        "ridge_rho": baseline.ridge_rho,
        "calibration_protocol": CALIBRATION_PROTOCOL,
        "calibration_methods_reported": list(calibration_methods),
        "student_solver_iterations": int(baseline.n_iter_),
        "student_solver_converged": bool(baseline.converged_),
    }
    timing = {
        "rule_generation_seconds": rule_bundle.generation_seconds,
        "student_fit_seconds": student_fit_seconds,
        "test_inference_seconds": test_inference_seconds,
        "test_inference_ms_per_1000_rows": (
            test_inference_seconds / len(test_y) * 1_000_000
        ),
        "total_pipeline_seconds": time.perf_counter() - experiment.started_at,
    }
    validate_common_run_records(complexity, timing)
    write_json(output_dir / "complexity.json", complexity)
    write_json(output_dir / "timing.json", timing)
    pd.DataFrame(
        {
            "row_index": splits.test.index,
            "y_true": test_y,
            "raw_score": test_score,
            "probability_uncalibrated": test_probability_raw,
            **{
                f"probability_{method}": test_probabilities[method]
                for method in calibration_methods
            },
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
            "preprocessor": experiment.preprocessor,
            "rule_transformer": rule_bundle.transformer,
            "baseline": baseline,
            "calibrators": calibrators,
            "calibration_protocol": CALIBRATION_PROTOCOL,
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
