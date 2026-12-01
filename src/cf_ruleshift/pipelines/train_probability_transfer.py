from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from cf_ruleshift.evaluation import (
    CALIBRATION_PROTOCOL,
    calibrated_metric_deltas,
    calibration_methods_from_config,
    classification_metrics,
    evaluate_scores,
    fit_prespecified_calibrators,
    read_calibrated_metrics,
    teacher_student_probability_metrics,
    validate_common_run_records,
    write_partition_metrics,
)
from cf_ruleshift.models import ProbabilityTransferRuleStudent
from cf_ruleshift.pipelines.common import (
    PARTITIONS,
    build_baseline_rule_matrices,
    prepare_experiment,
    write_json,
)
from cf_ruleshift.teachers import (
    TeacherFactory,
    build_tabpfn_factory,
    generate_teacher_predictions,
    teacher_metadata,
    write_teacher_prediction_tables,
)


FIXED_PROBABILITY = {
    "alpha": 0.5,
    "temperature": 1.0,
}
FIXED_STUDENT = {
    "max_active_rules": 64,
    "group_lasso_lambda": 0.0025,
    "ridge_rho": 1e-4,
}


def _require_fixed_protocol(config: dict) -> None:
    method = config["probability_transfer"]
    student = config["student"]
    for name, expected in FIXED_PROBABILITY.items():
        if name not in method or not np.isclose(float(method[name]), expected):
            raise ValueError(f"probability_transfer.{name} must be fixed at {expected}")
    if method.get("loss_combination") != "additive":
        raise ValueError("probability_transfer.loss_combination must be additive")
    for name, expected in FIXED_STUDENT.items():
        if name not in student or not np.isclose(float(student[name]), expected):
            raise ValueError(f"student.{name} must be fixed at {expected}")
    if int(config["rules"]["max_conditions"]) != 3:
        raise ValueError("rules.max_conditions must be fixed at 3")


def _rule_fingerprint(rules) -> str:
    payload = "\n".join(
        f"{index}\t{rule.source}\t{rule.length}\t{rule}"
        for index, rule in enumerate(rules)
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def run(
    config_path: str | Path,
    *,
    teacher_factory: TeacherFactory | None = None,
) -> dict[str, dict[str, float]]:
    """Train and evaluate the probability-transfer rule student."""

    experiment = prepare_experiment(config_path)
    config = experiment.config
    _require_fixed_protocol(config)
    rule_bundle = build_baseline_rule_matrices(experiment)
    output_dir = experiment.output_dir
    method_config = config["probability_transfer"]
    teacher_config = config["teacher"]
    baseline_setting = config["project"].get("baseline_output_dir")
    baseline_dir = Path(baseline_setting) if baseline_setting else None
    baseline_splits_path = (
        baseline_dir / "split_indices.json" if baseline_dir is not None else None
    )
    if baseline_splits_path is not None:
        if not baseline_splits_path.exists():
            raise FileNotFoundError(
                f"Controlled comparison requires {baseline_splits_path}"
            )
        baseline_splits = json.loads(baseline_splits_path.read_text(encoding="utf-8"))
        current_splits = json.loads(
            (output_dir / "split_indices.json").read_text(encoding="utf-8")
        )
        if baseline_splits != current_splits:
            raise RuntimeError(
                "Probability transfer and baseline use different external splits"
            )
    factory = teacher_factory or build_tabpfn_factory(teacher_config)

    teacher_predictions = generate_teacher_predictions(
        factory,
        experiment.features["train"],
        experiment.labels["train"],
        {name: experiment.features[name] for name in PARTITIONS if name != "train"},
        cv_folds=int(teacher_config.get("cross_fitting_folds", 3)),
        random_state=experiment.seed,
    )
    student_config = config["student"]
    rule_lengths = np.asarray(
        [rule.length for rule in rule_bundle.filtered.rules], dtype=int
    )
    student_started = time.perf_counter()
    student = ProbabilityTransferRuleStudent(
        alpha=float(method_config["alpha"]),
        temperature=float(method_config.get("temperature", 1.0)),
        loss_combination=str(method_config.get("loss_combination", "additive")),
        max_active_rules=int(student_config["max_active_rules"]),
        group_lasso_lambda=float(student_config["group_lasso_lambda"]),
        ridge_rho=float(student_config["ridge_rho"]),
        max_iter=int(student_config["max_iter"]),
        tolerance=float(student_config.get("tolerance", 1e-6)),
        coefficient_tolerance=float(
            student_config.get("coefficient_tolerance", 1e-10)
        ),
    ).fit(
        rule_bundle.matrices["train"],
        experiment.labels["train"],
        teacher_predictions.train_oof,
        rule_lengths,
    )
    calibration_config = student_config.get("calibration", {})
    calibration_methods = calibration_methods_from_config(calibration_config)
    calibration_score = student.predict_logit(
        rule_bundle.matrices["calibration"]
    )
    calibration_y = experiment.labels["calibration"]
    calibrators = fit_prespecified_calibrators(
        calibration_score, calibration_y, calibration_methods
    )
    student_seconds = time.perf_counter() - student_started

    if not np.allclose(
        student.predict_logit(rule_bundle.matrices["test"]),
        student.reconstructed_logit(rule_bundle.matrices["test"]),
    ):
        raise RuntimeError("Prediction reconstruction check failed")

    partition_metrics: dict[str, dict[str, dict[str, float]]] = {}
    predictions: dict[str, dict[str, np.ndarray]] = {}
    test_inference_seconds = 0.0
    for name in ("validation", "test"):
        inference_started = time.perf_counter() if name == "test" else None
        score = student.predict_logit(rule_bundle.matrices[name])
        evaluation = evaluate_scores(experiment.labels[name], score, calibrators)
        if inference_started is not None:
            test_inference_seconds = time.perf_counter() - inference_started
        partition_metrics[name] = evaluation.calibrated_metrics
        predictions[name] = {
            "score": evaluation.score,
            "raw_probability": evaluation.raw_probability,
            **{
                f"probability_{method}": probability
                for method, probability in evaluation.calibrated_probabilities.items()
            },
        }
        write_partition_metrics(output_dir, name, evaluation)

    teacher_metrics = {
        name: classification_metrics(
            experiment.labels[name], teacher_predictions.held_out[name]
        )
        for name in ("validation", "calibration", "test")
    }
    write_json(output_dir / "teacher_metrics.json", teacher_metrics)
    write_json(
        output_dir / "teacher_student_metrics.json",
        {
            name: teacher_student_probability_metrics(
                teacher_predictions.held_out[name],
                predictions[name]["raw_probability"],
            )
            for name in ("validation", "test")
        },
    )

    validation_score = predictions["validation"]["score"]
    validation_full_score = student.predict_full_logit(
        rule_bundle.matrices["validation"]
    )
    full_auroc = float(
        roc_auc_score(experiment.labels["validation"], validation_full_score)
    )
    top_k_auroc = float(
        roc_auc_score(experiment.labels["validation"], validation_score)
    )
    threshold = float(
        student_config.get("selection", {}).get(
            "auroc_equivalence_threshold", 0.002
        )
    )
    write_json(
        output_dir / "selection_diagnostics.json",
        {
            "partition": "validation_as_D_select",
            "full_penalised_model_auroc": full_auroc,
            "top_k_model_auroc": top_k_auroc,
            "auroc_drop_after_top_k": full_auroc - top_k_auroc,
            "auroc_equivalence_threshold": threshold,
            "top_k_is_equivalent": full_auroc - top_k_auroc <= threshold,
            "note": "Diagnostic only; alpha and the fixed rule budget are not tuned.",
        },
    )
    for name in ("validation", "test"):
        full_score = student.predict_full_logit(rule_bundle.matrices[name])
        full_probability = 1.0 / (1.0 + np.exp(-np.clip(full_score, -709.0, 709.0)))
        write_json(
            output_dir / f"metrics_{name}_full_uncalibrated.json",
            classification_metrics(experiment.labels[name], full_probability),
        )

    rules = rule_bundle.filtered.rules
    complexity = {
        "candidate_rules": len(rules),
        "candidate_rule_matrix_columns": int(
            rule_bundle.matrices["train"].shape[1]
        ),
        "rule_dictionary_sha256": _rule_fingerprint(rules),
        "raw_rules": rule_bundle.raw_rule_count,
        "raw_rules_by_source": rule_bundle.raw_source_counts,
        "syntactically_unique_rules": rule_bundle.unique_rule_count,
        "syntactically_unique_rules_by_source": rule_bundle.unique_source_counts,
        "filtered_rules_by_source": dict(Counter(rule.source for rule in rules)),
        "active_rules": int(student.active_rule_indices_.size),
        "max_active_rules": int(student_config["max_active_rules"]),
        "max_conditions_per_candidate_rule": int(max(rule_lengths, default=0)),
        "max_conditions_per_active_rule": int(
            max((rules[index].length for index in student.active_rule_indices_), default=0)
        ),
        "max_conditions_per_rule": int(config["rules"]["max_conditions"]),
        "active_rules_by_source": dict(
            Counter(rules[index].source for index in student.active_rule_indices_)
        ),
        "nonzero_rules_before_top_k": student.full_nonzero_count_,
        "total_active_conditions": int(
            sum(rules[index].length for index in student.active_rule_indices_)
        ),
        "alpha": student.alpha,
        "effective_label_target_weight": 1.0 / (1.0 + student.alpha),
        "effective_teacher_target_weight": student.alpha / (1.0 + student.alpha),
        "effective_soft_target": "(y + alpha * teacher_probability) / (1 + alpha)",
        "temperature": student.temperature,
        "loss_combination": student.loss_combination,
        "group_lasso_lambda": student.group_lasso_lambda,
        "ridge_rho": student.ridge_rho,
        "calibration_protocol": CALIBRATION_PROTOCOL,
        "calibration_methods_reported": list(calibration_methods),
        "student_solver_iterations": int(student.n_iter_),
        "student_solver_converged": bool(student.converged_),
    }
    metadata = teacher_metadata(teacher_config, teacher_predictions)
    metadata["prepared_feature_count"] = int(experiment.features["train"].shape[1])
    metadata["teacher_used_at_student_inference"] = False
    write_json(output_dir / "teacher_metadata.json", metadata)
    write_teacher_prediction_tables(
        output_dir,
        teacher_predictions,
        train_row_indices=experiment.splits.train.index,
        train_labels=experiment.labels["train"],
        held_out_row_indices={
            name: getattr(experiment.splits, name).index
            for name in ("validation", "calibration", "test")
        },
        held_out_labels={
            name: experiment.labels[name]
            for name in ("validation", "calibration", "test")
        },
    )

    pd.DataFrame(
        {
            "row_index": experiment.splits.test.index,
            "y_true": experiment.labels["test"],
            "raw_score": predictions["test"]["score"],
            "probability_uncalibrated": predictions["test"]["raw_probability"],
            **{
                f"probability_{method}": predictions["test"][
                    f"probability_{method}"
                ]
                for method in calibration_methods
            },
            "teacher_probability": teacher_predictions.held_out["test"],
        }
    ).to_csv(output_dir / "predictions_test.csv", index=False)
    pd.DataFrame(
        [
            {
                "rule_index": index,
                "rule": str(rules[index]),
                "source": rules[index].source,
                "length": rules[index].length,
                "support": float(rule_bundle.filtered.supports[index]),
                "coefficient": float(coefficient),
            }
            for index, coefficient in zip(
                student.active_rule_indices_, student.active_coefficients_, strict=True
            )
        ]
    ).to_csv(output_dir / "active_rules.csv", index=False)

    comparison_path = output_dir / "comparison_with_baseline.json"
    baseline_metrics = (
        read_calibrated_metrics(baseline_dir / "metrics_test_by_calibration.json")
        if baseline_dir is not None
        else None
    )
    if baseline_metrics is not None and all(
        method in baseline_metrics for method in calibration_methods
    ):
        if baseline_splits_path is None or not baseline_splits_path.exists():
            raise FileNotFoundError(
                "Baseline metrics exist but baseline split_indices.json is missing"
            )
        write_json(
            comparison_path,
            {
                "baseline": baseline_metrics,
                "probability_transfer": partition_metrics["test"],
                "delta_probability_minus_baseline": calibrated_metric_deltas(
                    partition_metrics["test"], baseline_metrics
                ),
            },
        )
    else:
        comparison_path.unlink(missing_ok=True)

    timing = {
        "rule_generation_seconds": rule_bundle.generation_seconds,
        "teacher_cross_fitting_seconds": teacher_predictions.cross_fitting_seconds,
        "teacher_held_out_fit_predict_seconds": teacher_predictions.held_out_fit_predict_seconds,
        "teacher_prediction_seconds": teacher_predictions.total_teacher_seconds,
        "student_fit_seconds": student_seconds,
        "test_inference_seconds": test_inference_seconds,
        "test_inference_ms_per_1000_rows": (
            test_inference_seconds / len(experiment.labels["test"]) * 1_000_000
        ),
        "total_pipeline_seconds": time.perf_counter() - experiment.started_at,
    }
    validate_common_run_records(complexity, timing)
    write_json(output_dir / "complexity.json", complexity)
    write_json(output_dir / "timing.json", timing)
    joblib.dump(
        {
            "preprocessor": experiment.preprocessor,
            "rule_transformer": rule_bundle.transformer,
            "student": student,
            "calibrators": calibrators,
            "calibration_protocol": CALIBRATION_PROTOCOL,
            "teacher_required_for_inference": False,
        },
        output_dir / "model.joblib",
    )
    return partition_metrics["test"]


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the probability-transfer student")
    parser.add_argument("--config", required=True, help="Path to the YAML configuration")
    arguments = parser.parse_args()
    run(arguments.config)


if __name__ == "__main__":
    main()
