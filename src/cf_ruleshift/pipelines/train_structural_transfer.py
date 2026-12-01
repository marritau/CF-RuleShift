from __future__ import annotations

import argparse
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
from cf_ruleshift.models import (
    SparseRuleLogisticBaseline,
    build_teacher_guided_rule_matrices,
    build_length_matched_structural_control,
)
from cf_ruleshift.pipelines.common import (
    build_baseline_rule_matrices,
    prepare_experiment,
    write_json,
)
from cf_ruleshift.teachers import (
    TeacherFactory,
    TeacherPredictionBundle,
    generate_teacher_predictions,
    teacher_config_signature,
    teacher_metadata,
    write_teacher_prediction_tables,
)


FIXED_STUDENT = {
    "max_active_rules": 64,
    "group_lasso_lambda": 0.0025,
    "ridge_rho": 1e-4,
}


def _require_fixed_protocol(config: dict) -> None:
    student = config["student"]
    for name, expected in FIXED_STUDENT.items():
        if name not in student or not np.isclose(float(student[name]), expected):
            raise ValueError(f"student.{name} must be fixed at {expected}")
    if int(config["rules"]["max_conditions"]) != 3:
        raise ValueError("rules.max_conditions must be fixed at 3")
    if int(config["structural_transfer"]["max_conditions"]) != 3:
        raise ValueError("structural_transfer.max_conditions must be fixed at 3")


def _validate_split_file(path: Path, current: dict, *, source: str) -> None:
    if not path.exists():
        raise FileNotFoundError(f"{source} requires {path}")
    recorded = json.loads(path.read_text(encoding="utf-8"))
    if set(recorded) != set(current) or any(
        not np.array_equal(np.asarray(recorded[name]), np.asarray(current[name]))
        for name in current
    ):
        raise ValueError(f"{source} split indices do not match Structural Transfer")


def _load_teacher_table(path: Path, expected_indices, expected_labels, *, fold=False):
    if not path.exists():
        raise FileNotFoundError(f"Reused teacher predictions require {path}")
    table = pd.read_csv(path)
    required = {"row_index", "y_true", "teacher_probability"}
    if fold:
        required.add("cross_fit_fold")
    if not required.issubset(table.columns):
        raise ValueError(f"Teacher prediction table has invalid columns: {path}")
    if not np.array_equal(table["row_index"].to_numpy(), np.asarray(expected_indices)):
        raise ValueError(f"Teacher row indices do not align in {path}")
    if not np.array_equal(table["y_true"].to_numpy(), np.asarray(expected_labels)):
        raise ValueError(f"Teacher labels do not align in {path}")
    probability = table["teacher_probability"].to_numpy(dtype=float)
    if not np.all(np.isfinite(probability)) or np.any(
        (probability < 0.0) | (probability > 1.0)
    ):
        raise ValueError(f"Teacher probabilities are invalid in {path}")
    fold_ids = table["cross_fit_fold"].to_numpy(dtype=int) if fold else None
    return probability, fold_ids


def _load_reused_teacher_predictions(source_dir, experiment, teacher_config):
    source_dir = Path(source_dir)
    _validate_split_file(
        source_dir / "split_indices.json",
        experiment.splits.indices(),
        source="Reused teacher predictions",
    )
    metadata_path = source_dir / "teacher_metadata.json"
    if not metadata_path.exists():
        raise FileNotFoundError(f"Reused teacher predictions require {metadata_path}")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if teacher_config_signature(metadata) != teacher_config_signature(teacher_config):
        raise ValueError("Reused teacher configuration does not match Structural Transfer")
    train_probability, fold_ids = _load_teacher_table(
        source_dir / "teacher_predictions_train_oof.csv",
        experiment.splits.train.index,
        experiment.labels["train"],
        fold=True,
    )
    held_out = {}
    for partition in ("validation", "calibration", "test"):
        held_out[partition], _ = _load_teacher_table(
            source_dir / f"teacher_predictions_{partition}.csv",
            getattr(experiment.splits, partition).index,
            experiment.labels[partition],
        )
    return TeacherPredictionBundle(
        train_oof=train_probability,
        fold_ids=fold_ids,
        held_out=held_out,
        fold_context_rows_received=tuple(metadata["fold_context_rows_received"]),
        fold_context_rows_used=tuple(metadata["fold_context_rows_used"]),
        final_context_rows_received=int(metadata["final_context_rows_received"]),
        final_context_rows_used=int(metadata["final_context_rows_used"]),
        cross_fitting_seconds=float(metadata["cross_fitting_seconds"]),
        held_out_fit_predict_seconds=float(metadata["held_out_fit_predict_seconds"]),
        total_teacher_seconds=float(metadata["total_teacher_seconds"]),
    ), metadata


def run(
    config_path: str | Path,
    *,
    teacher_factory: TeacherFactory | None = None,
) -> dict[str, dict[str, float]]:
    experiment = prepare_experiment(config_path)
    config = experiment.config
    _require_fixed_protocol(config)
    current_splits = experiment.splits.indices()
    baseline_setting = config["project"].get("baseline_output_dir")
    baseline_dir = Path(baseline_setting) if baseline_setting else None
    if baseline_dir is not None:
        _validate_split_file(
            baseline_dir / "split_indices.json",
            current_splits,
            source="Baseline comparison",
        )
    baseline_bundle = build_baseline_rule_matrices(experiment)
    output_dir = experiment.output_dir

    teacher_config = config["teacher"]
    teacher_source = config["project"].get("teacher_predictions_dir")
    if teacher_factory is None:
        if not teacher_source:
            raise ValueError(
                "Real Structural runs must set project.teacher_predictions_dir "
                "and reuse the common teacher predictions"
            )
        teacher_predictions, source_teacher_metadata = (
            _load_reused_teacher_predictions(
                teacher_source, experiment, teacher_config
            )
        )
        teacher_reused = True
    else:
        teacher_predictions = generate_teacher_predictions(
            teacher_factory,
            experiment.features["train"],
            experiment.labels["train"],
            {
                name: experiment.features[name]
                for name in ("validation", "calibration", "test")
            },
            cv_folds=int(teacher_config.get("cross_fitting_folds", 3)),
            random_state=experiment.seed,
        )
        source_teacher_metadata = teacher_metadata(
            teacher_config, teacher_predictions
        )
        teacher_reused = False

    structural_started = time.perf_counter()
    structural_config = config["structural_transfer"]
    rule_bundle, pool_diagnostics = build_teacher_guided_rule_matrices(
        experiment,
        baseline_bundle,
        teacher_predictions.train_oof,
        structural_config,
    )
    matched_bundle = build_length_matched_structural_control(
        experiment, baseline_bundle, rule_bundle
    )
    structural_seconds = time.perf_counter() - structural_started

    student_config = config["student"]
    student_started = time.perf_counter()
    student = SparseRuleLogisticBaseline(
        max_active_rules=int(student_config["max_active_rules"]),
        group_lasso_lambda=float(student_config["group_lasso_lambda"]),
        ridge_rho=float(student_config["ridge_rho"]),
        max_iter=int(student_config["max_iter"]),
        tolerance=float(student_config.get("tolerance", 1e-6)),
        coefficient_tolerance=float(student_config.get("coefficient_tolerance", 1e-10)),
    ).fit(
        rule_bundle.matrices["train"],
        experiment.labels["train"],
        np.asarray([rule.length for rule in rule_bundle.filtered.rules], dtype=int),
    )
    primary_fit_seconds = time.perf_counter() - student_started
    matched_started = time.perf_counter()
    matched_student = SparseRuleLogisticBaseline(
        max_active_rules=int(student_config["max_active_rules"]),
        group_lasso_lambda=float(student_config["group_lasso_lambda"]),
        ridge_rho=float(student_config["ridge_rho"]),
        max_iter=int(student_config["max_iter"]),
        tolerance=float(student_config.get("tolerance", 1e-6)),
        coefficient_tolerance=float(student_config.get("coefficient_tolerance", 1e-10)),
    ).fit(
        matched_bundle.matrices["train"],
        experiment.labels["train"],
        np.asarray([rule.length for rule in matched_bundle.filtered.rules], dtype=int),
    )
    matched_fit_seconds = time.perf_counter() - matched_started

    methods = calibration_methods_from_config(
        student_config.get("calibration", {})
    )
    calibration_score = student.predict_logit(rule_bundle.matrices["calibration"])
    calibrators = fit_prespecified_calibrators(
        calibration_score, experiment.labels["calibration"], methods
    )
    matched_calibration_score = matched_student.predict_logit(
        matched_bundle.matrices["calibration"]
    )
    matched_calibrators = fit_prespecified_calibrators(
        matched_calibration_score, experiment.labels["calibration"], methods
    )
    partition_metrics: dict[str, dict[str, dict[str, float]]] = {}
    predictions: dict[str, dict[str, np.ndarray]] = {}
    for name in ("validation", "test"):
        evaluation = evaluate_scores(
            experiment.labels[name],
            student.predict_logit(rule_bundle.matrices[name]),
            calibrators,
        )
        score = evaluation.score
        raw = evaluation.raw_probability
        calibrated = evaluation.calibrated_probabilities
        predictions[name] = {"score": score, "raw_probability": raw, **calibrated}
        partition_metrics[name] = evaluation.calibrated_metrics
        write_partition_metrics(output_dir, name, evaluation)

    inference_started = time.perf_counter()
    test_logit = student.predict_logit(rule_bundle.matrices["test"])
    test_inference_seconds = time.perf_counter() - inference_started
    if not np.allclose(
        test_logit,
        student.reconstructed_logit(rule_bundle.matrices["test"]),
    ):
        raise RuntimeError("Prediction reconstruction check failed")

    teacher_metrics = {
        name: classification_metrics(experiment.labels[name], teacher_predictions.held_out[name])
        for name in ("validation", "calibration", "test")
    }
    write_json(output_dir / "teacher_metrics.json", teacher_metrics)
    matched_output = output_dir / "capacity_matched_control"
    matched_output.mkdir(parents=True, exist_ok=True)
    matched_evaluations = {}
    for name in ("validation", "test"):
        matched_evaluation = evaluate_scores(
            experiment.labels[name],
            matched_student.predict_logit(matched_bundle.matrices[name]),
            matched_calibrators,
        )
        matched_evaluations[name] = matched_evaluation
        write_partition_metrics(matched_output, name, matched_evaluation)
        matched_full_probability = 1.0 / (
            1.0
            + np.exp(
                -np.clip(
                    matched_student.predict_full_logit(matched_bundle.matrices[name]),
                    -709.0,
                    709.0,
                )
            )
        )
        write_json(
            matched_output / f"metrics_{name}_full_uncalibrated.json",
            classification_metrics(experiment.labels[name], matched_full_probability),
        )
    matched_test_metrics = matched_evaluations["test"].calibrated_metrics
    write_json(
        output_dir / "structural_length_matched_control.json",
        {
            "candidate_rules": len(matched_bundle.filtered.rules),
            "baseline_candidate_rules": len(baseline_bundle.filtered.rules),
            "length_histogram": dict(
                Counter(rule.length for rule in matched_bundle.filtered.rules)
            ),
            "baseline_length_histogram": dict(
                Counter(rule.length for rule in baseline_bundle.filtered.rules)
            ),
            "candidate_rules_by_source": dict(
                Counter(rule.source for rule in matched_bundle.filtered.rules)
            ),
            "selection_policy": "teacher-derived first within each baseline length quota",
            "purpose": "control candidate count and rule-length distribution",
        },
    )

    full_score = student.predict_full_logit(rule_bundle.matrices["validation"])
    top_score = student.predict_logit(rule_bundle.matrices["validation"])
    full_auroc = float(roc_auc_score(experiment.labels["validation"], full_score))
    top_auroc = float(roc_auc_score(experiment.labels["validation"], top_score))
    threshold = float(
        student_config.get("selection", {}).get("auroc_equivalence_threshold", 0.002)
    )
    write_json(
        output_dir / "selection_diagnostics.json",
        {
            "partition": "validation_as_D_select",
            "full_penalised_model_auroc": full_auroc,
            "top_k_model_auroc": top_auroc,
            "auroc_drop_after_top_k": full_auroc - top_auroc,
            "auroc_equivalence_threshold": threshold,
            "top_k_is_equivalent": full_auroc - top_auroc <= threshold,
            "note": "Diagnostic only; structural strategy and rule budget are not tuned.",
        },
    )
    for name in ("validation", "test"):
        full_score = student.predict_full_logit(rule_bundle.matrices[name])
        full_probability = 1.0 / (1.0 + np.exp(-np.clip(full_score, -709.0, 709.0)))
        write_json(
            output_dir / f"metrics_{name}_full_uncalibrated.json",
            classification_metrics(experiment.labels[name], full_probability),
        )

    filtered = rule_bundle.filtered
    write_json(
        output_dir / "structural_pool.json",
        {
            "strategy": structural_config.get("strategy", "auxiliary_pool"),
            "label_rules_entering_merge": pool_diagnostics.label_rules_entering_merge,
            "teacher_raw_rules": pool_diagnostics.teacher_raw_rules,
            "teacher_raw_by_source": pool_diagnostics.teacher_raw_by_source,
            "common_filtered_rules": pool_diagnostics.common_filtered_rules,
            "common_filtered_by_source": pool_diagnostics.common_filtered_by_source,
            "added_teacher_rules_after_filtering": pool_diagnostics.added_teacher_rules_after_filtering,
            "student_target": "ground_truth_labels_only",
            "teacher_role": "candidate_rule_generation_only",
        },
    )
    active_lengths = [
        filtered.rules[index].length for index in student.active_rule_indices_
    ]
    complexity = {
            "candidate_rules": len(filtered.rules),
            "candidate_rule_matrix_columns": int(rule_bundle.matrices["train"].shape[1]),
            "raw_rules": rule_bundle.raw_rule_count,
            "raw_rules_by_source": rule_bundle.raw_source_counts,
            "syntactically_unique_rules": rule_bundle.unique_rule_count,
            "syntactically_unique_rules_by_source": rule_bundle.unique_source_counts,
            "candidate_rules_by_source": dict(Counter(rule.source for rule in filtered.rules)),
            "active_rules": int(student.active_rule_indices_.size),
            "max_active_rules": int(student_config["max_active_rules"]),
            "max_conditions_per_candidate_rule": int(
                max((rule.length for rule in filtered.rules), default=0)
            ),
            "max_conditions_per_active_rule": int(max(active_lengths, default=0)),
            "max_conditions_per_rule": int(config["rules"]["max_conditions"]),
            "active_rules_by_source": dict(
                Counter(filtered.rules[index].source for index in student.active_rule_indices_)
            ),
            "nonzero_rules_before_top_k": student.full_nonzero_count_,
            "total_active_conditions": int(sum(active_lengths)),
            "group_lasso_lambda": student.group_lasso_lambda,
            "ridge_rho": student.ridge_rho,
            "calibration_protocol": CALIBRATION_PROTOCOL,
            "calibration_methods_reported": list(methods),
            "student_solver_iterations": int(student.n_iter_),
            "student_solver_converged": bool(student.converged_),
            "filter_removed": filtered.removed,
        }
    write_json(
        output_dir / "teacher_metadata.json",
        {
            **source_teacher_metadata,
            "predictions_reused": teacher_reused,
            "predictions_source_dir": str(teacher_source) if teacher_reused else None,
            "teacher_used_at_student_inference": False,
        },
    )
    matched_full_score = matched_student.predict_full_logit(
        matched_bundle.matrices["validation"]
    )
    matched_top_score = matched_student.predict_logit(
        matched_bundle.matrices["validation"]
    )
    matched_full_auroc = float(
        roc_auc_score(experiment.labels["validation"], matched_full_score)
    )
    matched_top_auroc = float(
        roc_auc_score(experiment.labels["validation"], matched_top_score)
    )
    matched_threshold = float(
        student_config.get("selection", {}).get("auroc_equivalence_threshold", 0.002)
    )
    write_json(
        matched_output / "selection_diagnostics.json",
        {
            "partition": "validation_as_D_select",
            "probability_scale": "uncalibrated",
            "full_penalised_model_auroc": matched_full_auroc,
            "top_k_model_auroc": matched_top_auroc,
            "auroc_drop_after_top_k": matched_full_auroc - matched_top_auroc,
            "auroc_equivalence_threshold": matched_threshold,
            "top_k_is_equivalent": (
                matched_full_auroc - matched_top_auroc <= matched_threshold
            ),
            "note": "Diagnostic only; no configuration is rejected or retuned.",
        },
    )
    matched_inference_started = time.perf_counter()
    matched_test_logit = matched_student.predict_logit(
        matched_bundle.matrices["test"]
    )
    matched_inference_seconds = time.perf_counter() - matched_inference_started
    if not np.allclose(
        matched_test_logit,
        matched_student.reconstructed_logit(matched_bundle.matrices["test"]),
    ):
        raise RuntimeError("Capacity-matched prediction reconstruction failed")
    matched_active_lengths = [
        matched_bundle.filtered.rules[index].length
        for index in matched_student.active_rule_indices_
    ]
    matched_complexity = {
        "candidate_rules": len(matched_bundle.filtered.rules),
        "candidate_rule_matrix_columns": int(
            matched_bundle.matrices["train"].shape[1]
        ),
        "active_rules": int(matched_student.active_rule_indices_.size),
        "nonzero_rules_before_top_k": int(matched_student.full_nonzero_count_),
        "max_active_rules": int(student_config["max_active_rules"]),
        "max_conditions_per_candidate_rule": int(
            max((rule.length for rule in matched_bundle.filtered.rules), default=0)
        ),
        "max_conditions_per_active_rule": int(
            max(matched_active_lengths, default=0)
        ),
        "max_conditions_per_rule": int(config["rules"]["max_conditions"]),
        "total_active_conditions": int(sum(matched_active_lengths)),
        "group_lasso_lambda": matched_student.group_lasso_lambda,
        "ridge_rho": matched_student.ridge_rho,
        "calibration_protocol": CALIBRATION_PROTOCOL,
        "calibration_methods_reported": list(methods),
        "student_solver_converged": bool(matched_student.converged_),
        "student_solver_iterations": int(matched_student.n_iter_),
        "active_rules_by_source": dict(
            Counter(
                matched_bundle.filtered.rules[index].source
                for index in matched_student.active_rule_indices_
            )
        ),
    }
    matched_timing = {
        "student_fit_seconds": matched_fit_seconds,
        "test_inference_seconds": matched_inference_seconds,
        "test_inference_ms_per_1000_rows": (
            matched_inference_seconds
            / len(experiment.labels["test"])
            * 1_000_000
        ),
        "total_pipeline_seconds": (
            structural_seconds + matched_fit_seconds + matched_inference_seconds
        ),
    }
    validate_common_run_records(matched_complexity, matched_timing)
    write_json(matched_output / "complexity.json", matched_complexity)
    write_json(matched_output / "timing.json", matched_timing)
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
    write_json(
        output_dir / "teacher_student_test_diagnostics.json",
        teacher_student_probability_metrics(
            teacher_predictions.held_out["test"],
            predictions["test"]["raw_probability"],
        ),
    )
    pd.DataFrame(
        {
            "row_index": experiment.splits.test.index,
            "y_true": experiment.labels["test"],
            "raw_score": predictions["test"]["score"],
            "probability_uncalibrated": predictions["test"]["raw_probability"],
            **{f"probability_{method}": predictions["test"][method] for method in methods},
        }
    ).to_csv(output_dir / "predictions_test.csv", index=False)
    pd.DataFrame(
        {
            "row_index": experiment.splits.test.index,
            "y_true": experiment.labels["test"],
            "raw_score": matched_evaluations["test"].score,
            "probability_uncalibrated": matched_evaluations["test"].raw_probability,
            **{
                f"probability_{method}": probability
                for method, probability in matched_evaluations[
                    "test"
                ].calibrated_probabilities.items()
            },
        }
    ).to_csv(matched_output / "predictions_test.csv", index=False)
    pd.DataFrame(
        [
            {
                "rule_index": int(index),
                "rule": str(filtered.rules[index]),
                "source": filtered.rules[index].source,
                "length": filtered.rules[index].length,
                "support": float(filtered.supports[index]),
                "coefficient": float(coefficient),
            }
            for index, coefficient in zip(
                student.active_rule_indices_, student.active_coefficients_, strict=True
            )
        ]
    ).to_csv(output_dir / "active_rules.csv", index=False)
    pd.DataFrame(
        [
            {
                "rule_index": int(index),
                "rule": str(matched_bundle.filtered.rules[index]),
                "source": matched_bundle.filtered.rules[index].source,
                "length": matched_bundle.filtered.rules[index].length,
                "support": float(matched_bundle.filtered.supports[index]),
                "coefficient": float(coefficient),
            }
            for index, coefficient in zip(
                matched_student.active_rule_indices_,
                matched_student.active_coefficients_,
                strict=True,
            )
        ]
    ).to_csv(matched_output / "active_rules.csv", index=False)

    baseline_metrics = (
        read_calibrated_metrics(baseline_dir / "metrics_test_by_calibration.json")
        if baseline_dir is not None
        else None
    )
    if baseline_metrics is not None:
        write_json(
            output_dir / "comparison_with_baseline.json",
            {
                "baseline": baseline_metrics,
                "structural_transfer": partition_metrics["test"],
                "length_matched_control": matched_test_metrics,
                "delta_structural_minus_baseline": calibrated_metric_deltas(
                    partition_metrics["test"], baseline_metrics
                ),
                "delta_length_matched_minus_baseline": calibrated_metric_deltas(
                    matched_test_metrics, baseline_metrics
                ),
                "delta_structural_minus_length_matched": calibrated_metric_deltas(
                    partition_metrics["test"], matched_test_metrics
                ),
            },
        )

    timing = {
            "baseline_rule_generation_seconds": baseline_bundle.generation_seconds,
            "teacher_prediction_seconds": teacher_predictions.total_teacher_seconds,
            "teacher_prediction_seconds_current_run": (
                0.0 if teacher_reused else teacher_predictions.total_teacher_seconds
            ),
            "teacher_predictions_reused": teacher_reused,
            "teacher_cross_fitting_seconds": teacher_predictions.cross_fitting_seconds,
            "teacher_held_out_seconds": teacher_predictions.held_out_fit_predict_seconds,
            "structural_pool_seconds": structural_seconds,
            "student_fit_seconds": primary_fit_seconds,
            "capacity_matched_student_fit_seconds": matched_fit_seconds,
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
            "structural_length_matched_control_rule_transformer": matched_bundle.transformer,
            "structural_length_matched_control": matched_student,
            "calibrators": calibrators,
            "structural_length_matched_control_calibrators": matched_calibrators,
            "calibration_selection": None,
            "teacher_required_for_inference": False,
        },
        output_dir / "model.joblib",
    )
    return partition_metrics["test"]


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the structural-transfer rule student")
    parser.add_argument("--config", required=True)
    arguments = parser.parse_args()
    run(arguments.config)


if __name__ == "__main__":
    main()
