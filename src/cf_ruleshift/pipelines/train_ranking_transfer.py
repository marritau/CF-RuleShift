from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path
from typing import Any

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
    RankingTransferRuleStudent,
    build_label_only_pairs,
    build_teacher_guided_pairs,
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


FIXED_RANKING = {
    "beta": 0.2,
    "hard_negatives": 16,
    "random_negatives": 16,
    "agreement_weight": 1.0,
    "disagreement_weight": 0.25,
}
FIXED_STUDENT = {
    "max_active_rules": 64,
    "group_lasso_lambda": 0.0025,
    "ridge_rho": 1e-4,
}


def _require_fixed_protocol(config: dict[str, Any]) -> None:
    ranking = config["ranking_transfer"]
    student = config["student"]
    for name, expected in FIXED_RANKING.items():
        if name not in ranking or not np.isclose(float(ranking[name]), expected):
            raise ValueError(f"ranking_transfer.{name} must be fixed at {expected}")
    for name, expected in FIXED_STUDENT.items():
        if name not in student or not np.isclose(float(student[name]), expected):
            raise ValueError(f"student.{name} must be fixed at {expected}")
    if int(config["rules"]["max_conditions"]) != 3:
        raise ValueError("rules.max_conditions must be fixed at 3")


def _validate_baseline_splits(config: dict[str, Any], current: dict[str, Any]) -> None:
    configured = config["project"].get("baseline_output_dir")
    if not configured:
        return
    path = Path(configured) / "split_indices.json"
    if not path.exists():
        raise FileNotFoundError(f"Controlled comparison requires {path}")
    baseline = json.loads(path.read_text(encoding="utf-8"))
    if set(baseline) != set(current) or any(
        not np.array_equal(np.asarray(baseline[name]), np.asarray(current[name]))
        for name in current
    ):
        raise ValueError("Ranking and baseline split indices do not match")


def _validate_split_file(path: Path, current: dict[str, Any], *, source: str) -> None:
    if not path.exists():
        raise FileNotFoundError(f"{source} requires {path}")
    recorded = json.loads(path.read_text(encoding="utf-8"))
    if set(recorded) != set(current) or any(
        not np.array_equal(np.asarray(recorded[name]), np.asarray(current[name]))
        for name in current
    ):
        raise ValueError(f"{source} split indices do not match Ranking")


def _load_teacher_table(path, expected_indices, expected_labels, *, fold=False):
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
        raise ValueError("Reused teacher configuration does not match Ranking")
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
    predictions = TeacherPredictionBundle(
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
    )
    return predictions, metadata


def _fit_student(config, matrices, labels, pairs, lengths):
    method = config["ranking_transfer"]
    student = config["student"]
    return RankingTransferRuleStudent(
        ranking_beta=float(method["beta"]),
        max_active_rules=int(student["max_active_rules"]),
        group_lasso_lambda=float(student["group_lasso_lambda"]),
        ridge_rho=float(student["ridge_rho"]),
        max_iter=int(student["max_iter"]),
        tolerance=float(student.get("tolerance", 1e-6)),
        coefficient_tolerance=float(student.get("coefficient_tolerance", 1e-10)),
    ).fit(matrices["train"], labels, pairs, lengths)


def _variant_outputs(
    *, name, output_dir, student, matrices, labels, rule_bundle, config, fit_seconds,
    test_row_indices
):
    variant_started = time.perf_counter()
    filtered = rule_bundle.filtered
    output_dir.mkdir(parents=True, exist_ok=True)
    methods = calibration_methods_from_config(
        config["student"].get("calibration", {})
    )
    calibration_score = student.predict_logit(matrices["calibration"])
    calibrators = fit_prespecified_calibrators(
        calibration_score, labels["calibration"], methods
    )
    evaluations = {}
    for partition in ("validation", "test"):
        evaluation = evaluate_scores(
            labels[partition], student.predict_logit(matrices[partition]), calibrators
        )
        evaluations[partition] = evaluation
        write_partition_metrics(output_dir, partition, evaluation)
        full_score = student.predict_full_logit(matrices[partition])
        write_json(
            output_dir / f"metrics_{partition}_full_uncalibrated.json",
            classification_metrics(
                labels[partition],
                1.0 / (1.0 + np.exp(-np.clip(full_score, -709.0, 709.0))),
            ),
        )

    validation_full = student.predict_full_logit(matrices["validation"])
    validation_top = student.predict_logit(matrices["validation"])
    full_auroc = float(roc_auc_score(labels["validation"], validation_full))
    top_auroc = float(roc_auc_score(labels["validation"], validation_top))
    threshold = float(
        config["student"].get("selection", {}).get(
            "auroc_equivalence_threshold", 0.002
        )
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
            "note": "Diagnostic only; fixed beta, pair policy, and rule budget are not tuned.",
        },
    )

    inference_started = time.perf_counter()
    test_score = student.predict_logit(matrices["test"])
    test_inference_seconds = time.perf_counter() - inference_started
    if not np.allclose(test_score, student.reconstructed_logit(matrices["test"])):
        raise RuntimeError(f"Prediction reconstruction failed for {name}")
    active_lengths = [filtered.rules[index].length for index in student.active_rule_indices_]
    complexity = {
        "variant": name,
        "candidate_rules": len(filtered.rules),
        "candidate_rule_matrix_columns": int(matrices["train"].shape[1]),
        "expected_candidate_range": config["rules"].get("expected_candidate_range"),
        "candidate_range_check": (
            int(config["rules"]["expected_candidate_range"][0])
            <= len(filtered.rules)
            <= int(config["rules"]["expected_candidate_range"][1])
            if config["rules"].get("expected_candidate_range")
            else None
        ),
        "raw_rules": rule_bundle.raw_rule_count,
        "raw_rules_by_source": rule_bundle.raw_source_counts,
        "syntactically_unique_rules": rule_bundle.unique_rule_count,
        "syntactically_unique_rules_by_source": rule_bundle.unique_source_counts,
        "filtered_rules_by_source": dict(
            Counter(rule.source for rule in filtered.rules)
        ),
        "active_rules": int(student.active_rule_indices_.size),
        "max_active_rules": int(config["student"]["max_active_rules"]),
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
        "ranking_beta": student.ranking_beta,
        "group_lasso_lambda": student.group_lasso_lambda,
        "ridge_rho": student.ridge_rho,
        "calibration_protocol": CALIBRATION_PROTOCOL,
        "calibration_methods_reported": list(methods),
        "student_solver_iterations": int(student.n_iter_),
        "student_solver_converged": bool(student.converged_),
        "filter_removed": filtered.removed,
    }
    timing = {
        "student_fit_seconds": fit_seconds,
        "test_inference_seconds": test_inference_seconds,
        "test_inference_ms_per_1000_rows": (
            test_inference_seconds / len(labels["test"]) * 1_000_000
        ),
        "total_pipeline_seconds": fit_seconds + time.perf_counter() - variant_started,
    }
    validate_common_run_records(complexity, timing)
    write_json(output_dir / "complexity.json", complexity)
    write_json(output_dir / "timing.json", timing)
    pd.DataFrame(
        {
            "row_index": test_row_indices,
            "y_true": labels["test"],
            "raw_score": evaluations["test"].score,
            "probability_uncalibrated": evaluations["test"].raw_probability,
            **{
                f"probability_{method}": probability
                for method, probability in evaluations[
                    "test"
                ].calibrated_probabilities.items()
            },
        }
    ).to_csv(output_dir / "predictions_test.csv", index=False)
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
    return {
        "metrics": evaluations["test"].calibrated_metrics,
        "raw_probability": evaluations["test"].raw_probability,
        "calibrators": calibrators,
    }


def run(
    config_path: str | Path,
    *,
    teacher_factory: TeacherFactory | None = None,
) -> dict[str, dict[str, dict[str, float]]]:
    experiment = prepare_experiment(config_path)
    config = experiment.config
    _require_fixed_protocol(config)
    _validate_baseline_splits(config, experiment.splits.indices())
    rule_bundle = build_baseline_rule_matrices(experiment)
    output_dir = experiment.output_dir
    labels = experiment.labels
    train_y = labels["train"]
    filtered = rule_bundle.filtered
    lengths = np.asarray([rule.length for rule in filtered.rules], dtype=int)

    teacher_config = config["teacher"]
    teacher_source = config["project"].get("teacher_predictions_dir")
    if teacher_factory is None:
        if not teacher_source:
            raise ValueError(
                "Real Ranking runs must set project.teacher_predictions_dir "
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
            train_y,
            {
                name: experiment.features[name]
                for name in ("validation", "calibration", "test")
            },
            cv_folds=int(teacher_config["cross_fitting_folds"]),
            random_state=experiment.seed,
        )
        source_teacher_metadata = teacher_metadata(
            teacher_config, teacher_predictions
        )
        teacher_reused = False
    method = config["ranking_transfer"]
    guided_pairs = build_teacher_guided_pairs(
        train_y,
        teacher_predictions.train_oof,
        hard_negatives=int(method["hard_negatives"]),
        random_negatives=int(method["random_negatives"]),
        agreement_weight=float(method["agreement_weight"]),
        disagreement_weight=float(method["disagreement_weight"]),
        random_state=experiment.seed,
    )
    control_pairs = build_label_only_pairs(
        train_y,
        negatives_per_positive=(
            int(method["hard_negatives"]) + int(method["random_negatives"])
        ),
        random_state=experiment.seed,
    )

    guided_started = time.perf_counter()
    guided_student = _fit_student(
        config, rule_bundle.matrices, train_y, guided_pairs, lengths
    )
    guided_seconds = time.perf_counter() - guided_started
    control_started = time.perf_counter()
    control_student = _fit_student(
        config, rule_bundle.matrices, train_y, control_pairs, lengths
    )
    control_seconds = time.perf_counter() - control_started

    guided = _variant_outputs(
        name="teacher_guided_ranking",
        output_dir=output_dir / "teacher_guided",
        student=guided_student,
        matrices=rule_bundle.matrices,
        labels=labels,
        rule_bundle=rule_bundle,
        config=config,
        fit_seconds=guided_seconds,
        test_row_indices=experiment.splits.test.index,
    )
    control = _variant_outputs(
        name="ranking_without_teacher",
        output_dir=output_dir / "no_teacher",
        student=control_student,
        matrices=rule_bundle.matrices,
        labels=labels,
        rule_bundle=rule_bundle,
        config=config,
        fit_seconds=control_seconds,
        test_row_indices=experiment.splits.test.index,
    )

    hard_count = int(np.count_nonzero(guided_pairs.is_hard))
    agrees = np.isclose(guided_pairs.weights, float(method["agreement_weight"]))
    write_json(
        output_dir / "pair_summary.json",
        {
            "pair_count": int(guided_pairs.weights.size),
            "positive_rows": int(np.unique(guided_pairs.positive_indices).size),
            "hard_pairs": hard_count,
            "random_pairs": int(guided_pairs.weights.size - hard_count),
            "teacher_agreement_pairs": int(np.count_nonzero(agrees)),
            "teacher_disagreement_pairs": int(np.count_nonzero(~agrees)),
            "direction": "ground_truth_positive_above_ground_truth_negative",
            "hard_negative_policy": "global negatives with largest teacher probability",
            "random_negative_policy": "uniform without replacement from remaining negatives, independently per positive",
            "teacher_role": "negative_selection_and_pair_weight_only",
            **FIXED_RANKING,
        },
    )
    write_json(
        output_dir / "ranking_control_summary.json",
        {
            "pair_count": int(control_pairs.weights.size),
            "direction": "ground_truth_positive_above_ground_truth_negative",
            "negative_selection": "uniform_random_without_teacher",
            "pair_weight": 1.0,
            "ranking_beta": control_student.ranking_beta,
        },
    )
    write_json(
        output_dir / "teacher_metadata.json",
        {
            **source_teacher_metadata,
            "predictions_reused": teacher_reused,
            "predictions_source_dir": str(teacher_source) if teacher_reused else None,
        },
    )
    write_teacher_prediction_tables(
        output_dir,
        teacher_predictions,
        train_row_indices=experiment.splits.train.index,
        train_labels=train_y,
        held_out_row_indices={
            name: getattr(experiment.splits, name).index
            for name in ("validation", "calibration", "test")
        },
        held_out_labels={
            name: labels[name] for name in ("validation", "calibration", "test")
        },
    )
    write_json(
        output_dir / "teacher_metrics.json",
        {
            name: classification_metrics(labels[name], probability)
            for name, probability in teacher_predictions.held_out.items()
        },
    )
    write_json(
        output_dir / "teacher_student_test_diagnostics.json",
        teacher_student_probability_metrics(
            teacher_predictions.held_out["test"], guided["raw_probability"]
        ),
    )

    baseline_dir = Path(config["project"].get("baseline_output_dir", ""))
    baseline_metrics = (
        read_calibrated_metrics(baseline_dir / "metrics_test_by_calibration.json")
        if str(baseline_dir)
        else None
    )
    comparison: dict[str, Any] = {
        "teacher_guided_ranking": guided["metrics"],
        "ranking_without_teacher": control["metrics"],
    }
    if baseline_metrics is not None:
        comparison["baseline"] = baseline_metrics
        comparison["delta_teacher_guided_minus_baseline"] = calibrated_metric_deltas(
            guided["metrics"], baseline_metrics
        )
        comparison["delta_no_teacher_minus_baseline"] = calibrated_metric_deltas(
            control["metrics"], baseline_metrics
        )
    comparison["delta_teacher_guided_minus_no_teacher"] = calibrated_metric_deltas(
        guided["metrics"], control["metrics"]
    )
    write_json(output_dir / "comparison.json", comparison)
    write_json(
        output_dir / "timing.json",
        {
            "rule_generation_seconds": rule_bundle.generation_seconds,
            "teacher_prediction_seconds": teacher_predictions.total_teacher_seconds,
            "teacher_prediction_seconds_current_run": (
                0.0 if teacher_reused else teacher_predictions.total_teacher_seconds
            ),
            "teacher_predictions_reused": teacher_reused,
            "teacher_cross_fitting_seconds": teacher_predictions.cross_fitting_seconds,
            "teacher_held_out_seconds": teacher_predictions.held_out_fit_predict_seconds,
            "teacher_guided_student_fit_seconds": guided_seconds,
            "no_teacher_student_fit_seconds": control_seconds,
            "total_pipeline_seconds": time.perf_counter() - experiment.started_at,
        },
    )
    joblib.dump(
        {
            "preprocessor": experiment.preprocessor,
            "rule_transformer": rule_bundle.transformer,
            "teacher_guided_student": guided_student,
            "ranking_without_teacher_student": control_student,
            "teacher_guided_calibrators": guided["calibrators"],
            "ranking_without_teacher_calibrators": control["calibrators"],
            "teacher_required_for_inference": False,
            "calibration_protocol": CALIBRATION_PROTOCOL,
        },
        output_dir / "model.joblib",
    )
    return {
        "teacher_guided_ranking": guided["metrics"],
        "ranking_without_teacher": control["metrics"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train both fixed ranking variants")
    parser.add_argument("--config", required=True)
    arguments = parser.parse_args()
    run(arguments.config)


if __name__ == "__main__":
    main()
