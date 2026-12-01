import json

import numpy as np
import pytest

from cf_ruleshift.evaluation import (
    CALIBRATION_METHODS,
    CALIBRATION_PROTOCOL,
    calibrated_metric_deltas,
    calibration_methods_from_config,
    evaluate_scores,
    fit_prespecified_calibrators,
    read_calibrated_metrics,
    teacher_student_probability_metrics,
    validate_common_run_records,
    write_partition_metrics,
)


def test_parallel_calibration_contract_fits_and_reports_all_variants(tmp_path):
    labels = np.tile([0, 1], 20)
    scores = np.linspace(-2.0, 2.0, labels.size)
    methods = calibration_methods_from_config(
        {"report_methods": ["platt", "identity", "isotonic"]}
    )
    calibrators = fit_prespecified_calibrators(scores, labels, methods)
    evaluation = evaluate_scores(labels, scores, calibrators)

    assert set(evaluation.calibrated_metrics) == set(CALIBRATION_METHODS)
    write_partition_metrics(tmp_path, "test", evaluation)
    restored = read_calibrated_metrics(
        tmp_path / "metrics_test_by_calibration.json"
    )
    assert restored == evaluation.calibrated_metrics


def test_calibration_contract_rejects_selection_or_duplicates():
    with pytest.raises(ValueError, match="exactly once"):
        calibration_methods_from_config({"report_methods": ["identity", "platt"]})
    with pytest.raises(ValueError, match="exactly once"):
        calibration_methods_from_config(
            {"report_methods": ["identity", "platt", "platt", "isotonic"]}
        )


def test_calibrated_metric_deltas_compare_like_with_like():
    baseline = {
        method: {
            "auroc": 0.7,
            "average_precision": 0.6,
            "log_loss": 0.5,
            "brier_score": 0.2,
        }
        for method in CALIBRATION_METHODS
    }
    candidate = json.loads(json.dumps(baseline))
    candidate["platt"]["auroc"] = 0.72
    assert calibrated_metric_deltas(candidate, baseline)["platt"]["auroc"] == pytest.approx(0.02)


def test_common_run_record_contract_requires_comparable_fields():
    complexity = {
        "candidate_rules": 1100,
        "active_rules": 64,
        "max_active_rules": 64,
        "max_conditions_per_candidate_rule": 3,
        "max_conditions_per_active_rule": 3,
        "max_conditions_per_rule": 3,
        "total_active_conditions": 150,
        "group_lasso_lambda": 0.0025,
        "ridge_rho": 0.0001,
        "calibration_protocol": CALIBRATION_PROTOCOL,
        "calibration_methods_reported": list(CALIBRATION_METHODS),
        "student_solver_converged": True,
    }
    timing = {
        "student_fit_seconds": 2.0,
        "test_inference_seconds": 0.1,
        "test_inference_ms_per_1000_rows": 1.0,
        "total_pipeline_seconds": 5.0,
    }
    validate_common_run_records(complexity, timing)
    with pytest.raises(ValueError, match="active_rules"):
        validate_common_run_records(
            {key: value for key, value in complexity.items() if key != "active_rules"},
            timing,
        )
    with pytest.raises(ValueError, match="exceeds the configured budget"):
        validate_common_run_records({**complexity, "active_rules": 65}, timing)
    with pytest.raises(ValueError, match="length budget"):
        validate_common_run_records(
            {**complexity, "max_conditions_per_active_rule": 4}, timing
        )
    with pytest.raises(ValueError, match="candidate rule"):
        validate_common_run_records(
            {**complexity, "max_conditions_per_candidate_rule": 4}, timing
        )


def test_teacher_student_metrics_are_diagnostic_and_row_aligned():
    metrics = teacher_student_probability_metrics(
        np.array([0.1, 0.8, 0.6]),
        np.array([0.2, 0.7, 0.4]),
    )
    assert metrics["probability_mae"] == pytest.approx(0.4 / 3.0)
    assert metrics["probability_rmse"] == pytest.approx(np.sqrt(0.06 / 3.0))
    assert metrics["class_agreement_at_0_5"] == pytest.approx(2.0 / 3.0)
    with pytest.raises(ValueError, match="align"):
        teacher_student_probability_metrics(np.array([0.1]), np.array([0.1, 0.2]))
