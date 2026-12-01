from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

import numpy as np
from scipy.special import expit

from cf_ruleshift.models import ProbabilityCalibrator

from .metrics import classification_metrics


CALIBRATION_PROTOCOL = "parallel_prespecified_variants_no_selection"
CALIBRATION_METHODS = ProbabilityCalibrator.METHODS
METRIC_KEYS = ("auroc", "average_precision", "log_loss", "brier_score")


@dataclass(frozen=True)
class CalibratedEvaluation:
    """Predictions and metrics for one fixed data partition."""

    score: np.ndarray
    raw_probability: np.ndarray
    calibrated_probabilities: dict[str, np.ndarray]
    raw_metrics: dict[str, float]
    calibrated_metrics: dict[str, dict[str, float]]


def teacher_student_probability_metrics(
    teacher_probability: np.ndarray,
    student_probability: np.ndarray,
) -> dict[str, float]:
    """Diagnostic output agreement; no metric is treated as the primary one."""

    teacher = np.asarray(teacher_probability, dtype=float).ravel()
    student = np.asarray(student_probability, dtype=float).ravel()
    if teacher.shape != student.shape or teacher.size == 0:
        raise ValueError("Teacher and student probabilities must align and be non-empty")
    if not np.all(np.isfinite(teacher)) or not np.all(np.isfinite(student)):
        raise ValueError("Teacher and student probabilities must be finite")
    if np.any((teacher < 0.0) | (teacher > 1.0)) or np.any(
        (student < 0.0) | (student > 1.0)
    ):
        raise ValueError("Teacher and student probabilities must lie in [0, 1]")
    difference = student - teacher
    return {
        "probability_mae": float(np.mean(np.abs(difference))),
        "probability_rmse": float(np.sqrt(np.mean(np.square(difference)))),
        "class_agreement_at_0_5": float(
            np.mean(
                (student >= 0.5)
                == (teacher >= 0.5)
            )
        ),
    }


def calibration_methods_from_config(config: Mapping[str, object]) -> tuple[str, ...]:
    methods = tuple(config.get("report_methods", CALIBRATION_METHODS))
    if len(methods) != len(set(methods)) or set(methods) != set(CALIBRATION_METHODS):
        raise ValueError(
            "Report identity, Platt, and isotonic exactly once without selection"
        )
    return methods


def fit_prespecified_calibrators(
    scores: np.ndarray,
    labels: np.ndarray,
    methods: tuple[str, ...] = CALIBRATION_METHODS,
) -> dict[str, ProbabilityCalibrator]:
    if len(methods) != len(set(methods)) or set(methods) != set(CALIBRATION_METHODS):
        raise ValueError(
            "Fit identity, Platt, and isotonic exactly once without selection"
        )
    return {
        method: ProbabilityCalibrator().fit_fixed(scores, labels, method=method)
        for method in methods
    }


def evaluate_scores(
    labels: np.ndarray,
    scores: np.ndarray,
    calibrators: Mapping[str, ProbabilityCalibrator],
) -> CalibratedEvaluation:
    score = np.asarray(scores, dtype=float).ravel()
    raw_probability = expit(score)
    calibrated = {
        method: calibrator.predict(score)
        for method, calibrator in calibrators.items()
    }
    return CalibratedEvaluation(
        score=score,
        raw_probability=raw_probability,
        calibrated_probabilities=calibrated,
        raw_metrics=classification_metrics(labels, raw_probability),
        calibrated_metrics={
            method: classification_metrics(labels, probability)
            for method, probability in calibrated.items()
        },
    )


def write_partition_metrics(
    output_dir: Path,
    partition: str,
    evaluation: CalibratedEvaluation,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / f"metrics_{partition}_by_calibration.json").write_text(
        json.dumps(evaluation.calibrated_metrics, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    for method, metrics in evaluation.calibrated_metrics.items():
        (output_dir / f"metrics_{partition}_{method}.json").write_text(
            json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8"
        )
    (output_dir / f"metrics_{partition}_uncalibrated.json").write_text(
        json.dumps(evaluation.raw_metrics, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def read_calibrated_metrics(path: Path) -> dict[str, dict[str, float]] | None:
    if not path.exists():
        return None
    value = json.loads(path.read_text(encoding="utf-8"))
    if set(value) != set(CALIBRATION_METHODS):
        raise ValueError(f"Unexpected calibration methods in {path}")
    for method, metrics in value.items():
        if set(metrics) != set(METRIC_KEYS):
            raise ValueError(f"Unexpected metric keys for {method} in {path}")
    return value


def calibrated_metric_deltas(
    method_metrics: Mapping[str, Mapping[str, float]],
    baseline_metrics: Mapping[str, Mapping[str, float]],
) -> dict[str, dict[str, float]]:
    if set(method_metrics) != set(CALIBRATION_METHODS):
        raise ValueError("Method metrics must contain all calibration variants")
    if set(baseline_metrics) != set(CALIBRATION_METHODS):
        raise ValueError("Baseline metrics must contain all calibration variants")
    return {
        method: {
            key: float(method_metrics[method][key] - baseline_metrics[method][key])
            for key in METRIC_KEYS
        }
        for method in CALIBRATION_METHODS
    }


def validate_common_run_records(
    complexity: Mapping[str, object], timing: Mapping[str, object]
) -> None:
    complexity_fields = {
        "candidate_rules",
        "active_rules",
        "max_active_rules",
        "max_conditions_per_candidate_rule",
        "max_conditions_per_active_rule",
        "max_conditions_per_rule",
        "total_active_conditions",
        "group_lasso_lambda",
        "ridge_rho",
        "calibration_protocol",
        "calibration_methods_reported",
        "student_solver_converged",
    }
    timing_fields = {
        "student_fit_seconds",
        "test_inference_seconds",
        "test_inference_ms_per_1000_rows",
        "total_pipeline_seconds",
    }
    missing_complexity = complexity_fields - set(complexity)
    missing_timing = timing_fields - set(timing)
    if missing_complexity:
        raise ValueError(
            f"Complexity record misses common fields: {sorted(missing_complexity)}"
        )
    if missing_timing:
        raise ValueError(f"Timing record misses common fields: {sorted(missing_timing)}")
    if complexity["calibration_protocol"] != CALIBRATION_PROTOCOL:
        raise ValueError("Unexpected calibration protocol")
    if set(complexity["calibration_methods_reported"]) != set(CALIBRATION_METHODS):
        raise ValueError("Unexpected reported calibration methods")
    if int(complexity["active_rules"]) > int(complexity["max_active_rules"]):
        raise ValueError("Active-rule count exceeds the configured budget")
    if int(complexity["max_conditions_per_candidate_rule"]) > int(
        complexity["max_conditions_per_rule"]
    ):
        raise ValueError("A candidate rule exceeds the configured length budget")
    if int(complexity["max_conditions_per_active_rule"]) > int(
        complexity["max_conditions_per_rule"]
    ):
        raise ValueError("An active rule exceeds the configured length budget")
