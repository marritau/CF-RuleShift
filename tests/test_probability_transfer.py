import json

import numpy as np
import pandas as pd
import yaml
from scipy import sparse
from sklearn.linear_model import LogisticRegression

from cf_ruleshift.models import (
    ProbabilityCalibrator,
    ProbabilityTransferRuleStudent,
    SparseRuleLogisticBaseline,
)
from cf_ruleshift.pipelines.train_probability_transfer import run
from cf_ruleshift.teachers import generate_teacher_predictions


class _RecordingTeacher:
    def __init__(self, audit):
        self.audit = audit

    def fit(self, features, labels):
        self.context = set(np.asarray(features)[:, 0].astype(int))
        self.audit.append({"context": self.context, "queries": None})
        self.entry = self.audit[-1]
        self.prevalence = float(np.mean(labels))
        return self

    def predict_proba(self, features):
        queries = set(np.asarray(features)[:, 0].astype(int))
        self.entry["queries"] = queries
        positive = np.full(len(features), self.prevalence)
        return np.column_stack([1 - positive, positive])


class _LogisticTeacher:
    def fit(self, features, labels):
        self.model = LogisticRegression(max_iter=1000).fit(features, labels)
        return self

    def predict_proba(self, features):
        return self.model.predict_proba(features)


def test_cross_fitting_excludes_each_query_from_teacher_context():
    n_rows = 90
    features = np.column_stack([np.arange(n_rows), np.linspace(-1, 1, n_rows)])
    labels = np.tile([0, 1], n_rows // 2)
    audit = []
    result = generate_teacher_predictions(
        lambda seed: _RecordingTeacher(audit),
        features,
        labels,
        {"validation": np.column_stack([np.arange(100, 110), np.zeros(10)])},
        cv_folds=3,
        random_state=7,
    )
    assert len(audit) == 4
    for fold in audit[:3]:
        assert fold["context"].isdisjoint(fold["queries"])
    assert np.all(result.fold_ids >= 0)
    assert result.train_oof.shape == (n_rows,)
    assert result.held_out["validation"].shape == (10,)


def test_probability_student_uses_soft_targets_and_respects_budget():
    rng = np.random.default_rng(15)
    rules = sparse.csr_matrix(rng.integers(0, 2, size=(320, 14)))
    teacher = 1 / (1 + np.exp(-(-0.7 + 2.2 * rules[:, 4].toarray().ravel())))
    labels = rng.binomial(1, teacher)
    model = ProbabilityTransferRuleStudent(
        alpha=0.5,
        loss_combination="additive",
        max_active_rules=5,
        max_iter=3000,
    ).fit(rules[:250], labels[:250], teacher[:250], np.ones(14, dtype=int))
    assert model.active_rule_indices_.size <= 5
    assert model.loss_combination == "additive"
    assert np.allclose(
        model.predict_logit(rules[250:]), model.reconstructed_logit(rules[250:])
    )


def test_probability_smooth_gradient_matches_finite_differences():
    matrix = sparse.csr_matrix([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    labels = np.array([1.0, 0.0, 1.0])
    teacher = np.array([0.8, 0.3, 0.6])
    coefficients = np.array([0.2, -0.4])
    intercept = -0.1
    model = ProbabilityTransferRuleStudent(alpha=0.5, ridge_rho=1e-4)
    gradient, intercept_gradient = model._smooth_gradient(
        matrix, labels, teacher, coefficients, intercept
    )
    epsilon = 1e-6
    numerical = np.empty_like(coefficients)
    for index in range(coefficients.size):
        step = np.zeros_like(coefficients)
        step[index] = epsilon
        numerical[index] = (
            model._smooth_objective(
                matrix, labels, teacher, coefficients + step, intercept
            )
            - model._smooth_objective(
                matrix, labels, teacher, coefficients - step, intercept
            )
        ) / (2 * epsilon)
    numerical_intercept = (
        model._smooth_objective(
            matrix, labels, teacher, coefficients, intercept + epsilon
        )
        - model._smooth_objective(
            matrix, labels, teacher, coefficients, intercept - epsilon
        )
    ) / (2 * epsilon)
    assert np.allclose(gradient, numerical, atol=1e-7)
    assert np.isclose(intercept_gradient, numerical_intercept, atol=1e-7)


def test_probability_loss_matches_manual_soft_target_bce():
    matrix = sparse.csr_matrix([[0.0], [1.0]])
    labels = np.array([0.0, 1.0])
    teacher = np.array([0.25, 0.8])
    coefficients = np.array([0.7])
    intercept = -0.2
    alpha = 0.5
    model = ProbabilityTransferRuleStudent(alpha=alpha, ridge_rho=0.0)
    logits = np.array([intercept, intercept + coefficients[0]])
    label_bce = np.mean(np.logaddexp(0.0, logits) - labels * logits)
    teacher_bce = np.mean(np.logaddexp(0.0, logits) - teacher * logits)
    expected = label_bce + alpha * teacher_bce
    actual = model._smooth_objective(
        matrix, labels, teacher, coefficients, intercept
    )
    assert np.isclose(actual, expected)


def test_alpha_zero_reproduces_label_only_solver():
    rng = np.random.default_rng(81)
    rules = sparse.csr_matrix(rng.integers(0, 2, size=(260, 10)))
    labels = rng.binomial(
        1, 1 / (1 + np.exp(-(-0.6 + 1.4 * rules[:, 3].toarray().ravel())))
    )
    lengths = np.ones(10, dtype=int)
    baseline = SparseRuleLogisticBaseline(max_active_rules=6, max_iter=2000).fit(
        rules, labels, lengths
    )
    transfer = ProbabilityTransferRuleStudent(
        alpha=0.0, max_active_rules=6, max_iter=2000
    ).fit(rules, labels, np.full(labels.size, 0.5), lengths)
    assert np.allclose(transfer.full_coefficients_, baseline.full_coefficients_)
    assert np.isclose(transfer.intercept_, baseline.intercept_)


def test_fixed_calibration_fits_each_method_without_selection():
    scores = np.array([-2.0, -0.8, -0.2, 0.3, 1.1, 2.4])
    labels = np.array([0, 0, 1, 0, 1, 1])
    for method in ProbabilityCalibrator.METHODS:
        calibrator = ProbabilityCalibrator().fit_fixed(
            scores, labels, method=method
        )
        probability = calibrator.predict(scores)
        assert calibrator.method_ == method
        assert np.all(np.isfinite(probability))
        assert np.all((probability >= 0.0) & (probability <= 1.0))


def test_probability_pipeline_writes_teacher_and_student_artifacts(tmp_path):
    rng = np.random.default_rng(21)
    n_rows = 300
    frame = pd.DataFrame(
        {
            "PageValues": rng.normal(10, 5, n_rows),
            "BounceRates": rng.uniform(0, 0.3, n_rows),
            "Month": rng.choice(["May", "Nov", "Dec"], n_rows),
        }
    )
    logit = -1.1 + 1.8 * (frame["PageValues"] > 10) - 1.0 * (
        frame["BounceRates"] > 0.15
    )
    frame["Revenue"] = rng.binomial(1, 1 / (1 + np.exp(-logit)))
    csv_path = tmp_path / "data.csv"
    output_dir = tmp_path / "outputs"
    frame.to_csv(csv_path, index=False)
    config = {
        "project": {"random_seed": 42, "output_dir": str(output_dir)},
        "data": {
            "path": str(csv_path),
            "target": "Revenue",
            "split": {
                "train": 0.6,
                "validation": 0.2,
                "calibration": 0.1,
                "test": 0.1,
            },
        },
        "rules": {
            "max_conditions": 3,
            "min_support": 0.02,
            "max_support": 0.98,
            "generators": {
                "extratrees": {
                    "enabled": True,
                    "n_estimators": 10,
                    "max_depth": 3,
                    "min_samples_leaf": 3,
                    "class_weight": "balanced",
                },
                "xgboost": {"enabled": False},
            },
        },
        "teacher": {"type": "fake", "cross_fitting_folds": 3},
        "probability_transfer": {
            "alpha": 0.5,
            "temperature": 1.0,
            "loss_combination": "additive",
        },
        "student": {
                "max_active_rules": 64,
            "group_lasso_lambda": 0.0025,
            "ridge_rho": 0.0001,
            "max_iter": 2000,
            "tolerance": 0.000001,
            "selection": {"auroc_equivalence_threshold": 0.002},
            "calibration": {
                "report_methods": ["identity", "platt", "isotonic"]
            },
        },
    }
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    metrics = run(config_path, teacher_factory=lambda seed: _LogisticTeacher())
    expected = {
        "teacher_predictions_train_oof.csv",
        "teacher_predictions_test.csv",
        "teacher_metrics.json",
        "teacher_student_metrics.json",
        "teacher_metadata.json",
        "metrics_test_by_calibration.json",
        "metrics_test_identity.json",
        "metrics_test_platt.json",
        "metrics_test_isotonic.json",
        "complexity.json",
        "timing.json",
        "model.joblib",
    }
    assert expected.issubset({path.name for path in output_dir.iterdir()})
    complexity = json.loads((output_dir / "complexity.json").read_text())
    assert complexity["active_rules"] <= 64
    assert complexity["max_conditions_per_active_rule"] <= 3
    assert complexity["alpha"] == 0.5
    assert complexity["loss_combination"] == "additive"
    assert complexity["calibration_protocol"] == (
        "parallel_prespecified_variants_no_selection"
    )
    assert set(metrics) == {"identity", "platt", "isotonic"}
    for method_metrics in metrics.values():
        assert 0.0 <= method_metrics["auroc"] <= 1.0
    import joblib

    deployment = joblib.load(output_dir / "model.joblib")
    assert "teacher" not in deployment
    assert set(deployment["calibrators"]) == {"identity", "platt", "isotonic"}
    assert deployment["calibration_protocol"] == (
        "parallel_prespecified_variants_no_selection"
    )
    assert deployment["teacher_required_for_inference"] is False


def test_probability_pipeline_rejects_mismatched_baseline_splits(tmp_path):
    """A baseline comparison is invalid when external row assignments differ."""

    rng = np.random.default_rng(23)
    n_rows = 240
    frame = pd.DataFrame(
        {
            "PageValues": rng.normal(size=n_rows),
            "Revenue": np.tile([0, 1], n_rows // 2),
        }
    )
    csv_path = tmp_path / "data.csv"
    output_dir = tmp_path / "probability"
    baseline_dir = tmp_path / "baseline"
    frame.to_csv(csv_path, index=False)
    baseline_dir.mkdir()
    calibration_metrics = {
        method: {
            "auroc": 0.5,
            "average_precision": 0.5,
            "log_loss": 0.7,
            "brier_score": 0.25,
        }
        for method in ProbabilityCalibrator.METHODS
    }
    (baseline_dir / "metrics_test_by_calibration.json").write_text(
        json.dumps(calibration_metrics), encoding="utf-8"
    )
    (baseline_dir / "split_indices.json").write_text(
        json.dumps({"train": [999]}), encoding="utf-8"
    )
    config = {
        "project": {
            "random_seed": 42,
            "output_dir": str(output_dir),
            "baseline_output_dir": str(baseline_dir),
        },
        "data": {
            "path": str(csv_path),
            "target": "Revenue",
            "split": {"train": 0.6, "validation": 0.2, "calibration": 0.1, "test": 0.1},
        },
        "rules": {
            "max_conditions": 3,
            "min_support": 0.02,
            "max_support": 0.98,
            "generators": {
                "extratrees": {
                    "enabled": True,
                    "n_estimators": 8,
                    "max_depth": 2,
                    "min_samples_leaf": 3,
                    "class_weight": "balanced",
                },
                "xgboost": {"enabled": False},
            },
        },
        "teacher": {"type": "fake", "cross_fitting_folds": 3},
        "probability_transfer": {"alpha": 0.5, "temperature": 1.0, "loss_combination": "additive"},
        "student": {
                "max_active_rules": 64,
            "group_lasso_lambda": 0.0025,
            "ridge_rho": 0.0001,
            "max_iter": 500,
            "calibration": {"report_methods": ["identity", "platt", "isotonic"]},
        },
    }
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    with np.testing.assert_raises_regex(RuntimeError, "different external splits"):
        run(config_path, teacher_factory=lambda seed: _LogisticTeacher())
