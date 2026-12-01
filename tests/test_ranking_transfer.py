import json

import joblib
import numpy as np
import pandas as pd
import yaml
from scipy import sparse
from sklearn.linear_model import LogisticRegression

from cf_ruleshift.models import (
    RankingPairs,
    RankingTransferRuleStudent,
    SparseRuleLogisticBaseline,
    build_teacher_guided_pairs,
    build_label_only_pairs,
)
from cf_ruleshift.pipelines.train_ranking_transfer import run
from cf_ruleshift.pipelines.train_ranking_transfer import _require_fixed_protocol


class _LogisticTeacher:
    def fit(self, features, labels):
        self.model = LogisticRegression(max_iter=1000).fit(features, labels)
        return self

    def predict_proba(self, features):
        return self.model.predict_proba(features)


def test_pairs_use_label_direction_hard_negatives_and_fixed_weights():
    labels = np.array([1, 1, 0, 0, 0, 0, 0])
    teacher = np.array([0.8, 0.1, 0.9, 0.7, 0.5, 0.3, 0.2])
    pairs = build_teacher_guided_pairs(
        labels,
        teacher,
        hard_negatives=2,
        random_negatives=2,
        random_state=5,
    )
    assert np.all(labels[pairs.positive_indices] == 1)
    assert np.all(labels[pairs.negative_indices] == 0)
    for positive in np.flatnonzero(labels == 1):
        selected = pairs.negative_indices[pairs.positive_indices == positive]
        assert {2, 3}.issubset(set(selected))
        assert selected.size == 4
        assert np.unique(selected).size == 4
        hard = pairs.negative_indices[
            (pairs.positive_indices == positive) & pairs.is_hard
        ]
        random = pairs.negative_indices[
            (pairs.positive_indices == positive) & ~pairs.is_hard
        ]
        assert set(hard).isdisjoint(set(random))
    expected = np.where(
        teacher[pairs.positive_indices] > teacher[pairs.negative_indices], 1.0, 0.25
    )
    assert np.array_equal(pairs.weights, expected)


def test_label_only_pair_control_has_matching_count_and_no_teacher_weights():
    labels = np.array([1, 1, 0, 0, 0, 0, 0])
    pairs = build_label_only_pairs(labels, negatives_per_positive=4, random_state=5)
    assert pairs.weights.size == 8
    assert np.all(labels[pairs.positive_indices] == 1)
    assert np.all(labels[pairs.negative_indices] == 0)
    assert np.all(pairs.weights == 1.0)
    assert not np.any(pairs.is_hard)


def test_fixed_pair_count_is_not_silently_reduced():
    labels = np.array([1, 0, 0, 0])
    teacher = np.array([0.8, 0.7, 0.6, 0.5])
    with np.testing.assert_raises_regex(ValueError, "at least 4 distinct"):
        build_teacher_guided_pairs(
            labels, teacher, hard_negatives=2, random_negatives=2
        )
    with np.testing.assert_raises_regex(ValueError, "at least 4 distinct"):
        build_label_only_pairs(labels, negatives_per_positive=4)


def test_ranking_smooth_gradient_matches_finite_differences():
    matrix = sparse.csr_matrix(
        [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [0.0, 0.0]]
    )
    labels = np.array([1.0, 0.0, 1.0, 0.0])
    pairs = RankingPairs(
        positive_indices=np.array([0, 2]),
        negative_indices=np.array([1, 3]),
        weights=np.array([1.0, 0.25]),
        is_hard=np.array([True, False]),
    )
    coefficients = np.array([0.2, -0.4])
    intercept = -0.1
    model = RankingTransferRuleStudent(ranking_beta=0.2, ridge_rho=1e-4)
    gradient, intercept_gradient = model._smooth_gradient(
        matrix, labels, pairs, coefficients, intercept
    )
    epsilon = 1e-6
    numerical = np.empty_like(coefficients)
    for index in range(coefficients.size):
        step = np.zeros_like(coefficients)
        step[index] = epsilon
        numerical[index] = (
            model._smooth_objective(
                matrix, labels, pairs, coefficients + step, intercept
            )
            - model._smooth_objective(
                matrix, labels, pairs, coefficients - step, intercept
            )
        ) / (2 * epsilon)
    numerical_intercept = (
        model._smooth_objective(matrix, labels, pairs, coefficients, intercept + epsilon)
        - model._smooth_objective(matrix, labels, pairs, coefficients, intercept - epsilon)
    ) / (2 * epsilon)
    assert np.allclose(gradient, numerical, atol=1e-7)
    assert np.isclose(intercept_gradient, numerical_intercept, atol=1e-7)


def test_ranking_loss_matches_label_directed_logistic_pair_formula():
    matrix = sparse.csr_matrix([[1.0], [0.0]])
    labels = np.array([1.0, 0.0])
    pairs = RankingPairs(
        positive_indices=np.array([0]),
        negative_indices=np.array([1]),
        weights=np.array([0.25]),
        is_hard=np.array([False]),
    )
    model = RankingTransferRuleStudent(ranking_beta=0.2, ridge_rho=0.0)
    coefficient = np.array([0.7])
    observed = model._smooth_objective(
        matrix, labels, pairs, coefficient, intercept=-0.1
    )
    logits = np.array([0.6, -0.1])
    supervised = np.mean(np.logaddexp(0.0, logits) - labels * logits)
    expected = supervised + 0.2 * 0.25 * np.logaddexp(0.0, -0.7)
    assert np.isclose(observed, expected)


def test_student_rejects_pairs_whose_indices_reverse_label_direction():
    pairs = RankingPairs(
        positive_indices=np.array([1]),
        negative_indices=np.array([0]),
        weights=np.array([1.0]),
        is_hard=np.array([False]),
    )
    with np.testing.assert_raises_regex(ValueError, "start with a positive"):
        RankingTransferRuleStudent(max_iter=2).fit(
            sparse.csr_matrix([[1.0], [0.0]]),
            np.array([1, 0]),
            pairs,
            np.array([1]),
        )


def test_protocol_constants_cannot_be_tuned_in_config():
    config = {
        "ranking_transfer": {
            "beta": 0.2,
            "hard_negatives": 16,
            "random_negatives": 16,
            "agreement_weight": 1.0,
            "disagreement_weight": 0.25,
        },
        "student": {
            "max_active_rules": 64,
            "group_lasso_lambda": 0.0025,
            "ridge_rho": 1e-4,
        },
        "rules": {"max_conditions": 3},
    }
    _require_fixed_protocol(config)
    config["ranking_transfer"]["beta"] = 0.3
    with np.testing.assert_raises_regex(ValueError, "beta must be fixed"):
        _require_fixed_protocol(config)


def test_beta_zero_reproduces_label_only_solver():
    rng = np.random.default_rng(81)
    rules = sparse.csr_matrix(rng.integers(0, 2, size=(260, 10)))
    labels = rng.binomial(
        1, 1 / (1 + np.exp(-(-0.6 + 1.4 * rules[:, 3].toarray().ravel())))
    )
    teacher = rng.uniform(size=labels.size)
    pairs = build_teacher_guided_pairs(
        labels, teacher, hard_negatives=2, random_negatives=2
    )
    lengths = np.ones(10, dtype=int)
    baseline = SparseRuleLogisticBaseline(max_active_rules=6, max_iter=2000).fit(
        rules, labels, lengths
    )
    ranking = RankingTransferRuleStudent(
        ranking_beta=0.0, max_active_rules=6, max_iter=2000
    ).fit(rules, labels, pairs, lengths)
    assert np.allclose(ranking.full_coefficients_, baseline.full_coefficients_)
    assert np.isclose(ranking.intercept_, baseline.intercept_)


def test_ranking_pipeline_writes_pairs_and_deployable_student(tmp_path):
    rng = np.random.default_rng(21)
    n_rows = 320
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
        "ranking_transfer": {
            "beta": 0.2,
            "hard_negatives": 16,
            "random_negatives": 16,
            "agreement_weight": 1.0,
            "disagreement_weight": 0.25,
        },
        "student": {
            "max_active_rules": 64,
            "group_lasso_lambda": 0.0025,
            "ridge_rho": 0.0001,
            "max_iter": 2000,
            "tolerance": 0.000001,
            "selection": {"auroc_equivalence_threshold": 0.002},
            "calibration": {"report_methods": ["identity", "platt", "isotonic"]},
        },
    }
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    metrics = run(config_path, teacher_factory=lambda seed: _LogisticTeacher())
    expected = {
        "pair_summary.json",
        "ranking_control_summary.json",
        "teacher_predictions_train_oof.csv",
        "comparison.json",
        "model.joblib",
    }
    assert expected.issubset({path.name for path in output_dir.iterdir()})
    pair_summary = json.loads((output_dir / "pair_summary.json").read_text())
    assert pair_summary["pair_count"] > 0
    assert pair_summary["direction"] == (
        "ground_truth_positive_above_ground_truth_negative"
    )
    complexity = json.loads(
        (output_dir / "teacher_guided" / "complexity.json").read_text()
    )
    control_complexity = json.loads(
        (output_dir / "no_teacher" / "complexity.json").read_text()
    )
    assert complexity["active_rules"] <= 64
    assert control_complexity["active_rules"] <= 64
    assert complexity["ranking_beta"] == 0.2
    assert set(metrics) == {"teacher_guided_ranking", "ranking_without_teacher"}
    assert set(metrics["teacher_guided_ranking"]) == {
        "identity", "platt", "isotonic"
    }
    deployment = joblib.load(output_dir / "model.joblib")
    assert "teacher" not in deployment
    assert deployment["teacher_required_for_inference"] is False

    reused_output = tmp_path / "outputs_reused"
    config["project"] = {
        "random_seed": 42,
        "output_dir": str(reused_output),
        "teacher_predictions_dir": str(output_dir),
    }
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    reused_metrics = run(config_path)
    assert reused_metrics.keys() == metrics.keys()
    reused_metadata = json.loads(
        (reused_output / "teacher_metadata.json").read_text()
    )
    assert reused_metadata["predictions_reused"] is True
