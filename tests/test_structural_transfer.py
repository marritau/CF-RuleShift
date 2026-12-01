import json

import joblib
import numpy as np
import pandas as pd
import yaml
from sklearn.linear_model import LogisticRegression

from cf_ruleshift.models import SparseRuleLogisticBaseline
from cf_ruleshift.pipelines.train_structural_transfer import run


class _LogisticTeacher:
    def fit(self, features, labels):
        self.model = LogisticRegression(max_iter=1000).fit(features, labels)
        return self

    def predict_proba(self, features):
        return self.model.predict_proba(features)


def _config(csv_path, output_dir):
    return {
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
        "structural_transfer": {
            "strategy": "auxiliary_pool",
            "max_conditions": 3,
            "min_support": 0.02,
            "max_support": 0.98,
            "generators": {
                "extratrees": {
                    "enabled": True,
                    "n_estimators": 10,
                    "max_depth": 3,
                    "min_samples_leaf": 3,
                },
                "xgboost": {"enabled": False},
            },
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


def test_structural_pipeline_changes_pool_but_fits_label_only_student(tmp_path):
    rng = np.random.default_rng(31)
    n_rows = 360
    frame = pd.DataFrame(
        {
            "PageValues": rng.normal(10, 5, n_rows),
            "BounceRates": rng.uniform(0, 0.3, n_rows),
            "Month": rng.choice(["May", "Nov", "Dec"], n_rows),
        }
    )
    logit = -1.0 + 1.7 * (frame["PageValues"] > 10) - 0.9 * (
        frame["BounceRates"] > 0.15
    )
    frame["Revenue"] = rng.binomial(1, 1 / (1 + np.exp(-logit)))
    csv_path = tmp_path / "data.csv"
    output_dir = tmp_path / "outputs"
    frame.to_csv(csv_path, index=False)
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        yaml.safe_dump(_config(csv_path, output_dir)), encoding="utf-8"
    )

    metrics = run(config_path, teacher_factory=lambda seed: _LogisticTeacher())
    pool = json.loads((output_dir / "structural_pool.json").read_text())
    complexity = json.loads((output_dir / "complexity.json").read_text())
    assert pool["teacher_raw_rules"] > 0
    assert pool["student_target"] == "ground_truth_labels_only"
    assert pool["teacher_role"] == "candidate_rule_generation_only"
    assert complexity["candidate_rules"] == complexity["candidate_rule_matrix_columns"]
    assert complexity["active_rules"] <= 64
    assert set(metrics) == {"identity", "platt", "isotonic"}
    control = json.loads(
        (output_dir / "structural_length_matched_control.json").read_text()
    )
    assert control["candidate_rules"] == control["baseline_candidate_rules"]
    assert control["length_histogram"] == control["baseline_length_histogram"]
    control_dir = output_dir / "capacity_matched_control"
    assert (control_dir / "metrics_test_by_calibration.json").exists()
    control_complexity = json.loads((control_dir / "complexity.json").read_text())
    assert control_complexity["active_rules"] <= 64
    assert (
        control_complexity["nonzero_rules_before_top_k"]
        >= control_complexity["active_rules"]
    )

    deployment = joblib.load(output_dir / "model.joblib")
    assert isinstance(deployment["student"], SparseRuleLogisticBaseline)
    assert isinstance(
        deployment["structural_length_matched_control"], SparseRuleLogisticBaseline
    )
    prepared = deployment["preprocessor"].transform(frame.drop(columns=["Revenue"]))
    primary_matrix = deployment["rule_transformer"].transform(prepared)
    control_matrix = deployment[
        "structural_length_matched_control_rule_transformer"
    ].transform(prepared)
    assert deployment["student"].predict_proba(primary_matrix).shape == (n_rows, 2)
    assert deployment["structural_length_matched_control"].predict_proba(
        control_matrix
    ).shape == (n_rows, 2)
    assert "teacher" not in deployment
    assert deployment["teacher_required_for_inference"] is False


def test_structural_outputs_preserve_teacher_rule_provenance(tmp_path):
    rng = np.random.default_rng(8)
    n_rows = 360
    frame = pd.DataFrame(
        {
            "x1": rng.normal(size=n_rows),
            "x2": rng.normal(size=n_rows),
            "Revenue": np.tile([0, 1], n_rows // 2),
        }
    )
    csv_path = tmp_path / "data.csv"
    output_dir = tmp_path / "outputs"
    frame.to_csv(csv_path, index=False)
    config = _config(csv_path, output_dir)
    config["data"].pop("categorical_columns", None)
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    run(config_path, teacher_factory=lambda seed: _LogisticTeacher())
    pool = json.loads((output_dir / "structural_pool.json").read_text())
    assert "teacher_extratrees" in pool["teacher_raw_by_source"]


def test_structural_real_run_reuses_aligned_teacher_artifacts(tmp_path):
    rng = np.random.default_rng(17)
    n_rows = 360
    frame = pd.DataFrame(
        {
            "x1": rng.normal(size=n_rows),
            "x2": rng.normal(size=n_rows),
            "Revenue": np.tile([0, 1], n_rows // 2),
        }
    )
    csv_path = tmp_path / "data.csv"
    frame.to_csv(csv_path, index=False)

    source_dir = tmp_path / "teacher_source"
    source_config = _config(csv_path, source_dir)
    source_path = tmp_path / "source.yaml"
    source_path.write_text(yaml.safe_dump(source_config), encoding="utf-8")
    run(source_path, teacher_factory=lambda seed: _LogisticTeacher())

    reused_dir = tmp_path / "reused"
    reused_config = _config(csv_path, reused_dir)
    reused_config["project"]["teacher_predictions_dir"] = str(source_dir)
    reused_path = tmp_path / "reused.yaml"
    reused_path.write_text(yaml.safe_dump(reused_config), encoding="utf-8")
    run(reused_path)

    metadata = json.loads((reused_dir / "teacher_metadata.json").read_text())
    timing = json.loads((reused_dir / "timing.json").read_text())
    assert metadata["predictions_reused"] is True
    assert timing["teacher_predictions_reused"] is True
    assert timing["teacher_prediction_seconds_current_run"] == 0.0

