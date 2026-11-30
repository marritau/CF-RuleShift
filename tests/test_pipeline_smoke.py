import json

import numpy as np
import pandas as pd
import yaml

from cf_ruleshift.pipelines.train_baseline import run


def test_pipeline_writes_reconstructable_baseline_artifacts(tmp_path):
    rng = np.random.default_rng(19)
    n_rows = 240
    frame = pd.DataFrame(
        {
            "PageValues": rng.normal(10, 5, n_rows),
            "BounceRates": rng.uniform(0, 0.3, n_rows),
            "Month": rng.choice(["May", "Nov", "Dec"], n_rows),
            "VisitorType": rng.choice(["New", "Returning"], n_rows),
        }
    )
    logit = (
        -1.2
        + 1.7 * (frame["PageValues"] > 10)
        - 1.1 * (frame["BounceRates"] > 0.15)
        + 0.8 * (frame["VisitorType"] == "Returning")
    )
    probability = 1 / (1 + np.exp(-logit))
    frame["Revenue"] = rng.binomial(1, probability)
    csv_path = tmp_path / "online_shoppers.csv"
    output_dir = tmp_path / "outputs"
    frame.to_csv(csv_path, index=False)

    config = {
        "project": {"random_seed": 42, "output_dir": str(output_dir)},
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
                    "n_estimators": 10,
                    "max_depth": 3,
                    "min_samples_leaf": 3,
                    "class_weight": "balanced",
                },
                "xgboost": {"enabled": False},
            },
        },
        "student": {
            "max_active_rules": 6,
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

    run(config_path)

    expected = {
        "data_summary.json",
        "split_indices.json",
        "metrics_validation_by_calibration.json",
        "metrics_validation_uncalibrated.json",
        "metrics_test_by_calibration.json",
        "metrics_test_identity.json",
        "metrics_test_platt.json",
        "metrics_test_isotonic.json",
        "metrics_test_uncalibrated.json",
        "metrics_test_full_uncalibrated.json",
        "selection_diagnostics.json",
        "complexity.json",
        "predictions_test.csv",
        "active_rules.csv",
        "model.joblib",
        "timing.json",
    }
    assert expected.issubset({path.name for path in output_dir.iterdir()})
    complexity = json.loads((output_dir / "complexity.json").read_text(encoding="utf-8"))
    assert complexity["active_rules"] <= 6
    assert complexity["total_active_conditions"] <= 18
    assert complexity["candidate_rules"] == complexity["candidate_rule_matrix_columns"]
    assert complexity["group_lasso_lambda"] == 0.0025
    assert complexity["ridge_rho"] == 0.0001
    assert complexity["calibration_protocol"] == "parallel_prespecified_variants_no_selection"
    assert set(complexity["calibration_methods_reported"]) == {"identity", "platt", "isotonic"}
