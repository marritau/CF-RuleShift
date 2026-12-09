import json

import numpy as np
import pandas as pd
import pytest

from cf_ruleshift.benchmarks.summarize import audited_metrics
from cf_ruleshift.evaluation import classification_metrics


def test_result_audit_detects_metric_tampering(tmp_path):
    indices = [7, 8, 9, 10]
    labels = [0, 1, 0, 1]
    values = np.array([.1, .6, .3, .9])
    predictions = pd.DataFrame({"row_index": indices, "y_true": labels,
                                **{f"probability_{method}": values
                                   for method in ("identity", "platt", "isotonic")}})
    predictions.to_csv(tmp_path / "predictions_test.csv", index=False)
    metrics = {method: classification_metrics(np.array(labels), values)
               for method in ("identity", "platt", "isotonic")}
    path = tmp_path / "metrics_test_by_calibration.json"
    path.write_text(json.dumps(metrics), encoding="utf-8")
    audited_metrics(tmp_path, {}, indices, labels)
    metrics["identity"]["auroc"] = .5
    path.write_text(json.dumps(metrics), encoding="utf-8")
    with pytest.raises(ValueError, match="Saved metrics differ"):
        audited_metrics(tmp_path, {}, indices, labels)


def test_result_audit_rejects_reordered_rows(tmp_path):
    metrics = {method: {} for method in ("identity", "platt", "isotonic")}
    (tmp_path / "metrics_test_by_calibration.json").write_text(json.dumps(metrics), encoding="utf-8")
    pd.DataFrame({"row_index": [2, 1], "y_true": [1, 0],
                  "probability_identity": [.9, .1]}).to_csv(tmp_path / "predictions_test.csv", index=False)
    with pytest.raises(ValueError, match="order"):
        audited_metrics(tmp_path, {}, [1, 2], [0, 1])


def test_csv_roundtrip_preserves_adjacent_probabilities(tmp_path):
    from cf_ruleshift.benchmarks.contracts import aligned_predictions

    values = np.array([np.nextafter(.9, 0), .9, np.nextafter(.9, 1), .2])
    path = tmp_path / "precision.csv"
    pd.DataFrame({"row_index": [1, 2, 3, 4], "y_true": [0, 1, 0, 1],
                  "probability": values}).to_csv(path, index=False)
    actual = aligned_predictions(path, [1, 2, 3, 4], [0, 1, 0, 1], "probability")
    np.testing.assert_array_equal(actual, values)


def test_teacher_cache_tolerance_is_only_float_reserialization_roundoff():
    from cf_ruleshift.benchmarks.contracts import validate_reused_probabilities

    reference = np.array([.1, .9])
    assert validate_reused_probabilities(reference, np.nextafter(reference, 1)) < 1e-15
    with pytest.raises(ValueError, match="probabilities differ"):
        validate_reused_probabilities(reference, reference + 1e-12)
