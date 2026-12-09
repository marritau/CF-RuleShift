import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from cf_ruleshift.benchmarks.adapters import ReferenceModel, build_reference
from cf_ruleshift.benchmarks.contracts import aligned_predictions, validate_splits
from cf_ruleshift.benchmarks.evaluation import evaluate_probabilities


def test_split_contract_rejects_equal_size_different_rows_order_and_overlap():
    reference = {"train": [1, 2], "validation": [3, 4], "calibration": [5, 6], "test": [7, 8]}
    validate_splits(reference, reference)
    for changed in ([8, 7], [7, 9], [7, 7], [1, 8]):
        with pytest.raises(ValueError):
            validate_splits({**reference, "test": changed}, reference)
    overlap = {**reference, "test": [1, 8]}
    with pytest.raises(ValueError, match="overlapping"):
        validate_splits(overlap, overlap)


def test_cached_predictions_require_exact_labels_and_order(tmp_path):
    path = tmp_path / "predictions.csv"
    pd.DataFrame({"row_index": [10, 20], "y_true": [0, 1], "teacher_probability": [.2, .8]}).to_csv(path, index=False)
    assert aligned_predictions(path, [10, 20], [0, 1], "teacher_probability").tolist() == [.2, .8]
    with pytest.raises(ValueError, match="order"):
        aligned_predictions(path, [20, 10], [1, 0], "teacher_probability")
    with pytest.raises(ValueError, match="labels"):
        aligned_predictions(path, [10, 20], [1, 0], "teacher_probability")


def test_native_probability_endpoints_are_preserved_and_calibration_uses_only_calibration():
    calibration = np.array([.05, .2, .4, .6, .8, .95])
    labels = np.array([0, 0, 1, 0, 1, 1])
    test = np.array([0., .3, .7, 1.])
    metrics, predictions, _ = evaluate_probabilities(calibration, labels, test, [0, 1, 0, 1], [1, 2, 3, 4])
    _, changed, _ = evaluate_probabilities(calibration, labels, test, [1, 0, 1, 0], [1, 2, 3, 4])
    assert set(metrics) == {"identity", "platt", "isotonic"}
    assert predictions.probability_identity.to_numpy().tolist() == test.tolist()
    # Changing test labels cannot change either fitted calibration mapping.
    for name in ("identity", "platt", "isotonic"):
        np.testing.assert_array_equal(predictions[f"probability_{name}"], changed[f"probability_{name}"])


def test_positive_class_column_is_not_assumed():
    class ReversedPredictor:
        classes_ = np.array([1, 0])

        def predict_proba(self, features):
            return np.tile([.8, .2], (features.shape[0], 1))

    reference = ReferenceModel(ReversedPredictor())
    np.testing.assert_array_equal(reference.predict_probability(np.zeros((3, 2))), [.8] * 3)


@pytest.mark.parametrize("name", ["logistic_regression", "extratrees", "compact_tree", "xgboost", "rulefit"])
def test_reference_model_tiny_runtime_only(name):
    # Unit-test inputs, never benchmark measurements or published results.
    from cf_ruleshift.config import load_config
    from cf_ruleshift.benchmarks.prepare import ROOT

    if name == "rulefit":
        pytest.importorskip("imodels")
    protocol = load_config(ROOT / "configs/benchmarks/protocol.yaml")
    features = sparse.csr_matrix(np.arange(120, dtype=float).reshape(40, 3))
    labels = np.tile([0, 1], 20)
    reference = build_reference(name, protocol["models"][name], protocol["seed"])
    reference.fit(features, labels)
    result = reference.predict_probability(features)
    assert result.shape == (40,)
    assert np.all((0 <= result) & (result <= 1))


def test_dataset_sizes_and_no_external_sampling_override():
    from cf_ruleshift.config import load_config
    from cf_ruleshift.benchmarks.prepare import ROOT

    protocol = load_config(ROOT / "configs/benchmarks/protocol.yaml")
    assert {key: value["expected_rows"] for key, value in protocol["datasets"].items()} == {
        "online_shoppers": 12205, "hotel_booking": 119390, "ieee_cis": 30000,
    }
    assert protocol["selection"]["policy"] == "fixed_no_search"
    for dataset in protocol["datasets"].values():
        assert set(dataset) == {"baseline_config", "expected_rows"}


def test_changed_artifacts_invalidate_preparation(tmp_path):
    import json
    from cf_ruleshift.benchmarks.contracts import file_sha256, verify_preflight

    source = tmp_path / "source.txt"
    source.write_text("original", encoding="utf-8")
    record = {"status": "data_and_artifact_alignment_verified_no_model_training"}
    for group in ("source_artifact_sha256", "raw_data_sha256", "source_code_sha256"):
        record[group] = {str(source): file_sha256(source)}
    path = tmp_path / "preflight.json"
    path.write_text(json.dumps(record), encoding="utf-8")
    verify_preflight(path)
    source.write_text("changed", encoding="utf-8")
    with pytest.raises(ValueError, match="changed"):
        verify_preflight(path)
