import importlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cf_ruleshift.benchmarks.tabprobe import (
    ClassRuleAccumulator, FrozenCBA, TrainingDiscretizer, build_cba, query_batches, query_count,
)


@pytest.fixture
def native():
    vendor = Path(__file__).resolve().parents[1] / "outputs/benchmarks/vendor/tabprobe"
    if not vendor.exists():
        pytest.skip("Pinned upstream TabProbe checkout not present")
    sys.path.insert(0, str(vendor))
    return importlib.import_module("src.utils.rule_extraction")


def test_streamed_query_enumeration_is_exact_native_order_and_values(native):
    generate = importlib.import_module("src.utils.test_matrix").generate_test_matrix
    sizes = [2, 3, 1, 2]
    matrix, descriptions, _ = generate(4, sizes, max_antecedents=2)
    batches = list(query_batches(sizes, 7))
    np.testing.assert_array_equal(np.vstack([batch for _, batch, _ in batches]), matrix)
    assert [item for _, _, batch in batches for item in batch] == descriptions
    assert query_count(sizes) == len(matrix)


def test_class_rule_accumulation_matches_native_threshold_boundaries(native):
    generate = importlib.import_module("src.utils.test_matrix").generate_test_matrix
    sizes = [2, 3, 2]
    _, descriptions, indices = generate(3, sizes, max_antecedents=2)
    rng = np.random.RandomState(7)
    probabilities = rng.uniform(0, 1, (query_count(sizes), sum(sizes)))
    probabilities[0, 0] = .3  # Native antecedents require strictly > threshold.
    probabilities[1, 5:] = [.2, .8]  # Consequent accepts equality.
    names = ["a", "b", "target"]
    categories = [np.array([str(i) for i in range(size)]) for size in sizes]
    encoder = type("Encoder", (), {"categories_": categories})()
    expected = native.extract_rules_from_reconstruction(
        probabilities, descriptions, indices, .3, .8, names, encoder)
    expected = [rule for rule in expected if rule["consequent"]["feature"] == "target"]
    accumulator = ClassRuleAccumulator(sizes, 2, .3, .8)
    offsets = np.r_[0, np.cumsum(sizes)]
    for feature in range(3):
        for position, _, batch in query_batches(sizes, 4):
            accumulator.update(feature, position, batch,
                               probabilities[position:position + len(batch), offsets[feature]:offsets[feature + 1]])
        accumulator.finish_feature(feature)
    assert list(accumulator.rules(names, categories)) == expected


def test_incomplete_reconstruction_cannot_be_published():
    accumulator = ClassRuleAccumulator([2, 2], 1, .3, .8)
    with pytest.raises(ValueError, match="incomplete"):
        list(accumulator.rules(["x", "y"], [["0", "1"], ["0", "1"]]))


def test_bins_match_native_training_and_never_refit_on_test(native):
    discretize = importlib.import_module("src.wrapper.tabprobe").discretize_numerical
    data = pd.DataFrame({"x": np.r_[np.arange(19, dtype=float), np.nan],
                         "cat": ["a", "b"] * 10, "target": [0, 1] * 10})
    expected, _ = discretize(data.astype({"cat": object}), n_bins=5)
    fitted = TrainingDiscretizer().fit(data)
    pd.testing.assert_frame_equal(fitted.transform(data), expected, check_dtype=False)
    edges = fitted.bins_["x"][0].copy()
    extreme = data.iloc[:2].copy()
    extreme["x"] = [-10000., 10000.]
    transformed = fitted.transform(extreme)
    assert transformed["x"].tolist() == [fitted.bins_["x"][1][0], fitted.bins_["x"][1][-1]]
    np.testing.assert_array_equal(fitted.bins_["x"][0], edges)


def test_native_cba_export_preserves_classes_and_positive_confidence(native):
    data = pd.DataFrame({"feature": ["a"] * 8 + ["b"] * 8,
                         "target": ["0"] * 7 + ["1"] + ["0"] + ["1"] * 7})
    rules = [{"antecedents": [{"feature": "feature", "value": value}],
              "consequent": {"feature": "target", "value": label}}
             for value, label in (("a", "0"), ("b", "1"))]
    frozen, original = build_cba(data, "target", rules, {"0": 0, "1": 1}, seed=42)
    TransactionDB = importlib.import_module(
        "src.experiments.classification.cba.data_structures").TransactionDB
    labels, probabilities = frozen.predict_with_probability(data)
    np.testing.assert_array_equal(labels, np.array(original.predict_all(
        TransactionDB.from_DataFrame(data, target="target")), dtype=int))
    assert probabilities[:8].tolist() == [.125] * 8
    # Native M2 selects the first rule and uses a default for b. Its default
    # confidence is the FULL-train class frequency, here .5 (not rule .875).
    assert probabilities[8:].tolist() == [.5] * 8
    changed = data.assign(target="unseen_dummy_target")
    np.testing.assert_array_equal(frozen.predict_with_probability(changed)[1], probabilities)


def test_frozen_cba_rejects_upstream_invalid_default_class():
    invalid = type("InvalidCBA", (), {"default_class": 12})()
    with pytest.raises(ValueError, match="invalid default"):
        FrozenCBA(invalid, {"0": 0, "1": 1})


def test_native_item_string_boundary_includes_missing_values():
    antecedent = type("Antecedent", (), {"frozenset": frozenset({("x", "nan")})})()
    rule = type("Rule", (), {"antecedent": antecedent, "consequent": type("C", (), {"value": "1"})(),
                             "confidence": 80.})()
    classifier = type("CBA", (), {"default_class": "0", "default_class_confidence": .75, "rules": [rule]})()
    values = FrozenCBA(classifier, {"0": 0, "1": 1}).predict_with_probability(pd.DataFrame({"x": [np.nan, "a"]}))
    assert values[0].tolist() == [1, 0]
    assert values[1].tolist() == [.8, .25]


def test_positive_rule_confidence_uses_percent_but_default_uses_fraction():
    antecedent = type("Antecedent", (), {"frozenset": frozenset({("x", "a")})})()
    rule = type("Rule", (), {"antecedent": antecedent, "consequent": type("C", (), {"value": "1"})(),
                             "confidence": 87.5})()
    classifier = type("CBA", (), {"default_class": "0", "default_class_confidence": .75, "rules": [rule]})()
    labels, values = FrozenCBA(classifier, {"0": 0, "1": 1}).predict_with_probability(pd.DataFrame({"x": ["a", "b"]}))
    assert labels.tolist() == [1, 0]
    assert values.tolist() == [.875, .25]


def test_checkpoint_reuse_accepts_only_postreconstruction_changes(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("psutil")
    from cf_ruleshift.benchmarks.contracts import file_sha256
    from cf_ruleshift.benchmarks.run_tabprobe import validate_checkpoint_lineage

    snapshot, current = tmp_path / "snapshot.py", tmp_path / "current.py"
    snapshot.write_text("def reconstruct():\n    return 1\nclass FrozenCBA:\n    version = 1\n")
    current.write_text("def reconstruct():\n    return 1\nclass FrozenCBA:\n    version = 2\n")
    previous = {"config": {"cap": 1000}, "implementation_sha256": file_sha256(snapshot)}
    updated = {**previous, "implementation_sha256": file_sha256(current)}
    validate_checkpoint_lineage(previous, updated, snapshot, current)
    with pytest.raises(ValueError, match="config"):
        validate_checkpoint_lineage(previous, {**updated, "config": {"cap": 10}}, snapshot, current)
    current.write_text("def reconstruct():\n    return 2\nclass FrozenCBA:\n    version = 2\n")
    with pytest.raises(ValueError, match="source"):
        validate_checkpoint_lineage(previous, updated, snapshot, current)


def test_dataset_factory_changes_both_direct_and_many_class_base_estimators(monkeypatch):
    pytest.importorskip("torch")
    pytest.importorskip("psutil")
    from cf_ruleshift.benchmarks import run_tabprobe

    class Estimator:
        n_estimators = 1

        def set_params(self, **parameters):
            self.n_estimators = parameters["n_estimators"]

    def factory(config):
        return lambda size: Estimator() if size <= 10 else type("Many", (), {"estimator": Estimator()})()

    monkeypatch.setattr(run_tabprobe, "matched_fast_factory", factory)
    assert run_tabprobe.dataset_factory({"n_estimators": 1})(2).n_estimators == 1
    assert run_tabprobe.dataset_factory({"n_estimators": 2})(2).n_estimators == 2
    assert run_tabprobe.dataset_factory({"n_estimators": 2})(13).estimator.n_estimators == 2
