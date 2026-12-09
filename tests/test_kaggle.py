import ast
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from cf_ruleshift.benchmarks.bundle import export_dataset, load_dataset
from cf_ruleshift.data.split import DatasetSplits
from cf_ruleshift.pipelines.common import PreparedExperiment


def make_bundle(tmp_path):
    pytest.importorskip("pyarrow")
    frames = {name: pd.DataFrame({"value": [1., np.nan], "cat": ["a", None], "y": [0, 1]},
              index=[number * 2, number * 2 + 1]) for number, name in enumerate(("train", "validation", "calibration", "test"))}
    labels = {key: frame.y.to_numpy() for key, frame in frames.items()}
    features = {key: sparse.csr_matrix([[0., 1.], [2., 0.]]) for key in frames}
    config = {"project": {"random_seed": 42}, "data": {"target": "y"}}
    experiment = PreparedExperiment(config=config, seed=42, output_dir=tmp_path, target="y",
        splits=DatasetSplits(**frames), labels=labels, features=features, feature_names=np.array(["a", "b"]),
        preprocessor=None, started_at=0.)
    reference = tmp_path / "reference.csv"
    pd.DataFrame({"row_index": [6, 7], "y_true": [0, 1]}).to_csv(reference, index=False)
    preflight = {"resolved_config": config, "rows": {key: 2 for key in frames}, "dataset": "example"}
    export_dataset(experiment, preflight, tmp_path / "inputs/example", reference)
    manifest = json.loads((tmp_path / "inputs/example/manifest.json").read_text())
    return experiment, manifest["files"]


def test_portable_bundle_preserves_real_zeroes_nulls_and_row_order(tmp_path):
    original, hashes = make_bundle(tmp_path)
    _, restored = load_dataset(tmp_path / "inputs", "example", tmp_path / "loaded", expected_hashes=hashes)
    for partition in original.labels:
        pd.testing.assert_frame_equal(getattr(restored.splits, partition), getattr(original.splits, partition))
        np.testing.assert_array_equal(restored.features[partition].toarray(), original.features[partition].toarray())
    assert restored.splits.indices() == original.splits.indices()


def test_portable_bundle_rejects_changed_values_even_if_manifest_is_rewritten(tmp_path):
    _, hashes = make_bundle(tmp_path)
    directory = tmp_path / "inputs/example"
    with (directory / "labels_test.npy").open("ab") as stream:
        stream.write(b"tamper")
    with pytest.raises(ValueError, match="hash"):
        load_dataset(tmp_path / "inputs", "example", tmp_path / "loaded", expected_hashes=hashes)
    manifest = json.loads((directory / "manifest.json").read_text())
    manifest["files"]["labels_test.npy"] = "different"
    (directory / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="audited export"):
        load_dataset(tmp_path / "inputs", "example", tmp_path / "loaded2", expected_hashes=hashes)


def test_queue_has_only_supported_missing_jobs_and_full_run_removes_pilot_limits(tmp_path):
    pytest.importorskip("torch")
    from cf_ruleshift.benchmarks.kaggle import build_jobs, METHODS, DATASETS
    pilot = build_jobs(METHODS, DATASETS, tmp_path, tmp_path, "pilot")
    full = build_jobs(METHODS, DATASETS, tmp_path, tmp_path, "full")
    assert len(full) == 11
    assert all(not (row["method"] == "tabprobe" and row["dataset"] == "online_shoppers") for row in full)
    assert all(not any(option.startswith("--stop-after") for option in row["command"]) for row in full)
    assert sum(any(option.startswith("--stop-after") for option in row["command"]) for row in pilot) == 5
    assert all(row["command"][row["command"].index("--device") + 1] == "cuda:0" for row in full)


def test_notebook_cells_are_valid_python_and_contain_no_results_or_credentials():
    path = Path(__file__).resolve().parents[1] / "notebooks/kaggle_missing_comparisons.ipynb"
    notebook = json.loads(path.read_text(encoding="utf-8"))
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            ast.parse("".join(cell["source"]))
            assert cell["outputs"] == [] and cell["execution_count"] is None
    assert "tabpfn_sk_" not in path.read_text(encoding="utf-8")


def test_native_foundation_adapters_preserve_positive_class_and_full_query_rows():
    pytest.importorskip("torch")
    from cf_ruleshift.benchmarks.run_foundation import positive_probability
    calls = []

    class Model:
        classes_ = np.array([1, 0])

        def predict_proba(self, matrix):
            calls.append(matrix.copy())
            return np.tile([.7, .3], (len(matrix), 1))

    matrix = sparse.csr_matrix(np.arange(14).reshape(7, 2))
    values = positive_probability(Model(), "tabicl", matrix, {"prediction_batch_size": 3}, 42)
    assert len(values) == 7 and values.tolist() == [.7] * 7
    np.testing.assert_array_equal(np.vstack(calls), matrix.toarray())


def test_interaction_inputs_are_train_fitted_and_target_is_not_a_masking_input():
    pytest.importorskip("torch")
    from cf_ruleshift.benchmarks.run_interaction import OrdinalInputs, masking_value, top_local
    train = pd.DataFrame({"number": [1., 3., 5.], "cat": ["a", "b", "a"]})
    transform = OrdinalInputs().fit(train, "online_shoppers")
    encoded = transform.transform(train)
    test = transform.transform(pd.DataFrame({"number": [100.], "cat": ["unknown"]}))
    assert test[0, 1] == -1
    baseline = transform.masking_baseline(encoded)
    assert baseline.tolist() == [3., 0.]
    captured = []

    class Teacher:
        def predict_proba(self, matrix):
            captured.append(matrix)
            return np.tile([.8, .2], (len(matrix), 1))

    result = masking_value(Teacher(), encoded[1], baseline, [[1, 0], [0, 1]])
    np.testing.assert_array_equal(captured[0], [[3., 0.], [3., 1.]])
    np.testing.assert_allclose(result, np.log(.2 / .8))
    settings = {"min_interaction_order": 2, "max_interaction_order": 4, "local_top_k": 1}
    assert top_local({(0,): 100., (0, 1): -2., (0, 1, 2): 1.}, settings) == [(0, 1)]


def test_public_foundation_constructor_arguments_match_locked_upstream_apis(monkeypatch, tmp_path):
    pytest.importorskip("torch")
    import sys
    from cf_ruleshift.benchmarks.run_foundation import build_model
    calls = []
    constructor = lambda **kwargs: calls.append(kwargs) or SimpleNamespace()
    monkeypatch.setitem(sys.modules, "tabicl", SimpleNamespace(TabICLClassifier=constructor))
    monkeypatch.setitem(sys.modules, "tabdpt", SimpleNamespace(TabDPTClassifier=constructor))
    build_model("tabicl", {"n_estimators": 8, "ensemble_batch_size": 1, "offload_mode": "auto"}, tmp_path, "cuda:0", 42)
    assert calls[-1]["allow_auto_download"] is False and calls[-1]["n_estimators"] == 8
    build_model("tabdpt", {"context_reduction": "retrieval", "feature_reduction": "pca", "compile": False,
                          "use_flash": False}, tmp_path, "cuda:0", 42)
    assert calls[-1]["context_reduction"] == "retrieval" and calls[-1]["compile"] is False


def test_native_ordinal_transform_honours_explicit_numeric_categories():
    pytest.importorskip("torch")
    from cf_ruleshift.benchmarks.run_interaction import OrdinalInputs
    train = pd.DataFrame({"Browser": [10, 20, 10], "duration": [1., 5., 8.]})
    transform = OrdinalInputs().fit(train, "online_shoppers", ["Browser"])
    result = transform.transform(pd.DataFrame({"Browser": [30], "duration": [100.]}))
    assert result.tolist() == [[-1., 100.]]
    assert transform.categories == ["Browser"]
