import numpy as np
import pytest
from scipy import sparse

from cf_ruleshift.teachers import (
    TeacherPredictionBundle,
    TabPFNTeacher,
    build_tabpfn_factory,
    generate_teacher_predictions,
    teacher_metadata,
    validate_matching_teacher_configs,
    write_teacher_prediction_tables,
)


class _RecordingTeacher:
    def __init__(self, audit):
        self.audit = audit

    def fit(self, features, labels):
        self.context = set(np.asarray(features)[:, 0].astype(int))
        self.audit.append({"context": self.context, "queries": []})
        self.entry = self.audit[-1]
        self.prevalence = float(np.mean(labels))
        return self

    def predict_proba(self, features):
        queries = set(np.asarray(features)[:, 0].astype(int))
        self.entry["queries"].append(queries)
        positive = np.full(len(features), self.prevalence)
        return np.column_stack([1.0 - positive, positive])


class _InvalidProbabilityTeacher:
    def fit(self, features, labels):
        return self

    def predict_proba(self, features):
        return np.full(len(features), 1.5)


class _FakeTabPFNModel:
    def fit(self, features, labels):
        self.fit_shape = features.shape
        self.labels = np.asarray(labels)
        return self

    def predict_proba(self, features):
        positive = np.full(len(features), self.labels.mean())
        return np.column_stack([1.0 - positive, positive])


def test_cross_fitting_excludes_queries_and_covers_every_training_row():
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
        assert len(fold["queries"]) == 1
        assert fold["context"].isdisjoint(fold["queries"][0])
    assert np.all(result.fold_ids >= 0)
    assert set(result.fold_ids) == {0, 1, 2}
    assert result.train_oof.shape == (n_rows,)
    assert result.held_out["validation"].shape == (10,)
    assert result.final_context_rows_received == n_rows


def test_cross_fitting_rejects_invalid_teacher_probabilities():
    features = np.arange(60, dtype=float).reshape(30, 2)
    labels = np.tile([0, 1], 15)
    with pytest.raises(ValueError, match=r"probabilities must lie in \[0, 1\]"):
        generate_teacher_predictions(
            lambda seed: _InvalidProbabilityTeacher(),
            features,
            labels,
            {},
            cv_folds=3,
        )


def test_tabpfn_adapter_caps_context_and_batches_predictions(monkeypatch):
    model = _FakeTabPFNModel()
    teacher = TabPFNTeacher(
        random_state=11,
        max_context_rows=20,
        prediction_batch_size=7,
    )
    monkeypatch.setattr(teacher, "_build_model", lambda: model)
    features = sparse.csr_matrix(np.arange(200, dtype=float).reshape(100, 2))
    labels = np.tile([0, 1], 50)

    teacher.fit(features, labels)
    probability = teacher.predict_proba(features[:15])

    assert teacher.n_context_rows_received_ == 100
    assert teacher.n_context_rows_used_ == 20
    assert model.fit_shape == (20, 2)
    assert probability.shape == (15, 2)
    assert probability.dtype == float


def test_tabpfn_factory_preserves_protocol_configuration():
    factory = build_tabpfn_factory(
        {
            "device": "cpu",
            "model_version": "v3.5-fast",
            "n_estimators": 2,
            "max_context_rows": 5000,
            "prediction_batch_size": 4096,
        }
    )
    teacher = factory(123)

    assert teacher.random_state == 123
    assert teacher.device == "cpu"
    assert teacher.model_version == "v3.5-fast"
    assert teacher.n_estimators == 2
    assert teacher.max_context_rows == 5000
    assert teacher.prediction_batch_size == 4096


def test_teacher_artifacts_use_one_shared_schema(tmp_path):
    predictions = TeacherPredictionBundle(
        train_oof=np.array([0.2, 0.8]),
        fold_ids=np.array([0, 1]),
        held_out={"validation": np.array([0.4])},
        fold_context_rows_received=(1, 1),
        fold_context_rows_used=(1, 1),
        final_context_rows_received=2,
        final_context_rows_used=2,
        cross_fitting_seconds=1.0,
        held_out_fit_predict_seconds=0.5,
        total_teacher_seconds=1.5,
    )
    write_teacher_prediction_tables(
        tmp_path,
        predictions,
        train_row_indices=[10, 11],
        train_labels=np.array([0, 1]),
        held_out_row_indices={"validation": [12]},
        held_out_labels={"validation": np.array([0])},
    )
    train_table = np.genfromtxt(
        tmp_path / "teacher_predictions_train_oof.csv",
        delimiter=",",
        names=True,
    )
    assert train_table.dtype.names == (
        "row_index",
        "y_true",
        "teacher_probability",
        "cross_fit_fold",
    )
    metadata = teacher_metadata(
        {"model_version": "v3.5-fast", "cross_fitting_folds": 3}, predictions
    )
    assert metadata["model_version"] == "v3.5-fast"
    assert metadata["final_context_rows_used"] == 2
    assert metadata["total_teacher_seconds"] == 1.5


def test_teacher_config_comparison_rejects_method_drift():
    common = {
        "model_version": "v3.5-fast",
        "device": "cpu",
        "n_estimators": 1,
        "max_context_rows": 1000,
        "cross_fitting_folds": 3,
    }
    assert validate_matching_teacher_configs(
        {"probability": common, "ranking": dict(common)}
    )["max_context_rows"] == 1000
    with pytest.raises(ValueError, match="do not match"):
        validate_matching_teacher_configs(
            {"probability": common, "ranking": {**common, "n_estimators": 2}}
        )
