import numpy as np
import pandas as pd

from cf_ruleshift.data import (
    build_preprocessor,
    default_categorical_columns,
    load_online_shoppers,
    make_stratified_splits,
    make_temporal_splits,
    temporal_uniform_sample,
    summarise_dataset,
)


def example_frame(n_rows: int = 200) -> pd.DataFrame:
    rng = np.random.default_rng(7)
    return pd.DataFrame(
        {
            "PageValues": rng.normal(10, 4, n_rows),
            "Month": rng.choice(["May", "Nov", "Dec"], n_rows),
            "Returning": rng.choice([True, False], n_rows),
            "Revenue": np.tile([0, 0, 0, 1], n_rows // 4),
        }
    )


def test_splits_are_disjoint_and_complete():
    frame = example_frame()
    splits = make_stratified_splits(
        frame,
        "Revenue",
        {"train": 0.6, "validation": 0.2, "calibration": 0.1, "test": 0.1},
        42,
    )
    index_sets = [set(getattr(splits, name).index) for name in vars(splits)]
    assert sum(len(indices) for indices in index_sets) == len(frame)
    assert len(set.union(*index_sets)) == len(frame)
    assert all(left.isdisjoint(right) for i, left in enumerate(index_sets) for right in index_sets[i + 1 :])


def test_preprocessor_handles_unknown_categories():
    train = example_frame(100).drop(columns="Revenue")
    validation = train.iloc[:2].copy()
    validation.loc[validation.index[0], "Month"] = "UnknownMonth"
    preprocessor = build_preprocessor(train)
    train_matrix = preprocessor.fit_transform(train)
    validation_matrix = preprocessor.transform(validation)
    assert train_matrix.shape[1] == validation_matrix.shape[1]


def test_numeric_codes_can_be_declared_categorical():
    frame = pd.DataFrame(
        {
            "OperatingSystems": [1, 2, 1, 3],
            "PageValues": [0.0, 1.0, 2.0, 3.0],
        }
    )
    preprocessor = build_preprocessor(frame, categorical_columns=["OperatingSystems"])
    transformed = preprocessor.fit_transform(frame)
    names = preprocessor.get_feature_names_out().tolist()
    assert "OperatingSystems_1" in names
    assert "OperatingSystems_2" in names
    assert "OperatingSystems_3" in names
    assert "PageValues" in names


def test_loader_removes_exact_duplicates_before_splitting(tmp_path):
    frame = pd.DataFrame(
        {
            "PageValues": [0.0, 0.0, 4.0],
            "Revenue": [False, False, True],
        }
    )
    path = tmp_path / "data.csv"
    frame.to_csv(path, index=False)
    loaded = load_online_shoppers(path)
    summary = summarise_dataset(loaded, "Revenue")
    assert len(loaded) == 2
    assert summary["source_rows"] == 3
    assert summary["removed_exact_duplicates"] == 1
    assert summary["duplicate_rows"] == 0


def test_temporal_split_preserves_order_and_timestamp_groups():
    frame = pd.DataFrame(
        {
            "time": np.repeat(np.arange(20), 4),
            "Revenue": np.tile([0, 1, 0, 1], 20),
        }
    )
    splits = make_temporal_splits(
        frame,
        "Revenue",
        {"train": 0.6, "validation": 0.2, "calibration": 0.1, "test": 0.1},
        "time",
    )
    parts = [splits.train, splits.validation, splits.calibration, splits.test]
    assert all(left["time"].max() < right["time"].min() for left, right in zip(parts, parts[1:]))
    assert sum(len(part) for part in parts) == len(frame)


def test_temporal_uniform_sample_is_reproducible_and_spans_period():
    frame = pd.DataFrame({"time": np.arange(100), "Revenue": np.tile([0, 1], 50)})
    first = temporal_uniform_sample(frame, "time", 20)
    second = temporal_uniform_sample(frame, "time", 20)
    assert first.index.tolist() == second.index.tolist()
    assert first["time"].iloc[0] == 0
    assert first["time"].iloc[-1] == 99


def test_hotel_numeric_codes_are_treated_as_categories():
    frame = pd.DataFrame({"agent": [1.0, 2.0], "company": [10.0, 20.0], "lead_time": [3, 4]})
    categorical = default_categorical_columns("hotel_booking", frame)
    assert "agent" in categorical
    assert "company" in categorical
    assert "lead_time" not in categorical
