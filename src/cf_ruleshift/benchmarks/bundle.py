"""Portable, hash-checked inputs exported AFTER the original alignment audit."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pandas as pd
from scipy import sparse

from cf_ruleshift.config import load_config
from cf_ruleshift.data.split import DatasetSplits
from cf_ruleshift.pipelines.common import PreparedExperiment, write_json

from .contracts import PARTITIONS, file_sha256, validate_splits


def export_dataset(experiment, preflight, destination, reference):
    destination.mkdir(parents=True, exist_ok=False)
    write_json(destination / "preflight.json", preflight)
    write_json(destination / "split_indices.json", experiment.splits.indices())
    write_json(destination / "feature_names.json", experiment.feature_names.tolist())
    (destination / "reference_label_only.csv").write_bytes(reference.read_bytes())
    for partition in PARTITIONS:
        frame = getattr(experiment.splits, partition)
        path = destination / f"raw_{partition}.parquet"
        frame.to_parquet(path, index=True)
        pd.testing.assert_frame_equal(pd.read_parquet(path), frame)
        sparse.save_npz(destination / f"features_{partition}.npz", sparse.csr_matrix(experiment.features[partition]))
        np.save(destination / f"labels_{partition}.npy", experiment.labels[partition], allow_pickle=False)
    files = {path.name: file_sha256(path) for path in sorted(destination.iterdir())}
    write_json(destination / "manifest.json", {"format": "cf-ruleshift-bundle-v1", "files": files,
               "rows": preflight["rows"], "dataset": preflight["dataset"],
               "label_only_reference_test": "reference_label_only.csv"})


def load_dataset(bundle, dataset, output, *, expected_hashes=None):
    directory = Path(bundle) / dataset
    manifest_path = directory / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest["format"] != "cf-ruleshift-bundle-v1" or manifest["dataset"] != dataset:
        raise ValueError("Wrong portable dataset format or identity")
    if expected_hashes is None:
        from .prepare import ROOT
        expected_hashes = json.loads((ROOT / "configs/benchmarks/kaggle_input_lock.json").read_text())[dataset]
    if manifest["files"] != expected_hashes:
        raise ValueError("Portable input is not the committed audited export")
    for name, digest in manifest["files"].items():
        if Path(name).name != name or file_sha256(directory / name) != digest:
            raise ValueError(f"Portable input hash mismatch: {name}")
    record = json.loads((directory / "preflight.json").read_text(encoding="utf-8"))
    config = record["resolved_config"]
    config["project"]["output_dir"] = str(output)
    frames, labels, features = {}, {}, {}
    for partition in PARTITIONS:
        frames[partition] = pd.read_parquet(directory / f"raw_{partition}.parquet")
        labels[partition] = np.load(directory / f"labels_{partition}.npy", allow_pickle=False)
        features[partition] = sparse.load_npz(directory / f"features_{partition}.npz")
        np.testing.assert_array_equal(frames[partition][config["data"]["target"]], labels[partition])
    splits = DatasetSplits(**frames)
    indices = json.loads((directory / "split_indices.json").read_text())
    validate_splits(splits.indices(), indices)
    if {key: len(frames[key]) for key in PARTITIONS} != manifest["rows"]:
        raise ValueError("Portable row counts differ")
    names = np.asarray(json.loads((directory / "feature_names.json").read_text()))
    if any(value.shape[1] != len(names) for value in features.values()):
        raise ValueError("Portable feature count differs")
    baseline = pd.read_csv(directory / manifest["label_only_reference_test"], float_precision="round_trip")
    np.testing.assert_array_equal(baseline.row_index, indices["test"])
    np.testing.assert_array_equal(baseline.y_true, labels["test"])
    output.mkdir(parents=True, exist_ok=False)
    record = {**record, "portable_manifest_sha256": file_sha256(manifest_path),
              "resolved_config": config, "status": "portable_data_features_splits_and_labels_verified"}
    write_json(output / "preflight.json", record)
    write_json(output / "split_indices.json", indices)
    return record, PreparedExperiment(config=config, seed=int(config["project"]["random_seed"]),
        output_dir=output, target=config["data"]["target"], splits=splits, labels=labels, features=features,
        feature_names=names, preprocessor=None, started_at=time.perf_counter())


def main():
    from .prepare import ROOT, prepare_dataset, reference_runs
    parser = argparse.ArgumentParser(description="Export exact audited data for private Kaggle input")
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    destination = args.output.resolve()
    if destination.exists():
        raise FileExistsError(destination)
    destination.mkdir(parents=True)
    protocol = load_config(ROOT / "configs/benchmarks/protocol.yaml")
    for dataset in protocol["datasets"]:
        record, experiment = prepare_dataset(protocol, dataset, args.workspace.resolve(),
                                             destination / "audit" / dataset)
        directory = destination / "inputs" / dataset
        reference = reference_runs(args.workspace.resolve(), dataset)["label_only"] / "predictions_test.csv"
        export_dataset(experiment, record, directory, reference)
        manifest = json.loads((directory / "manifest.json").read_text())
        # A fresh load proves the artifact can stand alone, without worktrees.
        load_dataset(destination / "inputs", dataset, destination / "roundtrip" / dataset,
                     expected_hashes=manifest["files"])
        print(f"Exported and round-trip checked: {dataset}", flush=True)
    archive = destination / "cf_ruleshift_inputs.zip"
    with ZipFile(archive, "w", ZIP_DEFLATED) as zipped:
        for path in sorted((destination / "inputs").rglob("*")):
            if path.is_file():
                zipped.write(path, path.relative_to(destination / "inputs").as_posix())
    write_json(ROOT / "configs/benchmarks/kaggle_input_lock.json", {
        dataset: json.loads((destination / "inputs" / dataset / "manifest.json").read_text())["files"]
        for dataset in protocol["datasets"]})
    print(f"Private Kaggle input: {archive}", flush=True)


if __name__ == "__main__":
    main()
