from __future__ import annotations

import argparse
import importlib.metadata
import json
import subprocess
from pathlib import Path

import joblib
import numpy as np
from scipy import sparse

from cf_ruleshift.config import load_config
from cf_ruleshift.pipelines.common import PreparedExperiment, prepare_experiment_config, write_json
from cf_ruleshift.teachers.artifacts import validate_matching_teacher_configs

from .contracts import PARTITIONS, aligned_predictions, file_sha256, read_json, validate_splits, validate_reused_probabilities

ROOT = Path(__file__).resolve().parents[3]


def reference_runs(workspace: Path, dataset: str) -> dict[str, Path]:
    return {
        "label_only": workspace / "CF-RuleShift-main" / "outputs" / dataset / "baseline",
        "probability": workspace / "CF-RuleShift" / "outputs" / dataset / "probability_transfer",
        "ranking": workspace / "CF-RuleShift-ranking" / "outputs" / dataset / "ranking_transfer",
        "structural": workspace / "CF-RuleShift-structural" / "outputs" / dataset / "structural_transfer",
    }


def prepare_dataset(protocol: dict, dataset: str, workspace: Path, output: Path, *, bundle: Path | None = None) -> tuple[dict, PreparedExperiment]:
    """Audit the full existing data protocol and teacher caches without fitting models."""
    specification = protocol["datasets"][dataset]
    if bundle is not None:
        from .bundle import load_dataset
        record, experiment = load_dataset(bundle, dataset, output)
        if sum(record["rows"].values()) != specification["expected_rows"]:
            raise ValueError("Portable dataset size differs from the original protocol")
        return record, experiment
    config = load_config(ROOT / specification["baseline_config"])
    if protocol["seed"] != config["project"]["random_seed"]:
        raise ValueError("Benchmark seed differs from the original baseline")
    runs = reference_runs(workspace, dataset)
    # Data files are shared with the existing run; no new sampling option exists.
    config["data"]["path"] = str((workspace / "CF-RuleShift" / config["data"]["path"]).resolve())
    config["project"]["output_dir"] = str(output)
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite an existing preflight: {output}")
    experiment = prepare_experiment_config(config)
    indices = experiment.splits.indices()
    if sum(map(len, indices.values())) != specification["expected_rows"]:
        raise ValueError("Dataset size differs from the published comparison")
    summary = read_json(output / "data_summary.json")
    files: dict[str, str] = {}
    for name, run in runs.items():
        split_path = run / "split_indices.json"
        validate_splits(indices, read_json(split_path))
        files[str(split_path)] = file_sha256(split_path)
        if read_json(run / "data_summary.json") != summary:
            raise ValueError(f"Dataset summary differs from {name}")
        prediction_path = run / ("teacher_guided/predictions_test.csv" if name == "ranking"
                                 else "predictions_test.csv")
        aligned_predictions(prediction_path, indices["test"], experiment.labels["test"],
                            "probability_uncalibrated")
        files[str(prediction_path)] = file_sha256(prediction_path)
    for path in (runs["ranking"] / "no_teacher/predictions_test.csv",
                 runs["structural"] / "capacity_matched_control/predictions_test.csv"):
        aligned_predictions(path, indices["test"], experiment.labels["test"],
                            "probability_uncalibrated")
        files[str(path)] = file_sha256(path)

    signatures = {}
    cache_counts = {}
    cache_roundoff = {}
    teacher_source = load_config(workspace / "CF-RuleShift" / "configs" /
                                f"{dataset}_probability_transfer.yaml")
    signatures["source_configuration"] = teacher_source["teacher"]
    original_data = dict(teacher_source["data"])
    expected_data = dict(config["data"])
    original_data.pop("path")
    expected_data.pop("path")
    if original_data != expected_data or teacher_source["project"]["random_seed"] != experiment.seed:
        raise ValueError("Source Probability data configuration differs from the baseline protocol")
    for method in ("probability", "ranking", "structural"):
        run = runs[method]
        metadata_path = run / "teacher_metadata.json"
        metadata = read_json(metadata_path)
        signatures[method] = metadata
        if metadata.get("training_predictions") != "out_of_fold":
            raise ValueError("Teacher cache does not declare out-of-fold training targets")
        if metadata.get("prepared_feature_count") != experiment.features["train"].shape[1]:
            raise ValueError(f"Prepared feature count differs from {method} teacher")
        files[str(metadata_path)] = file_sha256(metadata_path)
        for partition in PARTITIONS:
            suffix = "train_oof" if partition == "train" else partition
            path = run / f"teacher_predictions_{suffix}.csv"
            values = aligned_predictions(path, indices[partition], experiment.labels[partition],
                                         "teacher_probability")
            files[str(path)] = file_sha256(path)
            cache_counts[f"{method}/{partition}"] = values.size
            # Compare probabilities themselves, not just teacher configuration.
            if method == "probability":
                cache_counts[f"reference/{partition}"] = values
            else:
                cache_roundoff[f"{method}/{partition}"] = validate_reused_probabilities(
                    cache_counts[f"reference/{partition}"], values)
    signature = validate_matching_teacher_configs(signatures)
    for partition in PARTITIONS:
        del cache_counts[f"reference/{partition}"]

    # Verify preprocessing against the saved label-only reference transformer.
    # Saved artifacts are trusted local project outputs, never third-party pickles.
    for name in ("label_only",):
        run = runs[name]
        files[str(run / "model.joblib")] = file_sha256(run / "model.joblib")
        saved = joblib.load(run / "model.joblib")["preprocessor"]
        if not np.array_equal(saved.get_feature_names_out(), experiment.feature_names):
            raise ValueError(f"Encoded feature names differ from {name}")
        drop = [experiment.target, *config["data"].get("excluded_columns", [])]
        time_column = config["data"]["split"].get("time_column")
        if time_column and time_column not in drop:
            drop.append(time_column)
        for partition in PARTITIONS:
            raw = getattr(experiment.splits, partition).drop(columns=drop)
            old = sparse.csr_matrix(saved.transform(raw))
            new = sparse.csr_matrix(experiment.features[partition])
            delta = old - new
            if delta.nnz and np.max(np.abs(delta.data)) > 1e-12:
                raise ValueError(f"Preprocessing differs: {name}/{partition}")

    data_path = Path(config["data"]["path"])
    data_files = [data_path] if data_path.is_file() else sorted(data_path.glob("*.csv"))
    versions = {}
    for package in ("numpy", "pandas", "scipy", "scikit-learn", "xgboost", "tabpfn", "imodels"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    commit = subprocess.check_output(
        ["git", "-c", f"safe.directory={ROOT.as_posix()}", "-C", str(ROOT), "rev-parse", "HEAD"],
        text=True,
    ).strip()
    record = {
        "status": "data_and_artifact_alignment_verified_no_model_training",
        "protocol_version": protocol["protocol_version"], "git_commit": commit,
        "git_dirty": bool(subprocess.check_output(
            ["git", "-c", f"safe.directory={ROOT.as_posix()}", "-C", str(ROOT),
             "status", "--porcelain"], text=True).strip()),
        "resolved_config": config, "benchmark_protocol": protocol,
        "dataset": dataset, "rows": {key: len(value) for key, value in indices.items()},
        "teacher_configuration": signature, "teacher_cache_rows": cache_counts,
        "teacher_cache_max_abs_roundoff": cache_roundoff,
        "source_artifact_sha256": files,
        "raw_data_sha256": {str(path): file_sha256(path) for path in data_files},
        "source_code_sha256": {
            str(path): file_sha256(path)
            for path in sorted([*(ROOT / "src").rglob("*.py"),
                                *(ROOT / "configs").rglob("*.yaml")])
        },
        "package_versions": versions,
        "limitation": "Historical runs did not record raw-file hashes; current checks establish "
                      "split, label, summary and fitted-preprocessing consistency, not a historical raw-file hash.",
    }
    joblib.dump(experiment.preprocessor, output / "preprocessor.joblib")
    write_json(output / "preflight.json", record)
    return record, experiment


def main():
    parser = argparse.ArgumentParser(description="Check external benchmark data alignment; no model training")
    parser.add_argument("--workspace", type=Path, required=True, help="Parent of the four existing worktrees")
    parser.add_argument("--output", type=Path, required=True, help="New directory for preparation artifacts")
    parser.add_argument("--dataset", choices=("online_shoppers", "hotel_booking", "ieee_cis", "all"), default="all")
    args = parser.parse_args()
    protocol = load_config(ROOT / "configs/benchmarks/protocol.yaml")
    datasets = protocol["datasets"] if args.dataset == "all" else [args.dataset]
    for dataset in datasets:
        record, _ = prepare_dataset(protocol, dataset, args.workspace.resolve(), args.output.resolve() / dataset)
        print(json.dumps({"dataset": dataset, "status": record["status"], "rows": record["rows"]}))


if __name__ == "__main__":
    main()
