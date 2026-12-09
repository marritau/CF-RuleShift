from __future__ import annotations

import argparse
import importlib
import json
import subprocess
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import psutil
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from threadpoolctl import threadpool_limits

from cf_ruleshift.config import load_config
from cf_ruleshift.evaluation import classification_metrics
from cf_ruleshift.models import ProbabilityCalibrator
from cf_ruleshift.pipelines.common import write_json

from .born_again import BornAgainTree, export_forest, extract, hard_vote_teacher
from .contracts import file_sha256
from .prepare import ROOT, prepare_dataset


def label_metrics(labels, predicted):
    return {"accuracy": float(accuracy_score(labels, predicted)),
            "balanced_accuracy": float(balanced_accuracy_score(labels, predicted)),
            "f1_positive": float(f1_score(labels, predicted, zero_division=0)),
            "predicted_positive_rows": int(np.count_nonzero(predicted))}


def source_revision(path: Path, expected: str) -> dict:
    revision = subprocess.check_output(
        ["git", "-c", f"safe.directory={path.as_posix()}", "-C", str(path), "rev-parse", "HEAD"],
        text=True).strip()
    if revision != expected:
        raise ValueError(f"Upstream revision differs: {path}")
    return {"revision": revision, "path": str(path)}


def profile_tabprobe(experiment, vendor: Path, config: dict, output: Path):
    """Use native discretisation on all training rows, count queries without allocating them."""
    sys.path.insert(0, str(vendor.resolve()))
    module = importlib.import_module("src.wrapper.tabprobe")
    data_config = experiment.config["data"]
    excluded = list(data_config.get("excluded_columns", []))
    time_column = data_config["split"].get("time_column")
    if time_column and time_column not in excluded:
        excluded.append(time_column)
    train = experiment.splits.train.drop(columns=excluded).copy()
    # pandas 3 string dtype did not exist in the upstream pandas-2 environment.
    for column in train.select_dtypes(include=["str", "string"]).columns:
        train[column] = train[column].astype(object)
    categorical, binned_columns = module.discretize_numerical(train, n_bins=config["n_bins"])
    sizes = [int(categorical[column].nunique(dropna=False)) for column in categorical]
    dimension = sum(sizes)
    pairs = (dimension ** 2 - sum(size ** 2 for size in sizes)) // 2
    queries = dimension + pairs
    native_matrix_bytes = queries * dimension * 8
    record = {
        "status": "profile_only_no_fm_predictions_or_classification_result",
        "training_rows": len(train), "original_columns_including_target": len(sizes),
        "training_only_discretization": True, "n_bins": config["n_bins"],
        "one_hot_dimensions": dimension, "categories_per_column": dict(zip(train.columns, sizes)),
        "binned_columns": binned_columns,
        "single_antecedent_queries": dimension, "two_antecedent_queries": pairs,
        "total_native_experiment_queries": queries,
        "native_query_array_bytes_float64": native_matrix_bytes,
        "native_query_array_gib_float64": native_matrix_bytes / (1024 ** 3),
        "minimum_query_plus_reconstruction_gib": 2 * native_matrix_bytes / (1024 ** 3),
        "minimum_feature_query_predictions": queries * len(sizes),
        "cuda_available": torch.cuda.is_available(),
        "available_host_memory_gib": psutil.virtual_memory().available / (1024 ** 3),
        "native_context_rows_per_feature": len(train),
        "cached_binary_teacher_probabilities_reusable": False,
        "reason": "Native per-feature conditional reconstruction needs new teacher calls. "
                  "Current fixed project FM API/checkpoint differs from upstream tabpfn==8.0.2. "
                  "No row/query reduction or unverified checkpoint substitution was performed.",
        "input_type_bridge": "pandas-3 string columns exposed as object for native discretizer",
    }
    write_json(output / "tabprobe_resource_profile.json", record)
    print(json.dumps({"dataset": data_config["dataset"], "tabprobe_profile": {
        key: record[key] for key in ("training_rows", "one_hot_dimensions",
                                    "total_native_experiment_queries", "minimum_query_plus_reconstruction_gib")}}), flush=True)


def run_bat(experiment, config: dict, executable: Path, output: Path):
    output.mkdir()
    started = time.perf_counter()
    forest = RandomForestClassifier(random_state=experiment.seed, **config["teacher"])
    forest.fit(experiment.features["train"], experiment.labels["train"])
    teacher_fit_seconds = time.perf_counter() - started
    export_forest(forest, output / "forest.txt", experiment.config["data"]["dataset"])
    started = time.perf_counter()
    try:
        tree = extract(executable, output / "forest.txt", output / "native", timeout=config["timeout_seconds"])
    except subprocess.TimeoutExpired:
        write_json(output / "metadata.json", {
            "status": "incomplete_native_extraction_timeout", "config": config,
            "timeout_seconds": config["timeout_seconds"],
            "teacher_fit_seconds": teacher_fit_seconds,
            "data_or_teacher_reduction_performed": False,
            "classification_result_available": False,
        })
        print(json.dumps({"dataset": experiment.config["data"]["dataset"],
                          "born_again_status": "timeout_no_student_result"}), flush=True)
        return
    extraction_seconds = time.perf_counter() - started
    results = {}
    for partition in ("train", "validation", "calibration", "test"):
        teacher = hard_vote_teacher(forest, experiment.features[partition])
        predicted = tree.predict(experiment.features[partition])
        results[partition] = {"native_tree": label_metrics(experiment.labels[partition], predicted),
                              "native_teacher": label_metrics(experiment.labels[partition], teacher),
                              "teacher_agreement": float(np.mean(teacher == predicted))}
        pd.DataFrame({"row_index": getattr(experiment.splits, partition).index,
                      "y_true": experiment.labels[partition], "teacher_class": teacher,
                      "native_class": predicted}).to_csv(output / f"labels_{partition}.csv", index=False)
    # Native BA outputs are classes, not probabilities. Only post-calibration
    # probabilities are evaluated; no fabricated identity probability exists.
    calibration = tree.predict(experiment.features["calibration"])
    test = tree.predict(experiment.features["test"])
    calibrators = {}
    probabilities = {}
    for method in ("platt", "isotonic"):
        calibrators[method] = ProbabilityCalibrator().fit_fixed(
            calibration.astype(float), experiment.labels["calibration"], method=method)
        probabilities[method] = calibrators[method].predict(test.astype(float))
    metrics = {method: classification_metrics(experiment.labels["test"], values)
               for method, values in probabilities.items()}
    pd.DataFrame({"row_index": experiment.splits.test.index,
                  "y_true": experiment.labels["test"], "native_class": test,
                  **{f"probability_{method}": values for method, values in probabilities.items()}}).to_csv(
                      output / "predictions_test.csv", index=False)
    joblib.dump({"preprocessor": experiment.preprocessor, "native_tree": tree,
                 "calibrators": calibrators}, output / "model.joblib")
    joblib.dump(forest, output / "native_teacher.joblib")
    tree_restored = joblib.load(output / "model.joblib")["native_tree"]
    np.testing.assert_array_equal(tree_restored.predict(experiment.features["test"]), test)
    write_json(output / "label_metrics.json", results)
    write_json(output / "metrics_test_by_calibration.json", metrics)
    write_json(output / "complexity.json", {**tree.complexity(),
                                           "bundle_size_bytes": (output / "model.joblib").stat().st_size})
    write_json(output / "timing.json", {"teacher_fit_seconds": teacher_fit_seconds,
                                        "native_extraction_seconds": extraction_seconds})
    write_json(output / "metadata.json", {
        "status": "complete_native_labels_and_postcalibration",
        "config": config, "native_probability_available": False,
        "global_faithfulness_certified": False, "cplex_linked": False,
        "reported_teacher_agreement": "empirical_on_each_existing_partition_only",
        "native_teacher": "10 depth-3 trees, hard leaf-class vote; not TabPFN or sklearn probability averaging",
        "executable_sha256": file_sha256(executable),
        "preparation_sha256": file_sha256(experiment.output_dir / "preflight.json"),
        "native_output_tree_sha256": file_sha256(output / "native.tree"),
        "upstream_note": "Heuristic stdout uses a generic OPTIMAL banner and 32-bit cell counts; neither is a certification.",
    })
    print(json.dumps({"dataset": experiment.config["data"]["dataset"],
                      "born_again_test": results["test"], "complexity": tree.complexity()}), flush=True)


def main():
    parser = argparse.ArgumentParser(description="Native BA-Trees and full-data TabProbe resource audit")
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = args.output.resolve()
    if root.exists():
        raise FileExistsError(root)
    protocol = load_config(ROOT / "configs/benchmarks/protocol.yaml")
    config = load_config(ROOT / "configs/benchmarks/extraction.yaml")
    locks = load_config(ROOT / "configs/benchmarks/sources.yaml")["sources"]
    vendor = ROOT / "outputs/benchmarks/vendor"
    root.mkdir(parents=True)
    sources = {key: source_revision(vendor / directory, locks[key]["commit"])
               for key, directory in (("born_again_trees", "BA-Trees"), ("strugma", "STruGMA"), ("tabprobe", "tabprobe"))}
    missing = [name for name in ("read_dataset_for_constraint.py", "utils.py", "truncated_normal.py")
               if not list((vendor / "STruGMA").rglob(name))]
    write_json(root / "source_audit.json", {"sources": sources,
        "strugma_missing_imported_local_files": missing,
        "strugma_licence_file_present": bool(list((vendor / "STruGMA").glob("*LICENSE*"))),
        "strugma_status": "blocked_missing_native_modules_not_replaced_by_another_algorithm",
        "bastani_status": "author_implementation_not_located_in_paper_or_project_pages; no invented reproduction",
        "tabprobe_status": "native_import_and_full_training_resource_profile_only; full classifier pending",
    })
    with threadpool_limits(limits=1):
        for dataset in protocol["datasets"]:
            print(f"Full data preparation: {dataset}", flush=True)
            _, experiment = prepare_dataset(protocol, dataset, args.workspace.resolve(),
                                             root / dataset / "preparation")
            profile_tabprobe(experiment, vendor / "tabprobe", config["tabprobe"], root / dataset)
            run_bat(experiment, config["born_again_trees"],
                    ROOT / "outputs/benchmarks/toolchain/bornAgain.exe", root / dataset / "born_again")


if __name__ == "__main__":
    main()
