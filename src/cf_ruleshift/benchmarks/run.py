from __future__ import annotations

import argparse
import importlib.metadata
import json
import platform
import time
import traceback
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.special import logit
from threadpoolctl import threadpool_limits

from cf_ruleshift.config import load_config
from cf_ruleshift.pipelines.common import write_json

from .adapters import build_reference
from .contracts import aligned_predictions, file_sha256, verify_preflight
from .evaluation import evaluate_probabilities
from .prepare import ROOT, prepare_dataset, reference_runs


def native_complexity(model, features, output: Path) -> dict:
    estimator = model.estimator
    result = {"representation": type(estimator).__name__, "active_rules": None,
              "total_conditions": None, "used_encoded_features": None}
    if hasattr(estimator, "_get_rules"):
        terms = estimator._get_rules(exclude_zero_coef=True)
        terms.to_csv(output / "active_terms.csv", index=False)
        rule_terms = terms[terms.type == "rule"]
        lengths = [len(rule.agg_dict) for rule in estimator.rules_without_feature_names_]
        result.update(
            active_rules=int(len(rule_terms)),
            active_linear_terms=int((terms.type == "linear").sum()),
            total_conditions=int(sum(lengths)),
            max_rule_length=int(max(lengths, default=0)),
        )
    elif hasattr(estimator, "tree_"):
        tree = estimator.tree_
        lengths = []
        stack = [(0, 0)]
        while stack:
            node, depth = stack.pop()
            if tree.children_left[node] == -1:
                lengths.append(depth)
            else:
                stack.extend([(tree.children_left[node], depth + 1),
                              (tree.children_right[node], depth + 1)])
        result.update(leaf_rules=int(len(lengths)), total_conditions=int(sum(lengths)),
                      max_rule_length=int(max(lengths, default=0)),
                      used_encoded_features=int(np.unique(tree.feature[tree.feature >= 0]).size))
    elif hasattr(estimator, "estimators_"):
        result["trees"] = int(len(estimator.estimators_))
        result["nodes"] = int(sum(tree.tree_.node_count for tree in estimator.estimators_))
    elif hasattr(estimator, "get_booster"):
        result["trees"] = len(estimator.get_booster().get_dump())
    if hasattr(estimator, "named_steps"):
        linear = estimator.steps[-1][1]
        result["nonzero_coefficients"] = int(np.count_nonzero(linear.coef_))
        result["used_encoded_features"] = int(np.count_nonzero(linear.coef_))
        result["solver_iterations"] = linear.n_iter_.tolist()
    return result


def postprocess(probability, calibrators):
    scores = logit(np.clip(probability, 1e-12, 1 - 1e-12))
    return {"identity": probability,
            **{name: calibrators[name].predict(scores) for name in ("platt", "isotonic")}}


def inference_benchmark(experiment, model, calibrators) -> dict:
    """Time the complete CPU predictor including preprocessing on every row."""
    data_config = experiment.config["data"]
    excluded = [experiment.target, *data_config.get("excluded_columns", [])]
    time_column = data_config["split"].get("time_column")
    if time_column and time_column not in excluded:
        excluded.append(time_column)
    raw = experiment.splits.test.drop(columns=excluded)

    def predict_all():
        output = []
        for start in range(0, len(raw), 1000):
            matrix = experiment.preprocessor.transform(raw.iloc[start:start + 1000])
            probability = model.predict_probability(matrix)
            output.append(postprocess(probability, calibrators))
        return {name: np.concatenate([batch[name] for batch in output])
                for name in ("identity", "platt", "isotonic")}

    predict_all()  # untimed warmup
    durations = []
    for _ in range(5):
        started = time.perf_counter()
        predict_all()
        durations.append(time.perf_counter() - started)
    return {"scope": "preprocessing_plus_native_predictor_plus_all_three_calibrators",
            "device": "cpu", "threads": 1, "batch_size": 1000, "warmups": 1,
            "repeats": 5, "seconds": durations,
            "median_ms_per_1000_rows": float(np.median(durations) * 1_000_000 / len(raw))}


def run_model(name, protocol, record, experiment, workspace: Path, output: Path):
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite {output}")
    output.mkdir(parents=True)
    dataset = record["dataset"]
    write_json(output / "run_status.json", {"status": "running", "model": name, "dataset": dataset})
    started = time.perf_counter()
    model = None
    captured_warnings = []
    if name == "tabpfn_cached":
        teacher_dir = reference_runs(workspace, dataset)["probability"]
        probabilities = {
            part: aligned_predictions(teacher_dir / f"teacher_predictions_{part}.csv",
                                      getattr(experiment.splits, part).index,
                                      experiment.labels[part], "teacher_probability")
            for part in ("calibration", "test")
        }
        fit_seconds = None
        native_seconds = None
    else:
        model = build_reference(name, protocol["models"][name], experiment.seed)
        fit_start = time.perf_counter()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            model.fit(experiment.features["train"], experiment.labels["train"])
        fit_seconds = time.perf_counter() - fit_start
        captured_warnings = sorted({f"{type(item.message).__name__}: {item.message}" for item in caught})
        prediction_start = time.perf_counter()
        probabilities = {part: model.predict_probability(experiment.features[part])
                         for part in ("calibration", "test")}
        native_seconds = time.perf_counter() - prediction_start

    calibration_start = time.perf_counter()
    metrics, predictions, calibrators = evaluate_probabilities(
        probabilities["calibration"], experiment.labels["calibration"],
        probabilities["test"], experiment.labels["test"], experiment.splits.test.index,
    )
    calibration_evaluation_seconds = time.perf_counter() - calibration_start
    for method, values in metrics.items():
        write_json(output / f"metrics_test_{method}.json", values)
    write_json(output / "metrics_test_by_calibration.json", metrics)
    predictions.to_csv(output / "predictions_test.csv", index=False)
    pd.DataFrame({"row_index": experiment.splits.calibration.index,
                  "y_true": experiment.labels["calibration"],
                  "probability_uncalibrated": probabilities["calibration"]}).to_csv(
                      output / "predictions_calibration.csv", index=False)
    write_json(output / "split_indices.json", experiment.splits.indices())
    write_json(output / "warnings.json", captured_warnings)
    if model is not None:
        complexity = native_complexity(model, experiment.features["test"], output)
        joblib.dump({"preprocessor": experiment.preprocessor, "reference": model,
                     "calibrators": calibrators}, output / "model.joblib")
        model_size = (output / "model.joblib").stat().st_size
        timing = inference_benchmark(experiment, model, calibrators)
    else:
        complexity = {"representation": "TabPFN V3.5 Fast cached held-out predictions",
                      "teacher_configuration": record["teacher_configuration"]}
        model_size = None
        timing = {"median_ms_per_1000_rows": None,
                  "reason": "Cached predictions cannot measure standalone teacher inference or deployment size"}
        joblib.dump(calibrators, output / "calibrators.joblib")
    write_json(output / "complexity.json", {**complexity, "bundle_size_bytes": model_size})
    write_json(output / "timing.json", {**timing, "model_fit_seconds": fit_seconds,
                                        "calibration_and_evaluation_seconds": calibration_evaluation_seconds,
                                        "native_calibration_and_test_prediction_seconds": native_seconds,
                                        "total_seconds": time.perf_counter() - started})
    write_json(output / "run_metadata.json", {
        "protocol_version": protocol["protocol_version"], "dataset": dataset,
        "model": name, "seed": experiment.seed, "rows": record["rows"],
        "preparation": str(experiment.output_dir / "preflight.json"),
        "preparation_sha256": file_sha256(experiment.output_dir / "preflight.json"),
        "model_config": protocol["models"].get(name, record["teacher_configuration"]),
        "git_commit": record["git_commit"], "git_dirty": record["git_dirty"],
        "package_versions": record["package_versions"], "python": platform.python_version(),
        "source_code_sha256": record["source_code_sha256"],
        "source_locks": load_config(ROOT / "configs/benchmarks/sources.yaml"),
        "tuning": protocol["selection"], "teacher_used_at_inference": name == "tabpfn_cached",
        "training_labels": "train_only", "calibration_labels": "calibration_only",
    })
    write_json(output / "run_status.json", {"status": "complete", "model": name, "dataset": dataset})
    print(json.dumps({"dataset": dataset, "model": name, "fit_seconds": fit_seconds,
                      "identity": metrics["identity"], "warnings": captured_warnings}), flush=True)


def main():
    parser = argparse.ArgumentParser(description="Run external references on the complete fixed comparison data")
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dataset", choices=("online_shoppers", "hotel_booking", "ieee_cis", "all"), default="all")
    parser.add_argument("--models", nargs="+", default=["tabpfn_cached", "logistic_regression", "extratrees", "xgboost", "compact_tree", "rulefit"],
                        choices=("tabpfn_cached", "logistic_regression", "extratrees", "xgboost", "compact_tree", "rulefit"))
    args = parser.parse_args()
    protocol = load_config(ROOT / "configs/benchmarks/protocol.yaml")
    if len(args.models) != len(set(args.models)):
        raise ValueError("Duplicate model names")
    if protocol["selection"]["policy"] != "fixed_no_search":
        raise ValueError("This runner supports prespecified fixed references only")
    datasets = protocol["datasets"] if args.dataset == "all" else [args.dataset]
    failures = []
    with threadpool_limits(limits=1):
        for dataset in datasets:
            dataset_output = args.output.resolve() / dataset
            print(f"Preparing full data and reference checks: {dataset}", flush=True)
            record, experiment = prepare_dataset(protocol, dataset, args.workspace.resolve(),
                                                 dataset_output / "preparation")
            verify_preflight(experiment.output_dir / "preflight.json")
            for name in args.models:
                print(f"Starting {dataset}/{name}", flush=True)
                output = dataset_output / name
                try:
                    run_model(name, protocol, record, experiment, args.workspace.resolve(), output)
                except Exception:
                    error = traceback.format_exc()
                    failures.append(f"{dataset}/{name}")
                    if output.exists():
                        write_json(output / "failure.json", {"error": error})
                    print(error, flush=True)
    if failures:
        raise RuntimeError(f"Incomplete runs: {failures}")


if __name__ == "__main__":
    main()
