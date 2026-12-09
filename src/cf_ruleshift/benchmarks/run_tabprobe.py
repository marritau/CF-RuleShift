from __future__ import annotations

import argparse
import ast
import importlib.metadata
import hashlib
import inspect
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import torch
from threadpoolctl import threadpool_limits

from cf_ruleshift.config import load_config
from cf_ruleshift.pipelines.common import write_json

from .contracts import file_sha256
from .evaluation import evaluate_probabilities
from .prepare import ROOT, prepare_dataset
from .sources import ensure_source
from .run_extraction import label_metrics, source_revision
from .tabprobe import TrainingDiscretizer, build_cba, matched_fast_factory, query_count, reconstruct


def reconstruction_ast(path):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    # CBA runs only AFTER reconstruction. Its implementation can be corrected
    # without repeating FM inference, provided every reconstruction AST node
    # and every other lineage field is unchanged.
    tree.body = [node for node in tree.body if getattr(node, "name", None) not in {"FrozenCBA", "build_cba"}]
    return ast.dump(tree, include_attributes=False)


def validate_checkpoint_lineage(previous, current, snapshot, implementation):
    if previous == current:
        return
    if {key: value for key, value in previous.items() if key != "implementation_sha256"} != {
            key: value for key, value in current.items() if key != "implementation_sha256"}:
        raise ValueError("Checkpoint data/config/environment differs")
    if (not snapshot.exists() or file_sha256(snapshot) != previous["implementation_sha256"]
            or reconstruction_ast(snapshot) != reconstruction_ast(implementation)):
        raise ValueError("Checkpoint reconstruction source differs")


def dataset_factory(config):
    factory = matched_fast_factory(config)
    if config["n_estimators"] == 1:
        return factory

    def create(n_classes):
        model = factory(n_classes)
        base = model.estimator if n_classes > 10 else model
        base.set_params(n_estimators=config["n_estimators"])
        return model
    return create


def main():
    parser = argparse.ArgumentParser(description="Full-query TabProbe with matched TabPFN Fast")
    parser.add_argument("--workspace", type=Path, default=ROOT.parent)
    parser.add_argument("--bundle", type=Path, help="Exported, hash-checked portable input directory")
    parser.add_argument("--device", default=None, help="Explicit cpu or cuda:0; no silent CPU fallback")
    parser.add_argument("--query-batch-size", type=int, default=None, help="Memory batching only; retains all queries")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dataset", choices=["online_shoppers", "hotel_booking", "ieee_cis"], required=True)
    parser.add_argument("--stop-after-features", type=int, help="Runtime pilot only; never publish partial metrics")
    args = parser.parse_args()
    if args.stop_after_features is not None and args.stop_after_features < 1:
        parser.error("--stop-after-features must be positive")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if (output / "metrics_test_by_calibration.json").exists():
        raise FileExistsError("A completed result already exists")
    protocol = load_config(ROOT / "configs/benchmarks/protocol.yaml")
    extraction = load_config(ROOT / "configs/benchmarks/extraction.yaml")
    settings = extraction["tabprobe"]
    fast = settings["matched_fast"]
    if settings["max_antecedents"] != 2 or fast["context_selection"] != "first_training_rows":
        raise ValueError("Unsupported query/context policy; do not silently change the approved adaptation")
    config = {"seed": extraction["seed"], "n_bins": settings["n_bins"],
              "ant_similarity": settings["ant_similarity"], "cons_similarity": settings["cons_similarity"],
              "query_batch_size": settings["query_batch_size"], "noise_factor": fast["noise_factor"],
              "device": fast["device"], "context_cap": fast["context_caps"][args.dataset],
              "model_version": fast["model_version"], "n_estimators": fast["n_estimators"][args.dataset]}
    if args.device is not None:
        config["device"] = args.device
    if args.query_batch_size is not None:
        if args.query_batch_size < 1:
            parser.error("--query-batch-size must be positive")
        config["query_batch_size"] = args.query_batch_size
    if config["device"].startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable; refusing an accidental CPU run")
    expected_estimators = 2 if args.dataset == "ieee_cis" else 1
    if config["model_version"] != "v3.5-fast" or config["n_estimators"] != expected_estimators:
        raise ValueError("Matched Fast configuration differs from the approved experiment")
    vendor = ensure_source("tabprobe")
    lock = load_config(ROOT / "configs/benchmarks/sources.yaml")["sources"]["tabprobe"]["commit"]
    source_revision(vendor, lock)
    sys.path.insert(0, str(vendor))
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        print(f"Full data/split preflight: {args.dataset}", flush=True)
        record, experiment = prepare_dataset(protocol, args.dataset, args.workspace.resolve(),
                                              output / f"preparation-{time.time_ns()}", bundle=args.bundle)
        excluded = list(experiment.config["data"].get("excluded_columns", []))
        time_column = experiment.config["data"]["split"].get("time_column")
        if time_column and time_column not in excluded:
            excluded.append(time_column)
        target = experiment.config["data"]["target"]
        frames = {partition: getattr(experiment.splits, partition).drop(columns=excluded)
                  for partition in ("train", "validation", "calibration", "test")}
        discretizer = TrainingDiscretizer(config["n_bins"]).fit(frames["train"])
        train = discretizer.transform(frames["train"])
        target_values = {}
        for value, label in zip(train[target], experiment.labels["train"]):
            if value in target_values and target_values[value] != int(label):
                raise ValueError("Target categories do not match binary labels")
            target_values[value] = int(label)
        lineage = {"config": config, "dataset": args.dataset, "source_revision": lock,
                   "raw_data_sha256": record["raw_data_sha256"],
                   "source_artifact_sha256": record["source_artifact_sha256"],
                   "implementation_sha256": file_sha256(Path(__file__).with_name("tabprobe.py")),
                   "package_versions": {name: importlib.metadata.version(name)
                                        for name in ("tabpfn", "tabpfn-extensions", "numpy", "pandas")}}
        if config["n_estimators"] != 1:
            lineage["dataset_factory_sha256"] = hashlib.sha256(inspect.getsource(dataset_factory).encode()).hexdigest()
        checkpoint = output / "reconstruction.joblib"
        implementation = Path(__file__).with_name("tabprobe.py")
        snapshot = output / "reconstruction_source.py"
        state = None
        feature_times = []
        if checkpoint.exists():
            previous = joblib.load(checkpoint)
            validate_checkpoint_lineage(previous["lineage"], lineage, snapshot, implementation)
            if previous["lineage"] != lineage:
                write_json(output / "postprocessing_source_change.json", {
                    "previous_sha256": previous["lineage"]["implementation_sha256"],
                    "current_sha256": lineage["implementation_sha256"],
                    "reconstruction_ast_identical": True,
                    "permitted_changed_components": ["FrozenCBA", "build_cba"],
                })
            state, feature_times = previous["state"], previous["feature_times"]
        else:
            snapshot.write_text(implementation.read_text(encoding="utf-8"), encoding="utf-8")
        write_json(output / "metadata.json", {**lineage, "status": "reconstruction_in_progress",
                   "query_count": query_count([train[column].nunique(dropna=False) for column in train]),
                   "context_rows_used": min(len(train), config["context_cap"]),
                   "complete_training_rows": len(train), "context_selection": "first_training_rows_native_policy",
                   "adaptation": "Matched Fast checkpoint/ensemble/context cap; native CBA M2; streamed full queries"})
        started = time.perf_counter()
        last_feature = started

        def progress(feature, name, accumulator, encoder):
            nonlocal last_feature
            now = time.perf_counter()
            feature_times.append({"feature": feature, "name": name, "seconds": now - last_feature})
            pending = checkpoint.with_suffix(".next")
            joblib.dump({"state": accumulator, "lineage": lineage, "feature_times": feature_times}, pending)
            pending.replace(checkpoint)
            write_json(output / "progress.json", {"completed_features": len(accumulator.completed_features),
                       "total_features": len(accumulator.sizes), "last_feature": name,
                       "feature_times": feature_times, "full_queries_per_feature": query_count(accumulator.sizes),
                       "classification_metrics_available": False})
            print(json.dumps({"completed_features": len(accumulator.completed_features),
                              "total_features": len(accumulator.sizes), "feature": name,
                              "seconds": now - last_feature}), flush=True)
            last_feature = time.perf_counter()

        last_query_update = time.monotonic()

        def query_progress(feature, completed, total):
            nonlocal last_query_update
            now = time.monotonic()
            if now - last_query_update >= 30 or completed == total:
                print(json.dumps({"feature": feature, "queries_done": completed,
                                  "queries_total": total}), flush=True)
                last_query_update = now

        rules, encoder = reconstruct(train, target, config, model_factory=dataset_factory(config),
                                     progress=progress, state=state, stop_after_features=args.stop_after_features,
                                     query_progress=query_progress)
        if rules is None:
            metadata = json.loads((output / "metadata.json").read_text())
            write_json(output / "metadata.json", {**metadata, "status": "pilot_complete_partial_reconstruction"})
            print("Runtime pilot checkpoint saved; no partial classification result published.", flush=True)
            return
        print(f"Mining complete: {len(rules)} class rules; native CBA fit on full train", flush=True)
        write_json(output / "class_rules.json", {"rules": rules})
        classifier, native = build_cba(train, target, rules, target_values, seed=config["seed"])
        # Compare frozen inference with native classes on the FULL calibration
        # and test partitions. Dummy targets cannot enter rule antecedents.
        from src.experiments.classification.cba.data_structures import TransactionDB
        predictions = {}
        for partition in ("calibration", "test"):
            without_labels = frames[partition].copy()
            without_labels[target] = next(iter(target_values))
            categorical = discretizer.transform(without_labels)
            labels, probabilities = classifier.predict_with_probability(categorical)
            native_labels = native.predict_all(TransactionDB.from_DataFrame(categorical, target=target))
            np.testing.assert_array_equal(labels, [target_values[value] for value in native_labels])
            predictions[partition] = probabilities
        metrics, table, calibrators = evaluate_probabilities(predictions["calibration"], experiment.labels["calibration"],
            predictions["test"], experiment.labels["test"], experiment.splits.test.index.tolist())
        table["native_class"] = labels
        table.to_csv(output / "predictions_test.csv", index=False)
        write_json(output / "native_label_metrics.json", label_metrics(experiment.labels["test"], labels))
        bundle = {"discretizer": discretizer, "classifier": classifier, "calibrators": calibrators,
                  "calibration_input": "clipped_logit"}
        joblib.dump(bundle, output / "model.joblib")
        restored = joblib.load(output / "model.joblib")
        np.testing.assert_array_equal(restored["classifier"].predict_with_probability(categorical)[1], predictions["test"])
        lengths = [len(items) for items, _, _ in classifier.rules]
        write_json(output / "complexity.json", {"selected_rules": len(lengths), "candidate_class_rules": len(rules),
                   "max_conditions": max(lengths, default=0), "total_conditions": sum(lengths),
                   "bundle_size_bytes": (output / "model.joblib").stat().st_size})
        write_json(output / "timing.json", {"feature_times": feature_times,
                   "reconstruction_seconds": sum(item["seconds"] for item in feature_times),
                   "final_invocation_seconds": time.perf_counter() - started})
        write_json(output / "metadata.json", {**lineage, "status": "complete", "adaptation": "matched_fast_tabprobe_cba",
                   "native_class_confidence_semantics": "CAR confidence percent /100; default fraction; complement for class 0",
                   "calibration_input": "clipped_logit",
                   "native_cba_class_predictions_verified_full_calibration_and_test": True})
        write_json(output / "metrics_test_by_calibration.json", metrics)
        print(json.dumps(metrics), flush=True)


if __name__ == "__main__":
    main()
