"""Standalone public foundation models on the frozen comparison population."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
import torch
from scipy import sparse

from cf_ruleshift.config import load_config
from cf_ruleshift.pipelines.common import write_json

from .contracts import file_sha256
from .evaluation import evaluate_probabilities
from .prepare import ROOT, prepare_dataset
from .sources import download_weights


def build_model(name, settings, weights, device, seed):
    if name == "tabicl":
        from tabicl import TabICLClassifier
        return TabICLClassifier(model_path=str(weights), allow_auto_download=False,
            n_estimators=settings["n_estimators"], batch_size=settings["ensemble_batch_size"],
            device=device, random_state=seed, offload_mode=settings["offload_mode"], use_fa3=False)
    if name == "tabdpt":
        from tabdpt import TabDPTClassifier
        return TabDPTClassifier(model_weight_path=str(weights), device=device,
            context_reduction=settings["context_reduction"], feature_reduction=settings["feature_reduction"],
            compile=settings["compile"], use_flash=settings["use_flash"], verbose=False)
    raise ValueError(f"Unsupported foundation model: {name}")


def positive_probability(model, name, features, settings, seed):
    dense = features.toarray() if sparse.issparse(features) else np.asarray(features)
    if name == "tabdpt":
        probabilities = model.ensemble_predict_proba(dense, n_ensembles=settings["n_ensembles"],
            context_size=settings["context_size"], batch_size=settings["prediction_batch_size"], seed=seed)
        # Native TabDPT requires 0..K-1 labels, verified before model.fit.
        return np.asarray(probabilities)[:, 1]
    batches = []
    size = settings["prediction_batch_size"]
    classes = np.asarray(model.classes_)
    positive = np.flatnonzero(classes == 1)
    if positive.size != 1:
        raise ValueError("Foundation model lacks a unique positive class")
    for start in range(0, len(dense), size):
        batches.append(np.asarray(model.predict_proba(dense[start:start + size]))[:, positive[0]])
    return np.concatenate(batches)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", choices=["tabicl", "tabdpt"], required=True)
    parser.add_argument("--dataset", choices=["online_shoppers", "hotel_booking", "ieee_cis"], required=True)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; refusing an accidental CPU run")
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    protocol = load_config(ROOT / "configs/benchmarks/protocol.yaml")
    record, experiment = prepare_dataset(protocol, args.dataset, ROOT.parent, output / "preparation", bundle=args.bundle)
    settings = load_config(ROOT / "configs/benchmarks/gpu.yaml")[args.method]
    torch.manual_seed(experiment.seed)
    np.random.seed(experiment.seed)
    np.testing.assert_array_equal(np.unique(experiment.labels["train"]), [0, 1])
    weights = download_weights(args.method)
    metadata = {"status": "running", "method": args.method, "dataset": args.dataset,
                "settings": settings, "device": args.device, "seed": experiment.seed,
                "weight_sha256": file_sha256(weights),
                "source": load_config(ROOT / "configs/benchmarks/sources.yaml")["sources"][args.method],
                "input_manifest_sha256": record["portable_manifest_sha256"],
                "full_train_rows": len(experiment.labels["train"]), "extra_dataset_sampling": False}
    write_json(output / "metadata.json", metadata)
    model = build_model(args.method, settings, weights, args.device, experiment.seed)
    started = time.perf_counter()
    # Full train is retained. TabDPT's native retrieval/PCA is explicitly recorded,
    # rather than externally dropping rows or taking the first N columns.
    model.fit(experiment.features["train"].toarray(), experiment.labels["train"])
    fit_seconds = time.perf_counter() - started
    native = {}
    for partition in ("calibration", "test"):
        print(f"{args.method}/{args.dataset}: full {partition}", flush=True)
        native[partition] = positive_probability(model, args.method, experiment.features[partition], settings, experiment.seed)
    metrics, predictions, calibrators = evaluate_probabilities(native["calibration"], experiment.labels["calibration"],
        native["test"], experiment.labels["test"], experiment.splits.test.index.tolist())
    predictions.to_csv(output / "predictions_test.csv", index=False)
    np.savez(output / "native_probabilities.npz", calibration=native["calibration"], test=native["test"])
    joblib.dump(calibrators, output / "calibrators.joblib")
    write_json(output / "metrics_test_by_calibration.json", metrics)
    write_json(output / "timing.json", {"fit_seconds": fit_seconds,
                                       "fit_and_full_predictions_seconds": time.perf_counter() - started})
    write_json(output / "metadata.json", {**metadata, "status": "complete",
        "persistence": "Pinned public weights + exact input bundle + config + native probabilities + calibrators; no copied FM weights",
        "native_feature_projection": "PCA from all input columns if wider than checkpoint" if args.method == "tabdpt" else None})
    print(json.dumps(metrics), flush=True)


if __name__ == "__main__":
    main()
