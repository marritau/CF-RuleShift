"""Audit completed native extraction artifacts without training."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import joblib

from cf_ruleshift.data.load_datasets import load_configured_dataset
from scipy.special import logit
from cf_ruleshift.evaluation import classification_metrics

from .contracts import file_sha256
from .run_extraction import label_metrics


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def assert_metrics(actual, saved):
    if actual.keys() != saved.keys() or any(not np.isclose(actual[key], saved[key], rtol=0, atol=1e-12)
                                          for key in actual):
        raise ValueError("Stored extraction metrics do not match predictions")


def audit_bat(dataset_path):
    path = dataset_path / "born_again"
    metadata = read(path / "metadata.json")
    if metadata["status"] != "complete_native_labels_and_postcalibration":
        return {"status": metadata["status"]}
    if metadata["native_output_tree_sha256"] != file_sha256(path / "native.tree"):
        raise ValueError("Native output tree changed")
    indices = read(dataset_path / "preparation/split_indices.json")
    metrics = read(path / "label_metrics.json")
    for partition, rows in indices.items():
        predictions = pd.read_csv(path / f"labels_{partition}.csv", float_precision="round_trip")
        if predictions.row_index.tolist() != rows:
            raise ValueError("Native extraction rows differ from prepared split")
        assert_metrics(label_metrics(predictions.y_true, predictions.native_class), metrics[partition]["native_tree"])
        assert_metrics(label_metrics(predictions.y_true, predictions.teacher_class), metrics[partition]["native_teacher"])
        if not np.isclose(np.mean(predictions.native_class == predictions.teacher_class),
                          metrics[partition]["teacher_agreement"], rtol=0, atol=1e-12):
            raise ValueError("Teacher agreement differs")
    baseline_path = Path(next(path for path in read(dataset_path / "preparation/preflight.json")["source_artifact_sha256"]
                              if "CF-RuleShift-main" in path and path.endswith("predictions_test.csv")))
    baseline = pd.read_csv(baseline_path, float_precision="round_trip")
    native_test = pd.read_csv(path / "labels_test.csv", float_precision="round_trip")
    np.testing.assert_array_equal(native_test.y_true, baseline.y_true)
    probabilities = pd.read_csv(path / "predictions_test.csv", float_precision="round_trip")
    np.testing.assert_array_equal(probabilities.row_index, baseline.row_index)
    np.testing.assert_array_equal(probabilities.y_true, baseline.y_true)
    calibrated = read(path / "metrics_test_by_calibration.json")
    for method in ("platt", "isotonic"):
        assert_metrics(classification_metrics(probabilities.y_true, probabilities[f"probability_{method}"]),
                       calibrated[method])
    return {"status": "complete", "test": metrics["test"], "calibrated": calibrated,
            "complexity": read(path / "complexity.json"), "timing": read(path / "timing.json")}


def audit_tabprobe(path):
    metadata_path = path / "metadata.json"
    if not metadata_path.exists():
        return {"status": "not_started"}
    metadata = read(metadata_path)
    if metadata["status"] != "complete":
        return {"status": metadata["status"]}
    preparation = sorted(path.glob("preparation-*/preflight.json"))[-1]
    preflight = read(preparation)
    for data_path, expected in metadata["raw_data_sha256"].items():
        if file_sha256(Path(data_path)) != expected:
            raise ValueError("TabProbe source data changed")
    indices = read(preparation.parent / "split_indices.json")
    baseline_path = Path(next(path for path in preflight["source_artifact_sha256"]
                              if "CF-RuleShift-main" in path and path.endswith("predictions_test.csv")))
    baseline = pd.read_csv(baseline_path, float_precision="round_trip")
    saved = pd.read_csv(path / "predictions_test.csv", float_precision="round_trip")
    np.testing.assert_array_equal(saved.row_index, baseline.row_index)
    np.testing.assert_array_equal(saved.row_index, indices["test"])
    np.testing.assert_array_equal(saved.y_true, baseline.y_true)
    frame = load_configured_dataset(preflight["resolved_config"]["data"])
    target = preflight["resolved_config"]["data"]["target"]
    test = frame.loc[indices["test"]].copy()
    np.testing.assert_array_equal(test[target], saved.y_true)
    bundle = joblib.load(path / "model.joblib")
    test[target] = next(iter(bundle["classifier"].class_map))
    categorical = bundle["discretizer"].transform(test)
    classes, probabilities = bundle["classifier"].predict_with_probability(categorical)
    np.testing.assert_array_equal(probabilities, saved.probability_uncalibrated)
    metrics = read(path / "metrics_test_by_calibration.json")
    for method in ("identity", "platt", "isotonic"):
        scores = logit(np.clip(probabilities, 1e-12, 1 - 1e-12)) if bundle.get("calibration_input") == "clipped_logit" else probabilities
        values = probabilities if method == "identity" else bundle["calibrators"][method].predict(scores)
        np.testing.assert_array_equal(values, saved[f"probability_{method}"])
        assert_metrics(classification_metrics(saved.y_true, values), metrics[method])
    if "native_class" in saved:
        np.testing.assert_array_equal(classes, saved.native_class)
    return {"status": "complete", "metrics": metrics, "complexity": read(path / "complexity.json"),
            "native_label_metrics": label_metrics(saved.y_true, classes), "timing": read(path / "timing.json")}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--tabprobe-root", type=Path)
    args = parser.parse_args()
    rows = {dataset: audit_bat(args.root / dataset) for dataset in ("online_shoppers", "hotel_booking", "ieee_cis")}
    tabprobe = {dataset: audit_tabprobe(args.tabprobe_root / dataset) for dataset in rows} if args.tabprobe_root else {}
    lines = ["# Extraction and rule-mining checks, 2026-12-10", "",
             "Stage 4 is incomplete. Completed native BA-Trees runs are reported below;",
             "TabProbe matched-Fast runs and source blockers are listed separately.", "",
             "## BA-Trees: native teacher and extracted tree", "",
             "All original rows/splits/features are retained. The native teacher is ten",
             "depth-3 RF trees with hard leaf-class voting, ties to zero. This is a fixed",
             "native reference configuration, not TabPFN distillation or a tuned forest.", "",
             "| Dataset | Status | Tree accuracy | Balanced accuracy | F1 positive | Teacher agreement | Leaves | Max path length |",
             "|---|---|---:|---:|---:|---:|---:|---:|"]
    for dataset, row in rows.items():
        if row["status"] != "complete":
            lines.append(f"| {dataset} | {row['status']} | — | — | — | — | — | — |")
            continue
        test = row["test"]
        native, complexity = test["native_tree"], row["complexity"]
        lines.append(f"| {dataset} | complete | {native['accuracy']:.4f} | {native['balanced_accuracy']:.4f} | "
                     f"{native['f1_positive']:.4f} | {test['teacher_agreement']:.4f} | "
                     f"{complexity['leaf_rules']} | {complexity['max_conditions_per_path']} |")
    lines += ["", "The observed teacher and student class predictions agree on every retained",
              "partition in the two completed runs. The Online Shoppers teacher predicts",
              "only the negative class; Hotel also has low positive recall. Faithful extraction",
              "therefore does not establish a useful classifier. The extracted trees exceed",
              "CF-RuleShift's 64/3 budget; they are native external references, not compact",
              "capacity-matched competitors. Heuristic execution without CPLEX does not",
              "certify global faithfulness or optimality. Native text thresholds are rounded.", "",
              "Native BA-Trees predicts classes only. No identity probability, raw AUROC,",
              "log loss or Brier is fabricated from class labels. Platt/isotonic applied to",
              "these two-valued scores are additional calibrated variants fitted only on",
              "D_calibration:", "",
              "| Dataset | Calibration | AUROC | AP | Log loss | Brier |",
              "|---|---|---:|---:|---:|---:|"]
    for dataset, row in rows.items():
        for method, metrics in row.get("calibrated", {}).items():
            lines.append(f"| {dataset} | {method} | {metrics['auroc']:.4f} | {metrics['average_precision']:.4f} | "
                         f"{metrics['log_loss']:.4f} | {metrics['brier_score']:.4f} |")
    lines += ["", "IEEE-CIS extraction reached the configured 300-second timeout; no result",
              "is reported and no data, feature or teacher reduction was used to force completion.", "",
              "## TabProbe matched Fast", "",
              "The approved adaptation uses V3.5 Fast, estimators 1/1/2 and context caps",
              "1000/5000/5000. All original train rows fit discretisation and CBA; outer",
              "splits remain unchanged. Single/pair query populations are 2673, 25409",
              "and 2675588. IEEE-CIS's native pair of dense float64 matrices would require",
              "93.73 GiB. Streaming avoids that allocation and retains the complete query set.", "",
              "Per-feature reconstruction is essential: cached binary teacher probabilities",
              "cannot replace it. The streaming queries, rule extraction thresholds and",
              "class-rule filtering are checked against the pinned source implementation.", "",
              "| Dataset | Status | Identity AUROC / AP | Identity LL / Brier | Platt LL / Brier | Isotonic LL / Brier | Rules / max conditions |",
              "|---|---|---:|---:|---:|---:|---:|"]
    for dataset, row in tabprobe.items():
        if row["status"] != "complete":
            lines.append(f"| {dataset} | {row['status']} | — | — | — | — | — |")
            continue
        identity, platt, isotonic = (row["metrics"][key] for key in ("identity", "platt", "isotonic"))
        complexity = row["complexity"]
        lines.append(f"| {dataset} | complete | {identity['auroc']:.4f} / {identity['average_precision']:.4f} | "
                     f"{identity['log_loss']:.4f} / {identity['brier_score']:.4f} | "
                     f"{platt['log_loss']:.4f} / {platt['brier_score']:.4f} | "
                     f"{isotonic['log_loss']:.4f} / {isotonic['brier_score']:.4f} | "
                     f"{complexity['selected_rules']} / {complexity['max_conditions']} |")
    lines += ["", "Online Shoppers: the 13-rule TabProbe CBA student is smaller than the",
              "64-rule CF-RuleShift baseline, but has lower AUROC/AP (0.8712/0.5246 versus",
              "0.9383/0.7890). Calibration improves its probability losses without closing",
              "the ranking-quality gap. This fixed, matched-Fast adaptation is not a claim",
              "about the paper's best configuration. Reconstruction took about 293 seconds",
              "on CPU with one thread; this is not an end-to-end inference benchmark.", "",
              "## Remaining source blockers", "",
              "STruGMA head aef24b4b9d0c7337c19d1502593b1213240e8374 imports local modules",
              "read_dataset_for_constraint, utils and truncated_normal that are absent at that",
              "revision. Some utilities exist in earlier history; restoring a consistent runnable",
              "version remains unresolved. No licence file was found at the pinned head.", "",
              "Bastani's author implementation was not located in the audited paper/project",
              "sources. No ordinary surrogate tree is presented under that method's name.", "",
              "Audit: all completed BA metrics recalculated from saved full-partition",
              "predictions, split indices and test labels checked, output-tree hashes checked.",
              "Completed TabProbe bundles are independently reloaded and replayed on the",
              "full original test split; all three probability variants and metrics must match."]
    args.report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({dataset: row["status"] for dataset, row in rows.items()}))


if __name__ == "__main__":
    main()
