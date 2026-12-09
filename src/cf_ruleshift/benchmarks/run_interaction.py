"""Pinned native SPEX/FBII search and EBM, adapted to the frozen datasets/Fast."""
from __future__ import annotations

import argparse
from collections import Counter
import json
import importlib.metadata
import random
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from scipy.special import logit
from sklearn.preprocessing import OrdinalEncoder

from cf_ruleshift.config import load_config
from cf_ruleshift.data import default_categorical_columns
from cf_ruleshift.pipelines.common import write_json
from cf_ruleshift.teachers.tabpfn import TabPFNTeacher

from .contracts import file_sha256
from .evaluation import evaluate_probabilities
from .prepare import ROOT, prepare_dataset
from .sources import ensure_source


class OrdinalInputs:
    """Native SPEX players are original features; fit category mapping on train."""

    def fit(self, frame, dataset, categorical_columns="auto"):
        self.columns = list(frame.columns)
        self.categories = (default_categorical_columns(dataset, frame) if categorical_columns == "auto"
                           else list(categorical_columns))
        if not set(self.categories).issubset(frame.columns):
            raise ValueError("Configured categorical feature is missing")
        self.encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
        if self.categories:
            self.encoder.fit(frame[self.categories].astype(object).where(frame[self.categories].notna(), np.nan))
        return self

    def transform(self, frame):
        result = frame[self.columns].copy()
        if self.categories:
            encoded = self.encoder.transform(frame[self.categories].astype(object).where(frame[self.categories].notna(), np.nan))
            for position, name in enumerate(self.categories):
                result[name] = encoded[:, position]
        return result.apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)

    def masking_baseline(self, matrix):
        result = np.zeros(matrix.shape[1])
        for column, name in enumerate(self.columns):
            finite = matrix[np.isfinite(matrix[:, column]), column]
            if finite.size:
                result[column] = pd.Series(finite).mode().iloc[0] if name in self.categories else np.mean(finite)
        return result


class CategoricalTeacher(TabPFNTeacher):
    def _build_model(self):
        return super()._build_model().set_params(categorical_features_indices=self.categorical_indices)


def masking_value(teacher, point, baseline, masks):
    masks = np.atleast_2d(masks).astype(bool)
    if masks.shape[1] != len(point):
        raise ValueError("Wrong SPEX mask dimension")
    queries = np.where(masks, point, baseline)
    probabilities = teacher.predict_proba(queries)[:, 1]
    return logit(np.clip(probabilities, 1e-10, 1 - 1e-10))


def top_local(interactions, settings):
    eligible = [(tuple(int(i) for i in key), float(value)) for key, value in interactions.items()
                if settings["min_interaction_order"] <= len(key) <= settings["max_interaction_order"]]
    return [key for key, _ in sorted(eligible, key=lambda item: -abs(item[1]))[:settings["local_top_k"]]]


def atomic_json(path, data):
    pending = path.with_suffix(".next")
    write_json(pending, data)
    pending.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["online_shoppers", "hotel_booking", "ieee_cis"], required=True)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--stop-after-rows", type=int, help="Pilot only; retains the full predefined search target")
    args = parser.parse_args()
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; refusing an accidental CPU run")
    if args.stop_after_rows is not None and args.stop_after_rows < 1:
        parser.error("--stop-after-rows must be positive")
    output = args.output.resolve()
    if (output / "metrics_test_by_calibration.json").exists() and (output / "ebm_control/metrics_test_by_calibration.json").exists():
        raise FileExistsError("Completed result already exists")
    output.mkdir(parents=True, exist_ok=True)
    vendor = ensure_source("interaction_tabdistill")
    sys.path.insert(0, str(vendor))
    import src.spectralexplain as spex
    from interpret.glassbox import ExplainableBoostingClassifier

    settings = load_config(ROOT / "configs/benchmarks/gpu.yaml")["interaction_tabdistill"]
    protocol = load_config(ROOT / "configs/benchmarks/protocol.yaml")
    record, experiment = prepare_dataset(protocol, args.dataset, ROOT.parent,
        output / f"preparation-{time.time_ns()}", bundle=args.bundle)
    excluded = [experiment.target, *experiment.config["data"].get("excluded_columns", [])]
    time_column = experiment.config["data"]["split"].get("time_column")
    if time_column and time_column not in excluded:
        excluded.append(time_column)
    frames = {name: getattr(experiment.splits, name).drop(columns=excluded)
              for name in ("train", "calibration", "test")}
    transform = OrdinalInputs().fit(frames["train"], args.dataset,
                                    experiment.config["data"].get("categorical_columns", "auto"))
    matrices = {key: transform.transform(value) for key, value in frames.items()}
    baseline = transform.masking_baseline(matrices["train"])
    teacher_settings = record["teacher_configuration"]
    teacher = CategoricalTeacher(random_state=experiment.seed, device=args.device,
        model_version=teacher_settings["model_version"], n_estimators=teacher_settings["n_estimators"],
        ignore_pretraining_limits=teacher_settings["ignore_pretraining_limits"],
        max_context_rows=teacher_settings["max_context_rows"], prediction_batch_size=settings["query_batch_size"])
    teacher.categorical_indices = [transform.columns.index(name) for name in transform.categories]
    effective_teacher = {key: teacher_settings[key] for key in
        ("model_version", "n_estimators", "max_context_rows", "ignore_pretraining_limits")}
    effective_teacher.update(device=args.device, random_state=experiment.seed,
                             prediction_batch_size=settings["query_batch_size"],
                             training_mode="single fitted native interaction oracle; no OOF targets consumed")
    lineage = {"dataset": args.dataset, "settings": settings, "device": args.device,
               "input_manifest_sha256": record["portable_manifest_sha256"],
               "implementation_sha256": file_sha256(Path(__file__)),
               "source_revision": load_config(ROOT / "configs/benchmarks/sources.yaml")["sources"]["interaction_tabdistill"]["commit"],
               "teacher_configuration": effective_teacher,
               "reference_teacher_configuration": teacher_settings,
               "package_versions": {name: importlib.metadata.version(name) for name in
                    ("numpy", "pandas", "scikit-learn", "torch", "tabpfn", "sparse-transform", "galois", "numba", "interpret-core")}}
    checkpoint = output / "search_state.json"
    counts, completed = Counter(), 0
    row_times = []
    if checkpoint.exists():
        previous = json.loads(checkpoint.read_text())
        if previous["lineage"] != lineage:
            raise ValueError("Interaction checkpoint does not match code, inputs or configuration")
        counts.update({tuple(item["features"]): item["count"] for item in previous["counts"]})
        completed, row_times = previous["completed_rows"], previous["row_times"]
    write_json(output / "metadata.json", {**lineage, "status": "interaction_search_in_progress",
        "adaptation": "Native SPEX/FBII + CBA-free EBM, matched Fast generation/ensemble/context; native ordinal inputs",
        "training_rows": len(matrices["train"]), "explained_rows_target": min(settings["explained_rows"], len(matrices["train"]))})
    started = time.perf_counter()
    target_rows = min(settings["explained_rows"], len(matrices["train"]))
    if completed < target_rows:
        teacher.fit(matrices["train"], experiment.labels["train"])
    teacher_seconds = time.perf_counter() - started
    dimension = matrices["train"].shape[1]
    _, minimum = spex.sampling_strategy(lambda masks: [0] * len(masks), 3, 12, dimension,
                                        sample_save_dir=None, t=settings["recovery_max_order"])
    budget = max(settings["sample_budget"], int(minimum[3]))
    newly_completed = 0
    for row in range(completed, target_rows):
        started = time.perf_counter()
        seed = int(np.random.SeedSequence([experiment.seed, list(protocol["datasets"]).index(args.dataset), row]).generate_state(1)[0])
        np.random.seed(seed)
        random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        point = matrices["train"][row]
        explainer = spex.Explainer(lambda masks: masking_value(teacher, point, baseline, masks),
            features=range(dimension), sample_budget=budget, max_order=settings["recovery_max_order"])
        # A constant recovered function has no feature interactions; do not
        # invent random terms or change thresholds to obtain a nonempty result.
        recovered = explainer.interactions(index=settings["index"]).interactions if explainer.fourier_transform else {}
        counts.update(top_local(recovered, settings))
        row_times.append(time.perf_counter() - started)
        completed = row + 1
        atomic_json(checkpoint, {"lineage": lineage, "completed_rows": completed, "row_times": row_times,
            "sample_budget_effective": budget, "counts": [{"features": list(key), "count": value} for key, value in counts.items()]})
        print(json.dumps({"explained_rows": completed, "target_rows": target_rows, "seconds": row_times[-1]}), flush=True)
        newly_completed += 1
        if args.stop_after_rows is not None and newly_completed >= args.stop_after_rows and completed < target_rows:
            write_json(output / "metadata.json", {**lineage, "status": "pilot_complete_partial_interaction_search",
                       "explained_rows": completed, "explained_rows_target": target_rows})
            return
    chosen = [key for key, _ in sorted(counts.items(), key=lambda item: -item[1])[:settings["selected_interactions"]]]
    write_json(output / "selected_interactions.json", {"features": transform.columns,
        "interactions": [list(value) for value in chosen], "explained_train_rows": completed,
        "sample_budget_effective": budget})
    feature_types = ["nominal" if name in transform.categories else "continuous" for name in transform.columns]
    for variant, interactions in (("interaction_tabdistill", chosen), ("ebm_control", len(chosen))):
        directory = output if variant == "interaction_tabdistill" else output / "ebm_control"
        directory.mkdir(exist_ok=True)
        student = ExplainableBoostingClassifier(random_state=experiment.seed, feature_types=feature_types,
                                                interactions=interactions, **settings["ebm"])
        started = time.perf_counter()
        student.fit(matrices["train"], experiment.labels["train"])
        probabilities = {key: student.predict_proba(matrices[key])[:, 1] for key in ("calibration", "test")}
        metrics, predictions, calibrators = evaluate_probabilities(probabilities["calibration"], experiment.labels["calibration"],
            probabilities["test"], experiment.labels["test"], experiment.splits.test.index.tolist())
        predictions.to_csv(directory / "predictions_test.csv", index=False)
        bundle = {"transform": transform, "student": student, "calibrators": calibrators, "calibration_input": "clipped_logit"}
        joblib.dump(bundle, directory / "model.joblib")
        restored = joblib.load(directory / "model.joblib")
        np.testing.assert_array_equal(restored["student"].predict_proba(restored["transform"].transform(frames["test"]))[:, 1], probabilities["test"])
        write_json(directory / "metrics_test_by_calibration.json", metrics)
        write_json(directory / "metadata.json", {**lineage, "status": "complete", "variant": variant,
            "training_rows": len(matrices["train"]), "full_test_rows": len(matrices["test"]),
            "original_feature_names": transform.columns, "native_ebm_internal_validation_within_train": True})
        write_json(directory / "complexity.json", {"terms": len(student.term_features_),
            "interaction_terms": sum(len(term) > 1 for term in student.term_features_),
            "bundle_size_bytes": (directory / "model.joblib").stat().st_size})
        write_json(directory / "timing.json", {"student_fit_and_evaluation_seconds": time.perf_counter() - started,
            "teacher_fit_seconds": teacher_seconds if variant == "interaction_tabdistill" else 0,
            "interaction_search_seconds": sum(row_times) if variant == "interaction_tabdistill" else 0})
        print(json.dumps({"variant": variant, "metrics": metrics}), flush=True)


if __name__ == "__main__":
    main()
