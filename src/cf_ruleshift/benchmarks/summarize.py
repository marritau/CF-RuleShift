from __future__ import annotations

import argparse
import importlib.metadata
from pathlib import Path

import numpy as np
import pandas as pd
import joblib

from cf_ruleshift.evaluation import classification_metrics
from cf_ruleshift.data import load_configured_dataset
from cf_ruleshift.pipelines.common import write_json

from .contracts import aligned_predictions, file_sha256, read_json, validate_splits
from .prepare import reference_runs
from .run import postprocess

NEW_MODELS = {
    "tabpfn_cached": "TabPFN V3.5 Fast",
    "logistic_regression": "Logistic Regression",
    "extratrees": "ExtraTrees",
    "xgboost": "XGBoost",
    "compact_tree": "Compact tree (depth 3)",
    "rulefit": "RuleFit (native, fixed alpha)",
}
DATASETS = {"online_shoppers": "Online Shoppers", "hotel_booking": "Hotel Booking", "ieee_cis": "IEEE-CIS, 30k"}


def audited_metrics(directory: Path, splits: dict, indices, labels) -> dict:
    if (directory / "split_indices.json").exists():
        validate_splits(splits, read_json(directory / "split_indices.json"))
    metrics = read_json(directory / "metrics_test_by_calibration.json")
    for method in ("identity", "platt", "isotonic"):
        probability = aligned_predictions(directory / "predictions_test.csv", indices, labels,
                                          f"probability_{method}")
        recalculated = classification_metrics(np.asarray(labels), probability)
        for key, value in recalculated.items():
            if not np.isclose(value, metrics[method][key], atol=1e-10, rtol=0):
                raise ValueError(f"Saved metrics differ from predictions: {directory}/{method}/{key}")
    return metrics


def summarize(root: Path, workspace: Path, report: Path):
    lines = ["# Внешние ориентиры: фиксированный предварительный срез", "",
             "Срез 2026-12-09; seed 42. Все строки относятся к тем же данным и четырём",
             "внешним разбиениям, что Label-only и три transfer-метода. Дополнительного",
             "сокращения нет: 12 205 / 119 390 / 30 000 строк. Параметры внешних моделей",
             "заданы заранее без поиска; это не сравнение с настроенными оптимальными baselines.", "",
             "Identity — исходные вероятности. Platt и isotonic обучены на D_calibration",
             "и публикуются параллельно. AUROC/AP ниже относятся к identity; все метрики",
             "для каждой калибровки сохранены в артефактах. Внешние студенты из остальных",
             "статей Table 1 ещё не входят в этот срез.", ""]
    audit = {}
    for dataset, title in DATASETS.items():
        preparation = root / dataset / "preparation"
        preflight = read_json(preparation / "preflight.json")
        splits = read_json(preparation / "split_indices.json")
        runs = reference_runs(workspace, dataset)
        teacher = pd.read_csv(runs["probability"] / "teacher_predictions_test.csv", float_precision="round_trip")
        indices = teacher.row_index.to_numpy()
        labels = teacher.y_true.to_numpy()
        if splits["test"] != indices.tolist():
            raise ValueError("Reference teacher and test manifest differ")
        # Actual held-out observations, not synthetic fixtures. No refitting.
        frame = load_configured_dataset(preflight["resolved_config"]["data"])
        data_config = preflight["resolved_config"]["data"]
        excluded = [data_config["target"], *data_config.get("excluded_columns", [])]
        time_column = data_config["split"].get("time_column")
        if time_column and time_column not in excluded:
            excluded.append(time_column)
        audit_rows = indices[:min(32, len(indices))]
        raw = frame.loc[audit_rows].drop(columns=excluded)
        entries = []
        for name, title_name in NEW_MODELS.items():
            directory = root / dataset / name
            if read_json(directory / "run_status.json")["status"] != "complete":
                raise ValueError(f"Incomplete result: {directory}")
            metadata = read_json(directory / "run_metadata.json")
            if metadata["protocol_version"] != preflight["protocol_version"] or metadata["rows"] != preflight["rows"]:
                raise ValueError("Run metadata differs from preparation")
            if metadata["preparation_sha256"] != file_sha256(preparation / "preflight.json"):
                raise ValueError("Preparation record changed after run")
            if name != "tabpfn_cached":
                bundle = joblib.load(directory / "model.joblib")
                native = bundle["reference"].predict_probability(bundle["preprocessor"].transform(raw))
                reconstructed = postprocess(native, bundle["calibrators"])
                saved = pd.read_csv(directory / "predictions_test.csv", float_precision="round_trip").iloc[:len(audit_rows)]
                for calibration, values in reconstructed.items():
                    np.testing.assert_allclose(values, saved[f"probability_{calibration}"],
                                               atol=1e-10, rtol=0)
            else:
                saved = pd.read_csv(directory / "predictions_test.csv", float_precision="round_trip")
                # Legacy teacher reader used pandas' default float parser.
                # Allow parser-level roundoff, never row/label discrepancies.
                np.testing.assert_allclose(saved.probability_identity.to_numpy(),
                                           teacher.teacher_probability.to_numpy(), atol=1e-15, rtol=0)
            entries.append((title_name, directory, audited_metrics(directory, splits, indices, labels)))
        references = {
            "Label-only": runs["label_only"], "Probability Transfer": runs["probability"],
            "Ranking, no teacher": runs["ranking"] / "no_teacher",
            "Teacher-guided Ranking": runs["ranking"] / "teacher_guided",
            "Structural matched": runs["structural"] / "capacity_matched_control",
            "Structural expanded": runs["structural"],
        }
        for name, directory in references.items():
            entries.append((name, directory, audited_metrics(directory, splits, indices, labels)))
        lines += [f"## {title}", "",
                  "| Метод | AUROC | AP | Raw LL | Raw Brier | Platt LL | Platt Brier | Isotonic LL | Isotonic Brier |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for name, directory, metrics in entries:
            values = [metrics["identity"]["auroc"], metrics["identity"]["average_precision"]]
            for calibration in ("identity", "platt", "isotonic"):
                values.extend([metrics[calibration]["log_loss"], metrics[calibration]["brier_score"]])
            lines.append("| " + name + " | " + " | ".join(f"{value:.4f}" for value in values) + " |")
        lines += ["", "### Стоимость новых внешних моделей", "",
                  "| Метод | Fit, s | Bundle, KB | Median inference, ms/1000 | Rules / leaves | Linear terms |",
                  "|---|---:|---:|---:|---:|---:|"]
        for name, title_name in NEW_MODELS.items():
            directory = root / dataset / name
            timing = read_json(directory / "timing.json")
            complexity = read_json(directory / "complexity.json")

            def number(value, scale=1):
                return "—" if value is None else f"{value / scale:.2f}"

            lines.append("| " + " | ".join([
                title_name, number(timing["model_fit_seconds"]),
                number(complexity["bundle_size_bytes"], 1024),
                number(timing["median_ms_per_1000_rows"]),
                str(complexity.get("active_rules") if complexity.get("active_rules") is not None
                    else complexity.get("leaf_rules", "—")),
                str(complexity.get("active_linear_terms", "—")),
            ]) + " |")
        lines += [""]
        audit[dataset] = {
            "rows": preflight["rows"], "test_predictions_and_metrics_recomputed": True,
            "new_models_reloaded_and_checked_on_real_test_rows": len(audit_rows),
            "sources": {str(directory): file_sha256(directory / "predictions_test.csv")
                        for _, directory, _ in entries},
        }
    lines += ["## Ограничения интерпретации", "",
              "- Одиночный seed и одно внешнее разбиение; статистическая устойчивость ещё не оценена.",
              "- Чистый TabPFN оценён из проверенного кэша с теми же context caps: 1000 / 5000 / 5000.",
              "  Новое обучение FM не выполнялось. Время её standalone inference и размер deployment",
              "  не восстанавливаются из CSV и поэтому не указаны.",
              "- RuleFit сохраняет линейные члены и native predict_proba из закреплённой версии imodels.",
              "  При alpha=0.01 max_rules не применяется; фактическая сложность показана отдельно.",
              "- Native RuleFit predict_proba использует собственное преобразование выходов библиотеки;",
              "  оно не заменено нашей sigmoid. Калиброванные варианты опубликованы отдельно.",
              "- Стоимость новых моделей измерена на CPU, один поток, batch 1000, один warmup и пять повторов.",
              "  Включены preprocessing, native prediction и все три калибровки. Старые одиночные timings",
              "  CF-RuleShift не смешиваются с этим повторным benchmark.",
              "- Совпадение данных, индексов, меток и preprocessing проверено. Исторические raw-file hashes",
              "  в старых прогонах отсутствовали; текущие raw hashes сохранены для последующих запусков.", ""]
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text("\n".join(lines), encoding="utf-8")
    write_json(root / "result_audit.json", audit)
    write_json(root / "execution_environment.json", {
        "packages": {distribution.metadata["Name"]: distribution.version
                     for distribution in importlib.metadata.distributions()
                     if distribution.metadata["Name"]},
        "local_dependency_sources": {
            str(path.relative_to(root.parent / "dependencies")): read_json(path)
            for path in (root.parent / "dependencies").glob("*.dist-info/direct_url.json")
        },
    })


def main():
    parser = argparse.ArgumentParser(description="Verify saved predictions and summarize external references")
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    summarize(args.root.resolve(), args.workspace.resolve(), args.report.resolve())
    print(f"Verified all results; report: {args.report}")


if __name__ == "__main__":
    main()
