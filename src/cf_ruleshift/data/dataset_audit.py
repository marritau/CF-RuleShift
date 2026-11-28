from __future__ import annotations

import json
import re
import subprocess
import sys
import urllib.request
import zipfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    target: str
    local_files: tuple[str, ...]
    recommended_split: str
    primary_metric: str
    known_leakage_columns: tuple[str, ...] = ()
    time_columns: tuple[str, ...] = ()
    identifier_columns: tuple[str, ...] = ()
    teacher_note: str = ""
    baseline_note: str = ""
    duplicate_note: str = ""


SPECS = {
    "online_shoppers": DatasetSpec(
        name="Online Shoppers Purchasing Intention",
        target="Revenue",
        local_files=("online_shoppers.csv",),
        recommended_split=(
            "Stratified random split is the current working protocol. A temporal "
            "alternative cannot be reconstructed reliably because the dataset does "
            "not contain a complete timestamp."
        ),
        primary_metric="AUPRC; report AUROC, log loss and Brier score as secondary metrics.",
        time_columns=("Month",),
        teacher_note=(
            "The dataset is small enough for an initial in-context teacher experiment. "
            "Teacher-specific preprocessing must be fitted without the held-out fold."
        ),
        baseline_note=(
            "The implemented sparse-rule baseline can be used after duplicate handling "
            "is fixed in the protocol."
        ),
        duplicate_note=(
            "Exact duplicate session summaries are currently removed before splitting; "
            "retain a sensitivity check because no session identifier is available."
        ),
    ),
    "hotel_booking": DatasetSpec(
        name="Hotel Booking Demand",
        target="is_canceled",
        local_files=("hotel_bookings.csv",),
        recommended_split=(
            "Use a chronological split based on arrival date. A random split can mix "
            "earlier and later booking periods and overstate deployment performance."
        ),
        primary_metric="AUPRC and AUROC; also report probability calibration.",
        known_leakage_columns=("reservation_status", "reservation_status_date"),
        time_columns=(
            "arrival_date_year",
            "arrival_date_month",
            "arrival_date_week_number",
            "arrival_date_day_of_month",
            "reservation_status_date",
        ),
        identifier_columns=("agent", "company"),
        teacher_note=(
            "The full dataset is substantially larger than Online Shoppers. Confirm "
            "the selected teacher's context-size and compute limits; if necessary, "
            "define a reproducible training subsample rather than silently truncating."
        ),
        baseline_note=(
            "Reconstruct arrival dates, remove post-outcome fields, and use a chronological "
            "split before adapting the baseline. High-cardinality categories need an "
            "explicit encoding policy."
        ),
        duplicate_note=(
            "Do not automatically remove identical rows: the public data contain no booking "
            "identifier, so identical records may represent distinct bookings. Compare a "
            "retained-row protocol with a deduplicated sensitivity analysis."
        ),
    ),
    "ieee_cis": DatasetSpec(
        name="IEEE-CIS Fraud Detection",
        target="isFraud",
        local_files=("train_transaction.csv", "train_identity.csv"),
        recommended_split=(
            "Use a chronological split based on TransactionDT. Random stratification "
            "would leak future distributional information into training."
        ),
        primary_metric="AUPRC because fraud is rare; report AUROC and calibration secondarily.",
        time_columns=("TransactionDT",),
        identifier_columns=("TransactionID",),
        teacher_note=(
            "The dataset is large, high-dimensional and heavily incomplete. Full-data "
            "TabPFN feasibility must be measured before the teacher protocol is fixed; "
            "a controlled subsample or a different tabular foundation model may be needed."
        ),
        baseline_note=(
            "The current baseline cannot be applied unchanged: its dense XGBoost input would "
            "be memory-intensive at this scale. Use a memory-safe representation or define a "
            "controlled common subsample for every compared method."
        ),
        duplicate_note="No exact duplicate rows were detected in the joined training data.",
    ),
}


def _normalise_binary_target(series: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(series) or pd.api.types.is_numeric_dtype(series):
        numeric = pd.to_numeric(series, errors="coerce")
        values = set(numeric.dropna().unique())
        if not values.issubset({0, 1}):
            raise ValueError(f"Target is not binary: {sorted(values)}")
        return numeric
    lowered = series.astype("string").str.strip().str.lower()
    mapping = {"true": 1, "yes": 1, "y": 1, "1": 1, "false": 0, "no": 0, "n": 0, "0": 0}
    result = lowered.map(mapping)
    if result.isna().any() and series.notna().any():
        unknown = sorted(lowered[result.isna() & series.notna()].dropna().unique())
        raise ValueError(f"Unrecognised target values: {unknown}")
    return result


def load_dataset(
    dataset: str, raw_dir: str | Path = "data/raw", max_rows: int | None = None
) -> pd.DataFrame:
    raw = Path(raw_dir)
    if dataset == "online_shoppers":
        return pd.read_csv(raw / "online_shoppers.csv", nrows=max_rows)
    if dataset == "hotel_booking":
        return pd.read_csv(raw / "hotel_bookings.csv", nrows=max_rows)
    if dataset == "ieee_cis":
        transaction = pd.read_csv(raw / "ieee_cis" / "train_transaction.csv", nrows=max_rows)
        identity_path = raw / "ieee_cis" / "train_identity.csv"
        identity = pd.read_csv(identity_path)
        if max_rows is not None:
            identity = identity[identity["TransactionID"].isin(transaction["TransactionID"])]
        return transaction.merge(identity, on="TransactionID", how="left", validate="one_to_one")
    raise KeyError(f"Unknown dataset: {dataset}")


def audit_frame(frame: pd.DataFrame, spec: DatasetSpec) -> dict[str, Any]:
    if spec.target not in frame:
        raise ValueError(f"Target {spec.target!r} is missing from {spec.name}")
    target = _normalise_binary_target(frame[spec.target])
    features = frame.drop(columns=spec.target)
    unique_counts = features.nunique(dropna=True)
    categorical = features.select_dtypes(include=["object", "string", "category", "bool"]).columns
    missing_fraction = features.isna().mean().sort_values(ascending=False)
    near_identifiers = [
        column
        for column, count in unique_counts.items()
        if len(frame) and count / len(frame) >= 0.98
    ]
    high_cardinality = [
        {"column": column, "unique": int(unique_counts[column])}
        for column in categorical
        if unique_counts[column] > 50
    ]
    duplicate_features = int(features.duplicated().sum())
    duplicate_rows = int(frame.duplicated().sum())
    leakage_present = [column for column in spec.known_leakage_columns if column in frame]
    time_present = [column for column in spec.time_columns if column in frame]
    configured_identifiers = [column for column in spec.identifier_columns if column in frame]

    warnings: list[str] = []
    if leakage_present:
        warnings.append(
            "Exclude known post-outcome/leakage columns before modelling: "
            + ", ".join(leakage_present)
        )
    if target.isna().any():
        warnings.append("The target contains missing values and cannot be used as-is.")
    if target.mean() < 0.1:
        warnings.append("Strong class imbalance makes accuracy unsuitable as the primary metric.")
    if configured_identifiers or near_identifiers:
        warnings.append("Review identifier-like columns before modelling and splitting.")
    if duplicate_features:
        warnings.append(spec.duplicate_note or (
            "Feature-identical observations exist; decide whether they represent repeated "
            "events and whether grouping is required before splitting."
        ))
    if (missing_fraction > 0.5).any():
        warnings.append("Some features exceed 50% missingness; missingness policy must be validated.")

    return {
        "dataset": spec.name,
        "sampled": False,
        "rows": int(len(frame)),
        "features": int(features.shape[1]),
        "target": spec.target,
        "target_missing": int(target.isna().sum()),
        "positive_rate": float(target.mean()),
        "exact_duplicate_rows": duplicate_rows,
        "feature_duplicate_rows": duplicate_features,
        "numeric_features": int(len(features.select_dtypes(include=np.number).columns)),
        "categorical_features": int(len(categorical)),
        "constant_features": sorted(unique_counts[unique_counts <= 1].index.tolist()),
        "high_cardinality_categoricals": high_cardinality,
        "near_unique_columns": sorted(near_identifiers),
        "configured_identifier_columns_present": configured_identifiers,
        "time_columns_present": time_present,
        "known_leakage_columns_present": leakage_present,
        "missing_cells_fraction": float(features.isna().sum().sum() / max(features.size, 1)),
        "features_over_50_percent_missing": missing_fraction[missing_fraction > 0.5]
        .head(30)
        .round(6)
        .to_dict(),
        "top_missing_features": missing_fraction.head(15).round(6).to_dict(),
        "recommended_split": spec.recommended_split,
        "primary_metric": spec.primary_metric,
        "teacher_assessment": spec.teacher_note,
        "baseline_adaptation": spec.baseline_note,
        "duplicate_policy": spec.duplicate_note,
        "pipeline_warnings": warnings,
    }


def audit_dataset(
    dataset: str, raw_dir: str | Path = "data/raw", max_rows: int | None = None
) -> dict[str, Any]:
    frame = load_dataset(dataset, raw_dir, max_rows=max_rows)
    report = audit_frame(frame, SPECS[dataset])
    report["sampled"] = max_rows is not None and len(frame) >= max_rows
    report["max_rows_requested"] = max_rows
    return report


def write_report(report: dict[str, Any], output_dir: str | Path) -> tuple[Path, Path]:
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    slug = next(
        (key for key, spec in SPECS.items() if spec.name == report["dataset"]),
        re.sub(r"[^a-z0-9]+", "_", str(report["dataset"]).lower()).strip("_"),
    )
    json_path = destination / f"{slug}.json"
    markdown_path = destination / f"{slug}.md"
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    warning_lines = report["pipeline_warnings"] or ["No automatic warning was triggered."]
    markdown = [
        f"# {report['dataset']}",
        "",
        f"- Rows analysed: {report['rows']:,}",
        f"- Features: {report['features']}",
        f"- Positive rate: {report['positive_rate']:.4f}",
        f"- Exact duplicate rows: {report['exact_duplicate_rows']:,}",
        f"- Missing-cell fraction: {report['missing_cells_fraction']:.4f}",
        f"- Sampled audit: {report['sampled']}",
        "",
        "## Pipeline decision",
        "",
        f"- Split: {report['recommended_split']}",
        f"- Metrics: {report['primary_metric']}",
        f"- Teacher feasibility: {report['teacher_assessment']}",
        f"- Baseline adaptation: {report['baseline_adaptation']}",
        f"- Duplicate policy: {report['duplicate_policy']}",
        "",
        "## Risks requiring a decision",
        "",
        *[f"- {warning}" for warning in warning_lines],
    ]
    markdown_path.write_text("\n".join(markdown) + "\n", encoding="utf-8")
    return json_path, markdown_path


def download_public_dataset(dataset: str, raw_dir: str | Path = "data/raw") -> Path:
    raw = Path(raw_dir)
    raw.mkdir(parents=True, exist_ok=True)
    if dataset == "online_shoppers":
        destination = raw / "online_shoppers.csv"
        if destination.exists():
            return destination
        archive = raw / "online_shoppers.zip"
        urllib.request.urlretrieve(
            "https://archive.ics.uci.edu/static/public/468/online+shoppers+purchasing+intention+dataset.zip",
            archive,
        )
        with zipfile.ZipFile(archive) as bundle:
            member = next(name for name in bundle.namelist() if name.lower().endswith(".csv"))
            destination.write_bytes(bundle.read(member))
        archive.unlink()
        return destination
    if dataset == "hotel_booking":
        destination = raw / "hotel_bookings.csv"
        if not destination.exists():
            urllib.request.urlretrieve(
                "https://raw.githubusercontent.com/rfordatascience/tidytuesday/master/data/2020/2020-02-11/hotels.csv",
                destination,
            )
        return destination
    raise ValueError("IEEE-CIS requires Kaggle access; use download_ieee_cis instead.")


def download_ieee_cis(raw_dir: str | Path = "data/raw") -> Path:
    destination = Path(raw_dir) / "ieee_cis"
    destination.mkdir(parents=True, exist_ok=True)
    try:
        subprocess.run(
            [
                sys.executable,
                "-m",
                "kaggle",
                "competitions",
                "download",
                "-c",
                "ieee-fraud-detection",
                "-p",
                str(destination),
            ],
            check=True,
        )
    except (FileNotFoundError, subprocess.CalledProcessError) as error:
        raise RuntimeError(
            "Kaggle download failed. Install the analysis extra, accept the IEEE-CIS "
            "competition rules, and configure Kaggle credentials for this account."
        ) from error
    archive = destination / "ieee-fraud-detection.zip"
    if archive.exists():
        with zipfile.ZipFile(archive) as bundle:
            bundle.extractall(destination)
        archive.unlink()
    return destination


def specs_as_dict() -> dict[str, dict[str, Any]]:
    return {key: asdict(value) for key, value in SPECS.items()}
