from __future__ import annotations

import argparse
import io
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml

from cf_ruleshift.data import load_configured_dataset


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Add deployment-oriented complexity metrics to a completed run"
    )
    parser.add_argument("--config", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--split-file", required=True)
    parser.add_argument("--student-key", required=True)
    parser.add_argument("--transformer-key", required=True)
    parser.add_argument("--calibrators-key", required=True)
    args = parser.parse_args()

    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    output_dir = Path(args.output_dir)
    bundle = joblib.load(args.model)
    student = bundle[args.student_key]
    transformer = bundle[args.transformer_key]

    frame = load_configured_dataset(config["data"])
    test_indices = json.loads(Path(args.split_file).read_text(encoding="utf-8"))["test"]
    target = str(config["data"]["target"])
    excluded = list(config["data"].get("excluded_columns", []))
    time_column = config["data"].get("split", {}).get("time_column")
    if time_column and time_column not in excluded:
        excluded.append(time_column)
    raw_test = frame.loc[test_indices].drop(columns=[target, *excluded])
    prepared = bundle["preprocessor"].transform(raw_test)
    rule_matrix = transformer.transform(prepared)
    active_indices = np.asarray(student.active_rule_indices_, dtype=int)
    active_matrix = rule_matrix[:, active_indices]

    active_rules = [transformer.rules[index] for index in active_indices]
    used_features = sorted(
        {condition.feature_name for rule in active_rules for condition in rule.conditions}
    )
    deployment = {
        "preprocessor": bundle["preprocessor"],
        "rule_transformer": transformer,
        "student": student,
        "calibrators": bundle[args.calibrators_key],
    }
    buffer = io.BytesIO()
    joblib.dump(deployment, buffer)

    complexity_path = output_dir / "complexity.json"
    complexity = json.loads(complexity_path.read_text(encoding="utf-8"))
    complexity.update(
        {
            "nonzero_rules_before_top_k": int(student.full_nonzero_count_),
            "unique_features_in_active_rules": len(used_features),
            "active_feature_names": used_features,
            "mean_activated_rules_per_test_object": float(
                np.asarray(active_matrix.getnnz(axis=1)).mean()
            ),
            "deployment_bundle_bytes": len(buffer.getvalue()),
        }
    )
    complexity_path.write_text(
        json.dumps(complexity, indent=2, ensure_ascii=False), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
