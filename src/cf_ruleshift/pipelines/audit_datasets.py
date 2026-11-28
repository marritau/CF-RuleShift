from __future__ import annotations

import argparse
from pathlib import Path

from cf_ruleshift.data.dataset_audit import (
    SPECS,
    audit_dataset,
    download_ieee_cis,
    download_public_dataset,
    write_report,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit datasets for the CF-RuleShift protocol")
    parser.add_argument("datasets", nargs="+", choices=sorted(SPECS))
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--raw-dir", default="data/raw")
    parser.add_argument("--output-dir", default="outputs/dataset_audit")
    parser.add_argument(
        "--max-rows",
        type=int,
        default=None,
        help="Optional exploratory row limit. Omit it for the final full-data audit.",
    )
    arguments = parser.parse_args()

    for dataset in arguments.datasets:
        if arguments.download:
            if dataset == "ieee_cis":
                download_ieee_cis(arguments.raw_dir)
            else:
                download_public_dataset(dataset, arguments.raw_dir)
        report = audit_dataset(dataset, arguments.raw_dir, arguments.max_rows)
        json_path, markdown_path = write_report(report, Path(arguments.output_dir))
        print(f"{dataset}: {json_path} | {markdown_path}")


if __name__ == "__main__":
    main()
