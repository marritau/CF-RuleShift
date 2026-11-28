import pandas as pd

from cf_ruleshift.data.dataset_audit import DatasetSpec, audit_frame, write_report


def test_audit_connects_data_properties_to_pipeline_decisions(tmp_path):
    frame = pd.DataFrame(
        {
            "id": [1, 2, 3, 4, 5],
            "status_after_outcome": ["done"] * 5,
            "category": ["a", "b", "a", "b", "a"],
            "target": [0, 0, 0, 0, 1],
        }
    )
    spec = DatasetSpec(
        name="Synthetic audit",
        target="target",
        local_files=("unused.csv",),
        recommended_split="Group split by id.",
        primary_metric="AUPRC.",
        known_leakage_columns=("status_after_outcome",),
        identifier_columns=("id",),
        teacher_note="Teacher feasibility must be tested.",
        baseline_note="Adapt the baseline after grouping.",
        duplicate_note="Keep repeated events grouped.",
    )
    report = audit_frame(frame, spec)
    assert report["positive_rate"] == 0.2
    assert report["known_leakage_columns_present"] == ["status_after_outcome"]
    assert report["configured_identifier_columns_present"] == ["id"]
    assert report["recommended_split"] == "Group split by id."
    assert report["baseline_adaptation"] == "Adapt the baseline after grouping."
    json_path, markdown_path = write_report(report, tmp_path)
    assert json_path.exists()
    assert "Pipeline decision" in markdown_path.read_text(encoding="utf-8")
