import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parents[1]))

from services.tabular_service import compute_tabular_audit
from services.validation_service import detect_outliers, validate_schema
from schemas.tabular_schemas import AuditRequest, AuditResponse
from services.scorer import compute_health_score


def test_confirmed_schema_rules_report_type_range_allowed_and_required_errors():
    frame = pd.DataFrame(
        {
            "age": [5, 20, "bad"],
            "tier": ["gold", "silver", "bronze"],
        }
    )
    rules = {
        "age": {
            "data_type": "integer",
            "minimum": 0,
            "maximum": 18,
        },
        "tier": {"allowed_values": ["gold", "silver"]},
        "customer_id": {"required": True},
    }

    report = validate_schema(frame, rules)

    assert report["confirmed_rule_count"] == 3
    assert report["error_count"] == 4
    assert {
        (error["column"], error["rule"], error["row_index"])
        for error in report["errors"]
    } == {
        ("age", "maximum", 1),
        ("age", "data_type", 2),
        ("tier", "allowed_values", 2),
        ("customer_id", "required", None),
    }
    assert all(
        suggestion["source"] == "inferred_from_uploaded_file"
        for suggestion in report["suggestions"]
    )


def test_inferred_schema_patterns_are_suggestions_not_errors():
    frame = pd.DataFrame(
        {
            "age": [18, 19, 20, 21],
            "status": ["new", "active", "active", "new"],
        }
    )

    report = validate_schema(frame)
    suggestions = {item["column"]: item for item in report["suggestions"]}

    assert report["confirmed_rule_count"] == 0
    assert report["errors"] == []
    assert report["error_count"] == 0
    assert suggestions["age"]["data_type"] == "integer"
    assert suggestions["age"]["minimum"] == 18
    assert suggestions["age"]["maximum"] == 21
    assert suggestions["status"]["data_type"] == "category"
    assert suggestions["status"]["allowed_values"] == ["new", "active"]


def test_outlier_detection_flags_planted_values_and_has_no_clean_false_alarms():
    clean = pd.DataFrame(
        {
            "amount": [100 + index % 5 for index in range(40)],
            "review": [
                f"Customer feedback item {index:03d} has an ordinary length."
                for index in range(40)
            ],
        }
    )
    original = clean.copy(deep=True)

    clean_report = detect_outliers(clean)
    planted = pd.concat(
        [
            clean,
            pd.DataFrame(
                {
                    "amount": [10_000, "bad numeric value"],
                    "review": [
                        "unusually long " * 80,
                        "Customer feedback item 040 has an ordinary length.",
                    ],
                }
            ),
        ],
        ignore_index=True,
    )
    planted_report = detect_outliers(planted)

    assert clean_report["numeric"]["count"] == 0
    assert clean_report["text"]["count"] == 0
    assert planted_report["numeric"]["count"] == 1
    assert planted_report["text"]["count"] == 1
    assert planted_report["numeric"]["examples"][0]["row_index"] == 40
    assert planted_report["text"]["examples"][0]["row_index"] == 40
    pd.testing.assert_frame_equal(clean, original)


def test_tabular_audit_includes_separate_schema_and_outlier_results():
    frame = pd.DataFrame(
        {
            "amount": [10, 11, 12, 13, 14, 15, 16, 17, 1000],
            "label": ["a", "b", "a", "b", "a", "b", "a", "b", "a"],
        }
    )

    request = AuditRequest(
        file_id="file-id",
        label_column="label",
        schema_rules={"amount": {"minimum": 0, "maximum": 100}},
    )
    report = compute_tabular_audit(
        "file-id",
        frame,
        request.label_column,
        request.schema_rules,
    )
    response = AuditResponse(**report)

    assert response.schema_validation.error_count == 1
    assert response.outliers.numeric.count == 1
    assert response.outliers.text.count == 0
    assert response.duplicate_rows.count == 0

    original_metrics = {
        key: value
        for key, value in report.items()
        if key not in {"schema_validation", "outliers"}
    }
    assert compute_health_score(report, None) == compute_health_score(
        original_metrics,
        None,
    )


def test_missing_non_required_schema_rule_column_emits_warning():
    frame = pd.DataFrame({"age": [25, 30], "label": ["a", "b"]})
    rules = {
        "agee": {"data_type": "integer", "minimum": 0, "maximum": 120},
        "customer_id": {"required": True},
    }

    report = validate_schema(frame, rules)

    assert report["confirmed_rule_count"] == 2
    assert report["error_count"] == 1
    assert report["errors"][0]["column"] == "customer_id"
    assert report["errors"][0]["rule"] == "required"
    assert report["warning_count"] == 1
    assert report["warnings"][0]["column"] == "agee"
    assert report["warnings"][0]["rule"] == "column_not_found"
    assert "not found" in report["warnings"][0]["message"].lower()

    audit_report = compute_tabular_audit("file-id", frame, "label", rules)
    response = AuditResponse(**audit_report)
    assert response.schema_validation.warning_count == 1
    assert response.schema_validation.warnings[0].column == "agee"
