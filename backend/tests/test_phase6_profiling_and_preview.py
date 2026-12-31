import asyncio
import io
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi import HTTPException

sys.path.insert(0, str(Path(__file__).parents[1]))

from routers import tabular
from schemas.tabular_schemas import AuditResponse, FixOperation, FixPreviewRequest
from services.fix_preview_service import preview_fixes
from services.profiling_service import compute_dataset_profile
from services.scorer import compute_health_score
from services.tabular_service import compute_tabular_audit
from storage import get_file_bytes, store_file_bytes


def test_dataset_profile_covers_numeric_text_datetime_and_empty_columns():
    df = pd.DataFrame(
        {
            "amount": [0.0, -5.0, 10.0, np.inf, np.nan],
            "note": ["  hi ", "", "hello world", "a" * 200, None],
            "created": pd.to_datetime(
                ["2025-01-01", "2025-01-02", "2025-01-03", None, "2025-01-05"]
            ),
            "empty": [None, None, None, None, None],
        }
    )
    original = df.copy(deep=True)

    profile = compute_dataset_profile(df)
    json.dumps(profile)  # must be strictly JSON-serializable (no NaN/inf)
    pd.testing.assert_frame_equal(df, original)

    by_col = {item["column"]: item for item in profile["columns"]}
    assert profile["row_count"] == 5
    assert profile["column_count"] == 4

    amount = by_col["amount"]
    assert amount["missing_count"] == 1
    assert amount["numeric"]["min"] == -5.0
    assert amount["numeric"]["max"] == 10.0
    assert amount["numeric"]["zero_count"] == 1
    assert amount["numeric"]["negative_count"] == 1
    assert amount["numeric"]["non_finite_count"] == 1

    note = by_col["note"]
    assert note["text"]["blank_count"] == 1
    assert note["text"]["min_length"] == 5
    assert note["text"]["max_length"] == 200
    assert len(note["top_values"][0]["value"]) <= 121

    created = by_col["created"]
    assert created["datetime"]["min_date"].startswith("2025-01-01")
    assert created["datetime"]["max_date"].startswith("2025-01-05")
    assert created["datetime"]["parse_failure_count"] == 0

    empty = by_col["empty"]
    assert empty["missing_pct"] == 100.0
    assert empty["distinct_count"] == 0
    assert empty["top_values"] == []


def test_dataset_profile_handles_zero_row_dataframe():
    df = pd.DataFrame({"a": pd.Series(dtype=float), "b": pd.Series(dtype=str)})
    profile = compute_dataset_profile(df)
    assert profile["row_count"] == 0
    assert profile["column_count"] == 2
    assert profile["columns"][0]["missing_pct"] == 0.0


def test_preview_fixes_never_mutates_input_and_reports_before_after():
    df = pd.DataFrame(
        {
            "id": [1, 2, 3, 4],
            "review": ["  great  ", "great", "   ", "bad"],
            "age": [20, 20, np.nan, 40],
            "mostly_empty": [None, None, None, "x"],
            "label": ["pos", "pos", "neg", "neg"],
        }
    )
    original = df.copy(deep=True)

    result = preview_fixes(
        df,
        [
            {"operation": "trim_whitespace", "empty_to_null": True},
            {"operation": "drop_duplicates"},
            {"operation": "drop_columns", "missing_threshold_pct": 50},
            {"operation": "fill_missing", "strategy": "median", "columns": ["age"]},
        ],
        label_column="label",
    )

    pd.testing.assert_frame_equal(df, original)
    assert result["original_modified"] is False
    assert result["before"]["row_count"] == 4
    assert result["after"]["row_count"] == 3
    assert result["before"]["duplicate_count"] == 0  # whitespace differed before trim
    assert result["rows_removed_total"] == 1
    assert result["after"]["duplicate_count"] == 0
    assert result["columns_removed_total"] == 1
    assert "mostly_empty" not in result["preview_columns"]
    assert result["after"]["missing_values"]["age"] == 0.0
    assert result["after"]["imbalance_ratio"] == 2.0


def test_preview_fixes_supports_constant_mode_and_drop_missing_rows():
    df = pd.DataFrame(
        {
            "cat": ["a", "a", "b", None],
            "note": ["ok", None, "ok", "ok"],
            "label": [0, 0, 1, 1],
        }
    )

    filled_mode = preview_fixes(
        df,
        [{"operation": "fill_missing", "strategy": "mode", "columns": ["cat"]}],
        label_column="label",
    )
    assert filled_mode["after"]["missing_values"]["cat"] == 0.0

    filled_const = preview_fixes(
        df,
        [{"operation": "fill_missing", "strategy": "constant", "columns": ["note"], "value": "missing"}],
    )
    assert filled_const["after"]["missing_values"]["note"] == 0.0

    dropped = preview_fixes(
        df,
        [{"operation": "drop_missing_rows"}],
        label_column="label",
    )
    assert dropped["rows_removed_total"] == 2
    assert dropped["after"]["row_count"] == 2


@pytest.mark.parametrize(
    "bad_op",
    [
        {"operation": "unknown_op"},
        {"operation": "fill_missing", "strategy": "median", "columns": ["label"]},
        {"operation": "fill_missing", "strategy": "constant", "columns": ["note"]},
        {"operation": "drop_columns", "columns": ["label"]},
        {"operation": "drop_columns", "columns": ["missing_col"]},
        {"operation": "drop_columns", "missing_threshold_pct": 120},
    ],
)
def test_preview_fixes_rejects_invalid_operations(bad_op):
    df = pd.DataFrame({"note": ["a", "b"], "age": [1, 2], "label": ["x", "y"]})
    with pytest.raises(ValueError):
        preview_fixes(df, [bad_op], label_column="label")


def test_preview_and_export_routes_leave_stored_bytes_untouched():
    csv_bytes = (
        b"id,review,age,label\n"
        b"1,  great  ,20,pos\n"
        b"2,great,20,pos\n"
        b"3,bad,,neg\n"
    )
    file_id = store_file_bytes(csv_bytes)
    operations = [
        FixOperation(operation="trim_whitespace", empty_to_null=True),
        FixOperation(operation="drop_duplicates"),
        FixOperation(operation="fill_missing", strategy="median", columns=["age"]),
    ]

    preview_response = asyncio.run(
        tabular.preview_dataset_fixes(
            FixPreviewRequest(file_id=file_id, label_column="label", operations=operations)
        )
    )
    assert preview_response.original_modified is False
    assert preview_response.after.row_count == 2
    assert preview_response.after.duplicate_count == 0
    assert get_file_bytes(file_id) == csv_bytes

    export_response = asyncio.run(
        tabular.export_cleaned_preview(
            FixPreviewRequest(file_id=file_id, label_column="label", operations=operations)
        )
    )
    assert "attachment" in export_response.headers["content-disposition"]
    exported_df = pd.read_csv(io.BytesIO(export_response.body))
    assert len(exported_df) == 2
    assert exported_df["age"].isna().sum() == 0
    assert get_file_bytes(file_id) == csv_bytes


def test_preview_route_returns_404_and_400_properly():
    with pytest.raises(HTTPException) as not_found:
        asyncio.run(
            tabular.preview_dataset_fixes(
                FixPreviewRequest(
                    file_id="does-not-exist",
                    operations=[FixOperation(operation="drop_duplicates")],
                )
            )
        )
    assert not_found.value.status_code == 404

    file_id = store_file_bytes(b"a,label\n1,x\n2,y\n")
    with pytest.raises(HTTPException) as bad_req:
        asyncio.run(
            tabular.preview_dataset_fixes(
                FixPreviewRequest(
                    file_id=file_id,
                    label_column="label",
                    operations=[FixOperation(operation="drop_columns", columns=["label"])],
                )
            )
        )
    assert bad_req.value.status_code == 400


def test_tabular_audit_includes_profile_without_changing_health_score():
    df = pd.DataFrame(
        {
            "age": [10, 20, 30, 40],
            "label": ["a", "b", "a", "b"],
        }
    )
    report = compute_tabular_audit("file-id", df, "label")
    validated = AuditResponse(**report)
    assert validated.profile is not None
    assert validated.profile.row_count == 4

    without_profile = {k: v for k, v in report.items() if k != "profile"}
    assert compute_health_score(report, None) == compute_health_score(without_profile, None)
