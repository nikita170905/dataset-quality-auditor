from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from pandas.api.types import is_bool_dtype

from services.tabular_service import (
    _compute_class_distribution,
    _compute_duplicate_rows,
    _compute_imbalance_ratio,
    _compute_missing_values,
)
from services.validation_service import _is_numeric_candidate, _json_scalar

AFFECTED_SAMPLE_LIMIT = 50
PREVIEW_ROW_LIMIT = 5
MAX_PREVIEW_STRING_LENGTH = 120


def _operation_dict(operation: Any) -> dict[str, Any]:
    if hasattr(operation, "model_dump"):
        return operation.model_dump()
    if isinstance(operation, Mapping):
        return dict(operation)
    raise ValueError("Each fix operation must be an object.")


def _serialize_cell(value: Any) -> Any:
    if value is None or (not isinstance(value, (list, dict)) and pd.isna(value)):
        return None
    scalar = _json_scalar(value)
    if isinstance(scalar, str) and len(scalar) > MAX_PREVIEW_STRING_LENGTH:
        return scalar[:MAX_PREVIEW_STRING_LENGTH] + "…"
    return scalar


def _summarize_frame(df: pd.DataFrame, label_column: str | None) -> dict[str, Any]:
    # Normalize blank strings only on a temporary view for summary parity with tabular_service.
    view = df.replace(r"^\s*$", np.nan, regex=True)
    missing_values = _compute_missing_values(view)
    missing_vals = list(missing_values.values())
    avg_missing_pct = round(sum(missing_vals) / len(missing_vals), 2) if missing_vals else 0.0
    duplicate_info = _compute_duplicate_rows(view)

    class_distribution: dict[str, int] | None = None
    imbalance_ratio: float | None = None
    if label_column and label_column in view.columns:
        class_distribution = _compute_class_distribution(view, label_column)
        imbalance_ratio = _compute_imbalance_ratio(class_distribution)

    return {
        "row_count": int(len(df)),
        "column_count": int(len(df.columns)),
        "duplicate_count": int(duplicate_info["count"]),
        "missing_values": missing_values,
        "avg_missing_pct": avg_missing_pct,
        "class_distribution": class_distribution,
        "imbalance_ratio": imbalance_ratio,
    }


def _validate_columns(df: pd.DataFrame, columns: list[str] | None) -> list[str]:
    if columns is None:
        return list(df.columns)
    missing = [column for column in columns if column not in df.columns]
    if missing:
        raise ValueError(f"Column(s) not found: {', '.join(missing)}")
    return list(columns)


def apply_fix_operations(
    df: pd.DataFrame,
    operations: Sequence[Any],
    label_column: str | None = None,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Apply explicit fix operations to a copy of df and return (cleaned_df, applied_log)."""
    cleaned = df.copy(deep=True)
    applied: list[dict[str, Any]] = []

    for raw_op in operations:
        op = _operation_dict(raw_op)
        kind = op.get("operation")
        columns = op.get("columns")

        if kind == "drop_duplicates":
            dup_view = cleaned.replace(r"^\s*$", np.nan, regex=True)
            duplicate_info = _compute_duplicate_rows(dup_view)
            positions = duplicate_info["indices"]
            if positions:
                keep_mask = np.ones(len(cleaned), dtype=bool)
                keep_mask[positions] = False
                cleaned = cleaned.iloc[keep_mask].reset_index(drop=True)
            applied.append(
                {
                    "operation": kind,
                    "description": f"Dropped {len(positions)} ID-aware duplicate row(s), keeping first occurrence.",
                    "rows_removed": len(positions),
                    "columns_removed": 0,
                    "cells_changed": 0,
                    "affected_rows_sample": positions[:AFFECTED_SAMPLE_LIMIT],
                    "affected_columns": [],
                }
            )
            continue

        if kind == "trim_whitespace":
            target_columns = _validate_columns(cleaned, columns)
            empty_to_null = bool(op.get("empty_to_null", True))
            cells_changed = 0
            affected_columns: list[str] = []
            affected_rows: set[int] = set()
            for column in target_columns:
                series = cleaned[column]
                if not (series.dtype == object or pd.api.types.is_string_dtype(series.dtype)):
                    continue
                is_str_mask = series.map(lambda value: isinstance(value, str))
                if not is_str_mask.any():
                    continue
                new_series = series.copy()
                changed_in_col = 0
                for position in np.flatnonzero(is_str_mask.to_numpy()):
                    original_value = series.iloc[position]
                    trimmed = original_value.strip()
                    next_value: Any = np.nan if (empty_to_null and trimmed == "") else trimmed
                    is_changed = (
                        pd.isna(next_value)
                        or next_value != original_value
                    )
                    if is_changed:
                        new_series.iloc[position] = next_value
                        changed_in_col += 1
                        affected_rows.add(int(position))
                if changed_in_col > 0:
                    cleaned[column] = new_series
                    cells_changed += changed_in_col
                    affected_columns.append(column)

            applied.append(
                {
                    "operation": kind,
                    "description": (
                        f"Trimmed whitespace in {len(affected_columns)} column(s)"
                        f"{' and converted blanks to missing' if empty_to_null else ''}."
                    ),
                    "rows_removed": 0,
                    "columns_removed": 0,
                    "cells_changed": cells_changed,
                    "affected_rows_sample": sorted(affected_rows)[:AFFECTED_SAMPLE_LIMIT],
                    "affected_columns": affected_columns,
                }
            )
            continue

        if kind == "fill_missing":
            strategy = op.get("strategy")
            if strategy not in {"median", "mode", "constant"}:
                raise ValueError("fill_missing requires strategy 'median', 'mode', or 'constant'.")
            if strategy == "constant" and "value" not in op:
                raise ValueError("fill_missing with strategy 'constant' requires 'value'.")
            constant_value = op.get("value")
            if strategy == "constant" and constant_value is None:
                raise ValueError("fill_missing with strategy 'constant' requires a non-null 'value'.")
            target_columns = _validate_columns(cleaned, columns)
            cells_changed = 0
            affected_columns = []
            affected_rows = set()
            for column in target_columns:
                series = cleaned[column]
                if strategy == "median":
                    if not _is_numeric_candidate(series) or is_bool_dtype(series.dtype):
                        if columns is not None:
                            raise ValueError(
                                f"Column '{column}' is not numeric; cannot fill with median."
                            )
                        continue
                blank_mask = series.isna()
                if series.dtype == object or pd.api.types.is_string_dtype(series.dtype):
                    blank_mask = blank_mask | series.map(
                        lambda value: isinstance(value, str) and value.strip() == ""
                    )
                missing_positions = np.flatnonzero(blank_mask.to_numpy())
                if len(missing_positions) == 0:
                    continue

                if strategy == "median":
                    numeric_vals = pd.to_numeric(series, errors="coerce").dropna()
                    if numeric_vals.empty:
                        continue
                    fill_value: Any = float(numeric_vals.median())
                    # Ensure float dtype can hold median without truncation warning.
                    if pd.api.types.is_integer_dtype(series.dtype) or not pd.api.types.is_float_dtype(series.dtype):
                        if pd.api.types.is_numeric_dtype(series.dtype):
                            cleaned[column] = series.astype(float)
                elif strategy == "mode":
                    non_blank = series[~blank_mask]
                    if non_blank.empty:
                        continue
                    modes = non_blank.mode(dropna=True)
                    if modes.empty:
                        continue
                    fill_value = modes.iloc[0]
                else:
                    fill_value = constant_value

                cleaned.iloc[missing_positions, cleaned.columns.get_loc(column)] = fill_value
                cells_changed += len(missing_positions)
                affected_columns.append(column)
                affected_rows.update(int(pos) for pos in missing_positions)

            applied.append(
                {
                    "operation": kind,
                    "description": f"Filled {cells_changed} missing cell(s) using '{strategy}' across {len(affected_columns)} column(s).",
                    "rows_removed": 0,
                    "columns_removed": 0,
                    "cells_changed": cells_changed,
                    "affected_rows_sample": sorted(affected_rows)[:AFFECTED_SAMPLE_LIMIT],
                    "affected_columns": affected_columns,
                }
            )
            continue

        if kind == "drop_missing_rows":
            target_columns = _validate_columns(cleaned, columns)
            view = cleaned[target_columns].replace(r"^\s*$", np.nan, regex=True)
            row_missing_mask = view.isna().any(axis=1)
            positions = np.flatnonzero(row_missing_mask.to_numpy()).tolist()
            if positions:
                cleaned = cleaned.loc[~row_missing_mask].reset_index(drop=True)
            applied.append(
                {
                    "operation": kind,
                    "description": f"Dropped {len(positions)} row(s) with missing values.",
                    "rows_removed": len(positions),
                    "columns_removed": 0,
                    "cells_changed": 0,
                    "affected_rows_sample": [int(pos) for pos in positions[:AFFECTED_SAMPLE_LIMIT]],
                    "affected_columns": target_columns if columns is not None else [],
                }
            )
            continue

        if kind == "drop_columns":
            missing_threshold_pct = op.get("missing_threshold_pct")
            to_drop: list[str] = []
            if columns:
                to_drop = _validate_columns(cleaned, columns)
            elif missing_threshold_pct is not None:
                threshold = float(missing_threshold_pct)
                if not 0.0 <= threshold <= 100.0:
                    raise ValueError("missing_threshold_pct must be between 0 and 100.")
                view = cleaned.replace(r"^\s*$", np.nan, regex=True)
                missing_pcts = _compute_missing_values(view)
                to_drop = [
                    column
                    for column, pct in missing_pcts.items()
                    if pct > threshold and column != label_column
                ]
            else:
                raise ValueError("drop_columns requires 'columns' or 'missing_threshold_pct'.")

            if label_column and label_column in to_drop:
                raise ValueError(f"Cannot drop the label column '{label_column}'.")
            if len(to_drop) >= len(cleaned.columns):
                raise ValueError("Cannot drop all columns from the dataset.")

            if to_drop:
                cleaned = cleaned.drop(columns=to_drop)
            applied.append(
                {
                    "operation": kind,
                    "description": (
                        f"Dropped {len(to_drop)} column(s): {', '.join(to_drop)}."
                        if to_drop
                        else "No columns matched the drop criteria."
                    ),
                    "rows_removed": 0,
                    "columns_removed": len(to_drop),
                    "cells_changed": 0,
                    "affected_rows_sample": [],
                    "affected_columns": to_drop,
                }
            )
            continue

        raise ValueError(f"Unsupported fix operation: {kind!r}")

    return cleaned, applied


def preview_fixes(
    df: pd.DataFrame,
    operations: Sequence[Any],
    label_column: str | None = None,
) -> dict[str, Any]:
    """Compute before/after preview metrics without modifying df."""
    if label_column and label_column not in df.columns:
        raise ValueError(f"Label column '{label_column}' not found.")

    before = _summarize_frame(df, label_column)
    cleaned, applied = apply_fix_operations(df, operations, label_column=label_column)
    after = _summarize_frame(cleaned, label_column)

    preview_rows = [
        {str(column): _serialize_cell(value) for column, value in row.items()}
        for row in cleaned.head(PREVIEW_ROW_LIMIT).to_dict(orient="records")
    ]

    return {
        "original_modified": False,
        "before": before,
        "after": after,
        "rows_removed_total": before["row_count"] - after["row_count"],
        "columns_removed_total": before["column_count"] - after["column_count"],
        "cells_changed_total": sum(item["cells_changed"] for item in applied),
        "applied_operations": applied,
        "preview_columns": [str(column) for column in cleaned.columns],
        "preview_rows": preview_rows,
    }
