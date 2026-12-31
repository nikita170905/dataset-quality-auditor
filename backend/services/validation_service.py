from __future__ import annotations

from datetime import date, datetime
import math
from numbers import Real
from typing import Any, Mapping

import numpy as np
import pandas as pd
from pandas.api.types import (
    is_bool_dtype,
    is_datetime64_any_dtype,
    is_integer_dtype,
    is_numeric_dtype,
)

SCHEMA_SUGGESTION_MAX_VALUES = 20
SCHEMA_VALIDATION_MAX_ERRORS = 500
OUTLIER_MIN_SAMPLE_SIZE = 8
OUTLIER_MAX_EXAMPLES = 100
TEXT_OUTLIER_MIN_UNIQUE_VALUES = 10
NUMERIC_PARSE_MIN_FRACTION = 0.8
OUTLIER_IQR_MULTIPLIER = 1.5


def _rule_dict(rule: Any) -> dict[str, Any]:
    if hasattr(rule, "model_dump"):
        return rule.model_dump(exclude_unset=True)
    if isinstance(rule, Mapping):
        return dict(rule)
    raise ValueError("Each schema rule must be an object")


def _json_scalar(value: Any) -> Any:
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, (pd.Timestamp, datetime, date)):
        return value.isoformat()
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def _inferred_type(series: pd.Series) -> str:
    if is_bool_dtype(series.dtype):
        return "boolean"
    if is_integer_dtype(series.dtype):
        return "integer"
    if is_numeric_dtype(series.dtype):
        return "number"
    if is_datetime64_any_dtype(series.dtype):
        return "datetime"

    values = series.dropna()
    if values.empty:
        return "unknown"
    if all(isinstance(value, str) for value in values):
        return (
            "category"
            if values.nunique() <= SCHEMA_SUGGESTION_MAX_VALUES
            else "string"
        )
    if all(isinstance(value, (bool, np.bool_)) for value in values):
        return "boolean"
    if all(isinstance(value, Real) and not isinstance(value, bool) for value in values):
        return "number"
    return "mixed"


def infer_schema_suggestions(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Describe observed column patterns as suggestions, never validation errors."""
    suggestions: list[dict[str, Any]] = []
    for column in df.columns:
        series = df[column]
        suggestion: dict[str, Any] = {
            "column": str(column),
            "data_type": _inferred_type(series),
            "suggested_required": bool(len(series) > 0 and not series.isna().any()),
            "source": "inferred_from_uploaded_file",
        }
        if is_numeric_dtype(series.dtype) and not is_bool_dtype(series.dtype):
            numeric_values = pd.to_numeric(series, errors="coerce").dropna()
            if not numeric_values.empty:
                suggestion["minimum"] = _json_scalar(numeric_values.min())
                suggestion["maximum"] = _json_scalar(numeric_values.max())
        unique_values = series.dropna().unique()
        if 0 < len(unique_values) <= SCHEMA_SUGGESTION_MAX_VALUES:
            suggestion["allowed_values"] = [
                _json_scalar(value) for value in unique_values
            ]
        suggestions.append(suggestion)
    return suggestions


def _matches_type(value: Any, expected_type: str) -> bool:
    if expected_type == "string":
        return isinstance(value, str)
    if expected_type == "integer":
        return (
            isinstance(value, Real)
            and not isinstance(value, (bool, np.bool_))
            and math.isfinite(float(value))
            and float(value).is_integer()
        )
    if expected_type == "number":
        return (
            isinstance(value, Real)
            and not isinstance(value, (bool, np.bool_))
            and math.isfinite(float(value))
        )
    if expected_type == "boolean":
        return isinstance(value, (bool, np.bool_))
    if expected_type == "datetime":
        if isinstance(value, Real) and not isinstance(value, (bool, np.bool_)):
            return False
        parsed = pd.to_datetime(value, errors="coerce")
        return not pd.isna(parsed)
    if expected_type == "category":
        return True
    raise ValueError(f"Unsupported schema data_type: {expected_type}")


def _matches_allowed_value(value: Any, allowed_values: list[Any]) -> bool:
    for allowed_value in allowed_values:
        try:
            equal = value == allowed_value
        except (TypeError, ValueError):
            continue
        if isinstance(equal, (bool, np.bool_)) and equal:
            return True
    return False


def _compare_range_value(value: Any, bound: Any, expected_type: str | None) -> tuple[Any, Any]:
    if expected_type == "datetime" or isinstance(
        value, (pd.Timestamp, datetime, date)
    ):
        return pd.Timestamp(value), pd.Timestamp(bound)
    return float(value), float(bound)


def _is_numeric_candidate(series: pd.Series) -> bool:
    if is_bool_dtype(series.dtype):
        return False
    if is_numeric_dtype(series.dtype):
        return True
    non_null = series.dropna()
    if non_null.empty:
        return False
    numeric_count = pd.to_numeric(non_null, errors="coerce").notna().sum()
    return numeric_count / len(non_null) >= NUMERIC_PARSE_MIN_FRACTION


def validate_schema(
    df: pd.DataFrame,
    confirmed_rules: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Validate only explicitly supplied rules; inferred patterns remain suggestions."""
    rules = {
        str(column): _rule_dict(rule)
        for column, rule in (confirmed_rules or {}).items()
    }
    errors: list[dict[str, Any]] = []
    warnings: list[dict[str, str]] = []
    error_count = 0

    def add_error(
        column: str,
        rule: str,
        expected: str,
        message: str,
        row_index: int | None = None,
        actual: Any = None,
    ) -> None:
        nonlocal error_count
        error_count += 1
        if len(errors) < SCHEMA_VALIDATION_MAX_ERRORS:
            errors.append(
                {
                    "column": column,
                    "row_index": row_index,
                    "rule": rule,
                    "expected": expected,
                    "actual": _json_scalar(actual),
                    "message": message,
                }
            )

    for column, rule in rules.items():
        expected_type = rule.get("data_type")
        minimum = rule.get("minimum")
        maximum = rule.get("maximum")
        allowed_values = rule.get("allowed_values")
        if allowed_values is not None and not isinstance(allowed_values, list):
            raise ValueError(f"allowed_values for '{column}' must be a list")
        if minimum is not None and maximum is not None:
            if isinstance(minimum, str) != isinstance(maximum, str):
                raise ValueError(
                    f"minimum and maximum for '{column}' must use the same value type"
                )
            if minimum > maximum:
                raise ValueError(f"minimum cannot exceed maximum for '{column}'")

        if column not in df.columns:
            if rule.get("required", False):
                add_error(
                    column,
                    "required",
                    "column present",
                    f"Required column '{column}' is missing.",
                )
            else:
                warnings.append(
                    {
                        "column": column,
                        "rule": "column_not_found",
                        "message": (
                            f"Column '{column}' was not found in this file; "
                            "the schema rule was not checked."
                        ),
                    }
                )
            continue

        series = df[column]
        nullable = rule.get("nullable", True)
        for position, value in enumerate(series.tolist()):
            if pd.isna(value):
                if not nullable:
                    add_error(
                        column,
                        "nullable",
                        "non-null value",
                        f"Column '{column}' cannot contain a missing value.",
                        position,
                        value,
                    )
                continue

            type_matches = True
            if expected_type is not None:
                type_matches = _matches_type(value, expected_type)
                if not type_matches:
                    add_error(
                        column,
                        "data_type",
                        expected_type,
                        f"Value in '{column}' does not match the confirmed {expected_type} type.",
                        position,
                        value,
                    )

            if allowed_values is not None and not _matches_allowed_value(
                value, allowed_values
            ):
                add_error(
                    column,
                    "allowed_values",
                    repr(allowed_values),
                    f"Value in '{column}' is not in the confirmed allowed values.",
                    position,
                    value,
                )

            if minimum is not None or maximum is not None:
                try:
                    lower_value = (
                        _compare_range_value(value, minimum, expected_type)[0]
                        if minimum is not None
                        else None
                    )
                    upper_value = (
                        _compare_range_value(value, maximum, expected_type)[0]
                        if maximum is not None
                        else None
                    )
                    if minimum is not None:
                        lower_bound = _compare_range_value(
                            value, minimum, expected_type
                        )[1]
                        if lower_value < lower_bound:
                            add_error(
                                column,
                                "minimum",
                                str(minimum),
                                f"Value in '{column}' is below the confirmed minimum.",
                                position,
                                value,
                            )
                    if maximum is not None:
                        upper_bound = _compare_range_value(
                            value, maximum, expected_type
                        )[1]
                        if upper_value > upper_bound:
                            add_error(
                                column,
                                "maximum",
                                str(maximum),
                                f"Value in '{column}' exceeds the confirmed maximum.",
                                position,
                                value,
                            )
                except (TypeError, ValueError, OverflowError):
                    if type_matches:
                        add_error(
                            column,
                            "range",
                            "comparable value",
                            f"Value in '{column}' cannot be checked against its confirmed range.",
                            position,
                            value,
                        )

    return {
        "confirmed_rule_count": len(rules),
        "error_count": error_count,
        "errors": errors,
        "errors_truncated": error_count > len(errors),
        "warning_count": len(warnings),
        "warnings": warnings,
        "suggestions": infer_schema_suggestions(df),
    }


def _bounded_outlier_report(
    examples: list[dict[str, Any]],
    count: int,
    method: str,
) -> dict[str, Any]:
    return {
        "count": count,
        "method": method,
        "minimum_sample_size": OUTLIER_MIN_SAMPLE_SIZE,
        "examples": examples,
        "examples_truncated": count > len(examples),
    }


def detect_outliers(df: pd.DataFrame) -> dict[str, Any]:
    """Flag numeric extremes and unusual text lengths for review without mutation."""
    numeric_examples: list[dict[str, Any]] = []
    text_examples: list[dict[str, Any]] = []
    numeric_count = 0
    text_count = 0

    def add_example(
        target: list[dict[str, Any]],
        count: int,
        column: Any,
        row_position: int,
        value: Any,
        reason: str,
        extra: dict[str, Any],
    ) -> None:
        if count < OUTLIER_MAX_EXAMPLES:
            serialized_value = _json_scalar(value)
            value_truncated = False
            if isinstance(serialized_value, str) and len(serialized_value) > 200:
                serialized_value = serialized_value[:200]
                value_truncated = True
            target.append(
                {
                    "column": str(column),
                    "row_index": row_position,
                    "value": serialized_value,
                    "value_truncated": value_truncated,
                    "reason": reason,
                    **extra,
                }
            )

    for column in df.columns:
        series = df[column]
        if _is_numeric_candidate(series):
            values = pd.to_numeric(series, errors="coerce").to_numpy(
                dtype=float,
                na_value=np.nan,
            )
            finite_mask = np.isfinite(values)
            for position in np.flatnonzero(~finite_mask & ~np.isnan(values)):
                numeric_count += 1
                add_example(
                    numeric_examples,
                    numeric_count - 1,
                    column,
                    int(position),
                    values[position],
                    "Non-finite numeric value.",
                    {},
                )

            finite_positions = np.flatnonzero(finite_mask)
            if len(finite_positions) < OUTLIER_MIN_SAMPLE_SIZE:
                continue
            finite_values = values[finite_mask]
            first_quartile, third_quartile = np.quantile(
                finite_values, [0.25, 0.75]
            )
            spread = third_quartile - first_quartile
            lower_fence = first_quartile - OUTLIER_IQR_MULTIPLIER * spread
            upper_fence = third_quartile + OUTLIER_IQR_MULTIPLIER * spread
            for position in finite_positions:
                value = values[position]
                if lower_fence <= value <= upper_fence:
                    continue
                numeric_count += 1
                add_example(
                    numeric_examples,
                    numeric_count - 1,
                    column,
                    int(position),
                    value,
                    "Value lies outside the 1.5xIQR fences.",
                    {
                        "lower_fence": float(lower_fence),
                        "upper_fence": float(upper_fence),
                    },
                )
            continue

        non_null = series.dropna()
        if non_null.empty or not non_null.map(
            lambda value: isinstance(value, str)
        ).all():
            continue
        if non_null.nunique() < TEXT_OUTLIER_MIN_UNIQUE_VALUES:
            continue
        non_null_positions = np.flatnonzero(series.notna().to_numpy())
        lengths = np.asarray(
            [len(str(series.iloc[position])) for position in non_null_positions]
        )
        if len(lengths) < OUTLIER_MIN_SAMPLE_SIZE:
            continue
        first_quartile, third_quartile = np.quantile(lengths, [0.25, 0.75])
        spread = third_quartile - first_quartile
        lower_fence = max(0.0, first_quartile - OUTLIER_IQR_MULTIPLIER * spread)
        upper_fence = third_quartile + OUTLIER_IQR_MULTIPLIER * spread
        for position, length in zip(non_null_positions, lengths):
            if lower_fence <= length <= upper_fence:
                continue
            text_count += 1
            add_example(
                text_examples,
                text_count - 1,
                column,
                int(position),
                series.iloc[position],
                "Text length lies outside the 1.5xIQR fences.",
                {
                    "text_length": int(length),
                    "lower_fence": float(lower_fence),
                    "upper_fence": float(upper_fence),
                },
            )

    return {
        "numeric": _bounded_outlier_report(
            numeric_examples,
            numeric_count,
            "1.5xIQR for numeric-like columns (80% parseable); non-finite values flagged",
        ),
        "text": _bounded_outlier_report(
            text_examples,
            text_count,
            "1.5xIQR of nonblank text lengths (minimum 8 rows and over 10 distinct values)",
        ),
    }
