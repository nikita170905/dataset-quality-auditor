from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
from pandas.api.types import is_datetime64_any_dtype

from services.validation_service import (
    _inferred_type,
    _is_numeric_candidate,
    _json_scalar,
)

TOP_VALUES_LIMIT = 5
MAX_DISPLAY_LENGTH = 120


def _round_finite(value: Any, digits: int = 4) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number):
        return None
    return round(number, digits)


def _truncate_display(value: Any) -> Any:
    scalar = _json_scalar(value)
    if isinstance(scalar, str) and len(scalar) > MAX_DISPLAY_LENGTH:
        return scalar[:MAX_DISPLAY_LENGTH] + "…"
    return scalar


def _top_values(series: pd.Series, row_count: int) -> list[dict[str, Any]]:
    non_null = series.dropna()
    if non_null.empty:
        return []
    counts = non_null.value_counts(dropna=True).head(TOP_VALUES_LIMIT)
    return [
        {
            "value": _truncate_display(value),
            "count": int(count),
            "pct": round((int(count) / row_count) * 100.0, 2) if row_count else 0.0,
        }
        for value, count in counts.items()
    ]


def _numeric_stats(series: pd.Series) -> dict[str, Any]:
    parsed = pd.to_numeric(series, errors="coerce")
    values = parsed.to_numpy(dtype=float, na_value=np.nan)
    non_finite_count = int((~np.isfinite(values) & ~np.isnan(values)).sum())
    finite = values[np.isfinite(values)]
    if len(finite) == 0:
        return {
            "min": None,
            "max": None,
            "mean": None,
            "median": None,
            "std": None,
            "q25": None,
            "q75": None,
            "zero_count": 0,
            "negative_count": 0,
            "non_finite_count": non_finite_count,
        }
    q25, median, q75 = np.quantile(finite, [0.25, 0.5, 0.75])
    std = float(np.std(finite, ddof=1)) if len(finite) > 1 else 0.0
    return {
        "min": _round_finite(np.min(finite)),
        "max": _round_finite(np.max(finite)),
        "mean": _round_finite(np.mean(finite)),
        "median": _round_finite(median),
        "std": _round_finite(std),
        "q25": _round_finite(q25),
        "q75": _round_finite(q75),
        "zero_count": int((finite == 0).sum()),
        "negative_count": int((finite < 0).sum()),
        "non_finite_count": non_finite_count,
    }


def _text_stats(series: pd.Series) -> dict[str, Any]:
    non_null = series.dropna()
    if non_null.empty:
        return {
            "blank_count": 0,
            "min_length": None,
            "median_length": None,
            "max_length": None,
        }
    strings = non_null.astype(str)
    blank_mask = strings.str.strip() == ""
    non_blank = strings[~blank_mask]
    if non_blank.empty:
        return {
            "blank_count": int(blank_mask.sum()),
            "min_length": None,
            "median_length": None,
            "max_length": None,
        }
    lengths = non_blank.str.len().to_numpy(dtype=int)
    return {
        "blank_count": int(blank_mask.sum()),
        "min_length": int(np.min(lengths)),
        "median_length": _round_finite(np.median(lengths), 2),
        "max_length": int(np.max(lengths)),
    }


def _datetime_stats(series: pd.Series) -> dict[str, Any]:
    non_null = series.dropna()
    if non_null.empty:
        return {
            "min_date": None,
            "max_date": None,
            "parse_failure_count": 0,
        }
    parsed = pd.to_datetime(non_null, errors="coerce")
    valid = parsed.dropna()
    return {
        "min_date": _json_scalar(valid.min()) if not valid.empty else None,
        "max_date": _json_scalar(valid.max()) if not valid.empty else None,
        "parse_failure_count": int(parsed.isna().sum()),
    }


def compute_dataset_profile(df: pd.DataFrame) -> dict[str, Any]:
    """Compute a read-only per-column profile without modifying the input DataFrame."""
    row_count = int(len(df))
    column_count = int(len(df.columns))
    memory_estimate_bytes = int(df.memory_usage(deep=True).sum()) if column_count else 0

    columns: list[dict[str, Any]] = []
    for column in df.columns:
        series = df[column]
        missing_count = int(series.isna().sum())
        non_null_count = row_count - missing_count
        distinct_count = int(series.dropna().nunique()) if non_null_count > 0 else 0
        inferred_type = _inferred_type(series)

        entry: dict[str, Any] = {
            "column": str(column),
            "inferred_type": inferred_type,
            "non_null_count": non_null_count,
            "missing_count": missing_count,
            "missing_pct": round((missing_count / row_count) * 100.0, 2) if row_count else 0.0,
            "distinct_count": distinct_count,
            "distinct_pct": round((distinct_count / non_null_count) * 100.0, 2)
            if non_null_count
            else 0.0,
            "top_values": _top_values(series, row_count),
            "numeric": None,
            "text": None,
            "datetime": None,
        }

        if is_datetime64_any_dtype(series.dtype) or inferred_type == "datetime":
            entry["datetime"] = _datetime_stats(series)
        elif _is_numeric_candidate(series):
            entry["numeric"] = _numeric_stats(series)
        elif inferred_type in {"string", "category", "mixed"}:
            entry["text"] = _text_stats(series)

        columns.append(entry)

    return {
        "row_count": row_count,
        "column_count": column_count,
        "memory_estimate_bytes": memory_estimate_bytes,
        "columns": columns,
    }
