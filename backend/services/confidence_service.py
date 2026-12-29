from __future__ import annotations


MANY_CLASS_LABEL_NOISE_THRESHOLD = 10
HIGH_COVERAGE_THRESHOLD = 0.80
MEDIUM_COVERAGE_THRESHOLD = 0.40

_TABULAR_CHECKS = {"missing_values", "class_balance", "duplicates"}
_TEXT_CHECK_ROWS = {
    "semantic_inconsistencies": "semantic_inconsistencies",
    "label_noise_issues": "label_noise_issues",
    "spurious_correlations": "spurious_correlations",
    "semantic_consistency": "semantic_consistency_score",
    "label_noise": "label_noise_score",
    "domain_relevance": "domain_relevance",
}


def build_check_confidence(
    tabular_result: dict | None,
    text_result: dict | None,
    check_status: dict[str, str],
    class_count: int | None = None,
    check_reasons: dict[str, str] | None = None,
) -> dict[str, dict]:
    """Describe confidence for each reported check without changing its score."""
    tabular_result = tabular_result or {}
    text_result = text_result or {}
    check_reasons = check_reasons or {}
    text_check_rows = text_result.get("check_row_counts", {})
    duplicate_analysis = text_result.get("duplicate_analysis") or {}
    total_rows = int(
        text_result.get("training_row_count", text_result.get("row_count", 0)) or 0
    )
    if class_count is None:
        class_count = len(tabular_result.get("class_distribution", {}) or {})
        if class_count == 0:
            class_count = int(text_result.get("class_count", 0) or 0)

    confidence: dict[str, dict] = {}
    for check, status in check_status.items():
        sample_rows: int | None = None
        check_total: int | None = None
        is_text_check = check not in _TABULAR_CHECKS

        if check in _TABULAR_CHECKS:
            sample_rows = int(tabular_result.get("row_count", 0) or 0)
            check_total = sample_rows
        elif check in _TEXT_CHECK_ROWS:
            row_key = _TEXT_CHECK_ROWS[check]
            sample_rows = int(text_check_rows.get(row_key, 0) or 0)
            check_total = total_rows
        elif check == "text_duplicate_analysis":
            sample_rows = int(duplicate_analysis.get("training_rows", 0) or 0)
            check_total = total_rows
        elif check == "train_test_leakage":
            leakage = duplicate_analysis.get("train_test_leakage") or {}
            sample_rows = int(leakage.get("test_rows", duplicate_analysis.get("test_rows", 0)) or 0)
            check_total = sample_rows

        sample_rows = max(0, sample_rows) if sample_rows is not None else None
        check_total = max(0, check_total) if check_total is not None else None
        coverage = (
            round(min(sample_rows, check_total) / check_total, 3)
            if sample_rows is not None and check_total is not None and check_total > 0
            else None
        )
        item = {
            "level": "unavailable",
            "reason": "",
            "sample_rows": sample_rows,
            "total_rows": check_total,
            "sample_coverage": coverage,
            "class_count": class_count if class_count else None,
        }

        if status != "completed":
            reason_key = {
                "label_noise": "label_noise_score",
                "semantic_consistency": "semantic_consistency_score",
            }.get(check, check)
            detail = check_reasons.get(reason_key)
            item["reason"] = (
                f"Check {status}: {detail}"
                if detail
                else f"Check {status}; no confidence is assigned to an unavailable result."
            )
        elif is_text_check and text_result.get("text_is_synthetic"):
            item["level"] = "low"
            item["reason"] = (
                "Text was synthesized from dataset features, not natural-language input; "
                "text-based findings are weak evidence."
            )
        elif check in {"label_noise", "label_noise_issues"} and class_count >= MANY_CLASS_LABEL_NOISE_THRESHOLD:
            item["level"] = "low"
            item["reason"] = (
                f"Low confidence: {class_count} classes meets the many-class cutoff "
                f"(>={MANY_CLASS_LABEL_NOISE_THRESHOLD}); the benchmark showed substantially "
                "more clean-data flags on 20-class text than on binary data."
            )
        elif sample_rows is None or sample_rows == 0 or check_total == 0:
            item["level"] = "low"
            item["reason"] = "No rows were available to evaluate this check."
        elif sample_rows < 30:
            item["level"] = "low"
            item["reason"] = (
                f"Only {sample_rows} rows were checked; results from fewer than 30 rows "
                "are treated as low confidence."
            )
        elif coverage is not None and coverage < MEDIUM_COVERAGE_THRESHOLD:
            item["level"] = "low"
            item["reason"] = (
                f"Only {coverage:.1%} of the applicable rows were checked "
                f"({sample_rows}/{check_total}); coverage below "
                f"{MEDIUM_COVERAGE_THRESHOLD:.0%} is low confidence."
            )
        elif sample_rows < 100 and check in _TEXT_CHECK_ROWS:
            item["level"] = "medium"
            item["reason"] = (
                f"{sample_rows} rows were checked; small text samples are capped at "
                "medium confidence."
            )
        elif coverage is not None and coverage < HIGH_COVERAGE_THRESHOLD:
            item["level"] = "medium"
            item["reason"] = (
                f"{coverage:.1%} of the applicable rows were checked "
                f"({sample_rows}/{check_total}); coverage below "
                f"{HIGH_COVERAGE_THRESHOLD:.0%} is medium confidence."
            )
        else:
            item["level"] = "high"
            item["reason"] = (
                f"{sample_rows} of {check_total} applicable rows were checked "
                "(at least 80% coverage)."
            )

        confidence[check] = item

    return confidence
