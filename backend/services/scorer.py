from __future__ import annotations

import logging
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)


def clamp(val: float, lo: float, hi: float) -> float:
    """Clamp a floating point value into a closed range [lo, hi]."""
    return max(lo, min(hi, val))


def compute_health_score(tabular_result: dict, text_result: dict | None) -> dict:
    """Compute bounded, weighted data quality sub-scores and map an overall percentage.

    This function applies deterministic penalty scales to tabular and optional
    text audit results, then returns normalized sub-scores and a grade.
    """

    missing_values = tabular_result.get("missing_values", {}) or {}
    vals = [float(v) for v in missing_values.values() if isinstance(v, (int, float, str)) and str(v).strip() != ""]
    avg_missing = sum(vals) / len(vals) if vals else 0.0
    penalty_missing = avg_missing * 0.20
    sub_score_missing = clamp(100.0 - avg_missing, 0.0, 100.0)

    ratio = tabular_result.get("imbalance_ratio")
    if ratio is None or ratio <= 1.5:
        penalty_balance = 0.0
    elif ratio <= 3.0:
        penalty_balance = 5.0
    elif ratio <= 5.0:
        penalty_balance = 12.0
    elif ratio <= 10.0:
        penalty_balance = 18.0
    else:
        penalty_balance = 20.0
    # Display sub-score, aligned with the advisor's severities and the dashboard's
    # colour bands (>80 healthy, >60 needs attention, else critical):
    #   ratio <= 3 healthy | 3-5 INFO | 5-10 WARNING | > 10 CRITICAL
    # (The overall-score penalty above is unchanged.)
    if ratio is None or ratio <= 1.5:
        sub_score_balance = 100.0
    elif ratio <= 3.0:
        sub_score_balance = 90.0
    elif ratio <= 5.0:
        sub_score_balance = 70.0
    elif ratio <= 10.0:
        sub_score_balance = 62.0
    else:
        sub_score_balance = 20.0

    dup_count = int(tabular_result.get("duplicate_rows", {}).get("count", 0))
    row_count = int(tabular_result.get("row_count", 1))
    dup_fraction = dup_count / row_count if row_count > 0 else 0.0
    penalty_duplication = min(dup_fraction * 100.0 * 0.15, 15.0)
    sub_score_duplication = clamp(100.0 - (dup_fraction * 100.0), 0.0, 100.0)

    if text_result is None:
        penalty_label_noise = 0.0
        sub_score_label_noise = None
        penalty_semantic = 0.0
        sub_score_semantic = None
    else:
        check_status = text_result.get("check_status", {})
        noise_status = check_status.get("label_noise_score", "completed")
        noise_issues_status = check_status.get("label_noise_issues", "completed")
        noise_count = len(text_result.get("label_noise_issues", []))
        text_row_count = int(text_result.get("row_count", 1))
        check_row_counts = text_result.get("check_row_counts", {})
        measured_label_score = text_result.get("label_noise_score")
        if noise_status in {"failed", "skipped"} or (
            measured_label_score is None and noise_issues_status in {"failed", "skipped"}
        ):
            penalty_label_noise = 0.0
            sub_score_label_noise = None
        elif measured_label_score is None:
            checked_rows = int(
                check_row_counts.get(
                    "label_noise_issues",
                    text_result.get("label_noise_checked_rows", text_row_count),
                )
            )
            if checked_rows > 0:
                noise_fraction = noise_count / checked_rows
                penalty_label_noise = min(noise_fraction * 100.0 * 0.25, 25.0)
                sub_score_label_noise = clamp(100.0 - (noise_fraction * 100.0), 0.0, 100.0)
            else:
                penalty_label_noise = 0.0
                sub_score_label_noise = None
        else:
            sub_score_label_noise = clamp(float(measured_label_score), 0.0, 100.0)
            penalty_label_noise = (100.0 - sub_score_label_noise) * 0.25

        incon_count = len(text_result.get("semantic_inconsistencies", []))
        semantic_checked_rows = int(
            check_row_counts.get("semantic_inconsistencies", text_row_count)
        )
        incon_fraction = incon_count / semantic_checked_rows if semantic_checked_rows > 0 else 0.0
        measured_semantic_score = text_result.get("semantic_consistency_score")
        semantic_status = check_status.get("semantic_consistency_score", "completed")
        semantic_issues_status = check_status.get("semantic_inconsistencies", "completed")
        if semantic_status in {"failed", "skipped"} or (
            measured_semantic_score is None and semantic_issues_status in {"failed", "skipped"}
        ):
            penalty_semantic = 0.0
            sub_score_semantic = None
        elif measured_semantic_score is None:
            penalty_semantic = min(incon_fraction * 100.0 * 0.20, 20.0)
            sub_score_semantic = clamp(100.0 - (incon_fraction * 100.0), 0.0, 100.0)
        else:
            sub_score_semantic = clamp(float(measured_semantic_score), 0.0, 100.0)
            penalty_semantic = (100.0 - sub_score_semantic) * 0.20

    # Text checks run on text synthesized from numeric/categorical features are
    # low-confidence: keep them visible in the breakdown but out of the grade.
    if text_result is not None and text_result.get("text_is_synthetic"):
        penalty_label_noise = 0.0
        penalty_semantic = 0.0

    overall_score = clamp(
        100.0
        - (
            penalty_missing
            + penalty_balance
            + penalty_duplication
            + penalty_label_noise
            + penalty_semantic
        ),
        0.0,
        100.0,
    )

    overall_score = round(overall_score, 2)
    score_breakdown = {
        "missing_values": round(sub_score_missing, 2),
        "class_balance": round(sub_score_balance, 2),
        "duplicates": round(sub_score_duplication, 2),
        "label_noise": round(sub_score_label_noise, 2) if sub_score_label_noise is not None else None,
        "semantic_consistency": round(sub_score_semantic, 2) if sub_score_semantic is not None else None,
    }

    excluded_from_grade = {"label_noise", "semantic_consistency"} if (
        text_result is not None and text_result.get("text_is_synthetic")
    ) else set()
    scored_dimensions = [
        score
        for dimension, score in score_breakdown.items()
        if score is not None and dimension not in excluded_from_grade
    ]
    grade = "A" if overall_score >= 90.0 else "B" if overall_score >= 75.0 else "C" if overall_score >= 60.0 else "D"
    if any(score <= 60.0 for score in scored_dimensions) and grade in {"A", "B"}:
        grade = "C"
    text_is_synthetic = text_result is not None and text_result.get("text_is_synthetic")
    optional_checks = {"domain_relevance", "train_test_leakage"}
    domain_failed = (
        text_result is not None
        and not text_is_synthetic
        and text_result.get("domain_check_status") == "failed"
    )
    text_checks_incomplete = text_result is not None and not text_is_synthetic and (
        domain_failed
        or any(
            status == "failed" or (status == "skipped" and check not in optional_checks)
            for check, status in text_result.get("check_status", {}).items()
        )
    )
    if (
        (sub_score_label_noise is None or sub_score_semantic is None) and not text_is_synthetic
        or text_checks_incomplete
    ):
        grade = "Incomplete"

    logger.debug(
        "Computed health score: overall=%s, grade=%s, breakdown=%s",
        overall_score,
        grade,
        score_breakdown,
    )

    return {
        "overall_score": overall_score,
        "grade": grade,
        "score_breakdown": score_breakdown,
    }