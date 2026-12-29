import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1]))

from services.confidence_service import (
    MANY_CLASS_LABEL_NOISE_THRESHOLD,
    build_check_confidence,
)


def test_reports_coverage_and_many_class_label_noise_confidence():
    confidence = build_check_confidence(
        {"row_count": 1_000, "class_distribution": {str(i): 50 for i in range(20)}},
        {
            "training_row_count": 1_000,
            "text_is_synthetic": False,
            "check_row_counts": {
                "semantic_consistency_score": 500,
                "label_noise_score": 1_000,
                "label_noise_issues": 1_000,
            },
        },
        {
            "semantic_consistency": "completed",
            "label_noise": "completed",
            "label_noise_issues": "completed",
        },
    )

    assert MANY_CLASS_LABEL_NOISE_THRESHOLD == 10
    assert confidence["semantic_consistency"]["level"] == "medium"
    assert confidence["semantic_consistency"]["sample_coverage"] == 0.5
    assert confidence["label_noise"]["level"] == "low"
    assert confidence["label_noise"]["class_count"] == 20
    assert "20 classes" in confidence["label_noise"]["reason"]
    assert ">=10" in confidence["label_noise"]["reason"]
    assert confidence["label_noise_issues"]["level"] == "low"


def test_nine_classes_do_not_trigger_many_class_confidence_marker():
    distribution = {str(i): 100 for i in range(9)}
    confidence = build_check_confidence(
        {"row_count": 900, "class_distribution": distribution},
        {
            "training_row_count": 900,
            "check_row_counts": {"label_noise_score": 900},
        },
        {"label_noise": "completed"},
    )

    assert confidence["label_noise"]["level"] == "high"


def test_small_text_sample_coverage_is_low_but_full_small_sample_is_medium():
    checks = {"label_noise_issues": "completed"}
    low = build_check_confidence(
        None,
        {"training_row_count": 1_000, "check_row_counts": {"label_noise_issues": 50}},
        checks,
        class_count=2,
    )
    medium = build_check_confidence(
        None,
        {"training_row_count": 50, "check_row_counts": {"label_noise_issues": 50}},
        checks,
        class_count=2,
    )

    assert low["label_noise_issues"]["level"] == "low"
    assert medium["label_noise_issues"]["level"] == "medium"


def test_failed_and_skipped_checks_are_unavailable_with_reasons():
    confidence = build_check_confidence(
        {"row_count": 100, "class_distribution": {"a": 50, "b": 50}},
        None,
        {"missing_values": "completed", "label_noise": "skipped", "class_balance": "failed"},
    )

    assert confidence["missing_values"]["level"] == "high"
    assert confidence["missing_values"]["sample_coverage"] == 1.0
    assert confidence["label_noise"]["level"] == "unavailable"
    assert "skipped" in confidence["label_noise"]["reason"]
    assert confidence["class_balance"]["level"] == "unavailable"
    assert "failed" in confidence["class_balance"]["reason"]


def test_synthetic_text_checks_are_low_confidence_without_changing_score():
    confidence = build_check_confidence(
        {"row_count": 100, "class_distribution": {"a": 50, "b": 50}},
        {
            "training_row_count": 100,
            "text_is_synthetic": True,
            "check_row_counts": {"label_noise_score": 100},
        },
        {"label_noise": "completed"},
    )

    assert confidence["label_noise"]["level"] == "low"
    assert "synthesized" in confidence["label_noise"]["reason"]
