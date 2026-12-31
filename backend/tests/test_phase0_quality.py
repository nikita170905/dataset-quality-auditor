import asyncio
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import BackgroundTasks

sys.path.insert(0, str(Path(__file__).parents[1]))

from routers import full_audit, text
from schemas.tabular_schemas import FullAuditRequest, TextAuditRequest
from services.advisor import generate_issues
from services.scorer import compute_health_score
from services.tabular_service import _compute_duplicate_rows
from services import text_service
from services.text_service import get_label_noise_checked_row_count, get_text_check_row_counts


def _tabular_result(**overrides):
    result = {
        "row_count": 100,
        "missing_values": {},
        "imbalance_ratio": 1.0,
        "duplicate_rows": {"count": 0},
    }
    result.update(overrides)
    return result


def test_label_noise_score_fallback_uses_rows_checked():
    text_result = {
        "row_count": 10_000,
        "label_noise_checked_rows": 2_000,
        "label_noise_issues": [{}] * 400,
        "semantic_inconsistencies": [],
        "label_noise_score": None,
        "semantic_consistency_score": 100,
    }

    report = compute_health_score(_tabular_result(), text_result)

    assert report["score_breakdown"]["label_noise"] == 80.0


def test_missing_text_checks_have_unavailable_scores_not_clean_scores():
    report = compute_health_score(_tabular_result(), None)

    assert report["score_breakdown"]["label_noise"] is None
    assert report["score_breakdown"]["semantic_consistency"] is None
    assert report["grade"] == "Incomplete"


def test_failed_text_checks_make_grade_incomplete():
    report = compute_health_score(
        _tabular_result(),
        {
            "row_count": 100,
            "label_noise_issues": [],
            "semantic_inconsistencies": [],
            "label_noise_score": None,
            "semantic_consistency_score": None,
            "check_status": {
                "semantic_inconsistencies": "failed",
                "label_noise_issues": "failed",
                "spurious_correlations": "failed",
                "semantic_consistency_score": "failed",
                "label_noise_score": "failed",
            },
        },
    )

    assert report["overall_score"] == 100
    assert report["grade"] == "Incomplete"


def test_failed_text_score_is_unavailable_not_defaulted_to_fifty():
    report = compute_health_score(
        _tabular_result(),
        {
            "row_count": 10,
            "label_noise_issues": [],
            "semantic_inconsistencies": [],
            "label_noise_score": 50,
            "semantic_consistency_score": None,
            "check_status": {
                "label_noise_score": "failed",
                "semantic_consistency_score": "failed",
            },
        },
    )

    assert report["score_breakdown"]["label_noise"] is None
    assert report["score_breakdown"]["semantic_consistency"] is None


def test_low_dimension_caps_grade_at_c():
    report = compute_health_score(
        _tabular_result(imbalance_ratio=20.0),
        {
            "row_count": 100,
            "label_noise_issues": [],
            "semantic_inconsistencies": [],
            "label_noise_score": 100,
            "semantic_consistency_score": 100,
        },
    )

    assert report["overall_score"] >= 75
    assert report["score_breakdown"]["class_balance"] <= 60
    assert report["grade"] == "C"


def test_synthetic_text_dimensions_do_not_cap_grade():
    report = compute_health_score(
        _tabular_result(),
        {
            "row_count": 10,
            "text_is_synthetic": True,
            "label_noise_issues": [],
            "semantic_inconsistencies": [],
            "label_noise_score": 30,
            "semantic_consistency_score": 20,
        },
    )

    assert report["grade"] == "A"


def test_failed_synthetic_text_checks_do_not_make_grade_incomplete():
    report = compute_health_score(
        _tabular_result(),
        {
            "row_count": 10,
            "text_is_synthetic": True,
            "label_noise_issues": [],
            "semantic_inconsistencies": [],
            "label_noise_score": None,
            "semantic_consistency_score": None,
            "check_status": {
                "semantic_inconsistencies": "failed",
                "label_noise_issues": "failed",
                "spurious_correlations": "failed",
                "semantic_consistency_score": "failed",
                "label_noise_score": "failed",
            },
        },
    )

    assert report["grade"] == "A"


def test_advisor_uses_label_noise_rows_checked_for_fraction():
    issues = generate_issues(
        _tabular_result(),
        {
            "row_count": 10_000,
            "label_noise_checked_rows": 2_000,
            "label_noise_issues": [{}] * 300,
            "semantic_inconsistencies": [],
            "text_is_synthetic": False,
            "check_status": {"label_noise_issues": "completed"},
        },
        {"label_noise": 55, "semantic_consistency": 100},
    )

    noise_issue = next(issue for issue in issues if issue["category"] == "Label Noise")
    assert noise_issue["severity"] == "CRITICAL"


def test_duplicate_detection_ignores_identifier_columns():
    df = pd.DataFrame(
        {
            "customer_id": ["c1", "c2"],
            "name": ["Alex", "Alex"],
            "uuid": ["u1", "u2"],
        }
    )

    assert _compute_duplicate_rows(df) == {"count": 1, "indices": [1]}


def test_duplicate_detection_keeps_repeated_product_ids():
    df = pd.DataFrame(
        {
            "product_id": ["p1", "p1", "p2", "p2"],
            "value": ["first", "second", "first", "second"],
        }
    )

    assert _compute_duplicate_rows(df) == {"count": 0, "indices": []}


def test_duplicate_detection_ignores_id_user_id_and_user_id_camel_case():
    df = pd.DataFrame(
        {
            "id": [1, 2],
            "user_id": [11, 12],
            "userId": [21, 22],
            "value": ["same", "same"],
        }
    )

    assert _compute_duplicate_rows(df) == {"count": 1, "indices": [1]}


def test_duplicate_detection_ignores_camel_case_identifier_column():
    df = pd.DataFrame({"customerId": [7, 8], "value": ["same", "same"]})

    assert _compute_duplicate_rows(df) == {"count": 1, "indices": [1]}


def test_id_detection_does_not_ignore_paid_valid_or_humid():
    df = pd.DataFrame(
        {
            "id": [1, 2, 3, 4],
            "user_id": [11, 12, 13, 14],
            "userId": [21, 22, 23, 24],
            "paid": [True, False, True, True],
            "valid": [True, True, False, True],
            "humid": [1, 1, 1, 0],
        }
    )

    assert _compute_duplicate_rows(df) == {"count": 0, "indices": []}


def test_label_noise_sampling_reports_actual_checked_size():
    df = pd.DataFrame(
        {
            "text": [f"sample {index}" for index in range(3_000)],
            "label": [index % 2 for index in range(3_000)],
        }
    )

    assert get_label_noise_checked_row_count(df, "text", "label") == 2_000


def test_each_check_reports_its_own_sample_size():
    df = pd.DataFrame(
        {
            "text": [f"class_{index % 2} sample {index}" for index in range(2_100)],
            "label": [index % 2 for index in range(2_100)],
        }
    )

    row_counts = get_text_check_row_counts(df, "text", "label")

    assert row_counts == {
        "semantic_inconsistencies": 2_100,
        "label_noise_issues": 2_000,
        "spurious_correlations": 2_100,
        "semantic_consistency_score": 2_000,
        "label_noise_score": 2_000,
        "domain_relevance": 50,
    }


def test_parallel_text_runner_preserves_failed_check_status(monkeypatch):
    def fail(*_args, **_kwargs):
        raise RuntimeError("expected test failure")

    monkeypatch.setattr(full_audit, "detect_semantic_inconsistencies", fail)
    monkeypatch.setattr(full_audit, "compute_label_noise_analysis", fail)
    monkeypatch.setattr(full_audit, "detect_spurious_correlations", lambda *_args: {})
    monkeypatch.setattr(full_audit, "compute_semantic_consistency_score", fail)
    monkeypatch.setattr(
        full_audit,
        "detect_text_duplicates",
        lambda *_args, **_kwargs: {"train_test_leakage": None},
    )

    result = asyncio.run(
        full_audit.run_text_audits_parallel(pd.DataFrame({"text": ["a"], "label": [0]}), "text", "label")
    )

    assert result[0] == []
    assert result[3] is None
    assert result[4] is None
    assert result[5]["semantic_inconsistencies"] == "failed"
    assert result[5]["label_noise_score"] == "failed"


def test_parallel_text_runner_marks_impossible_grouped_noise_checks_skipped(monkeypatch):
    reason = "No duplicate-safe stratified cross-validation split is possible."

    def skip_label_noise(*_args, **_kwargs):
        raise text_service.LabelNoiseCheckSkippedError(reason)

    monkeypatch.setattr(
        full_audit,
        "detect_semantic_inconsistencies",
        lambda *_args, **_kwargs: [],
    )
    monkeypatch.setattr(full_audit, "compute_label_noise_analysis", skip_label_noise)
    monkeypatch.setattr(full_audit, "detect_spurious_correlations", lambda *_args: {})
    monkeypatch.setattr(full_audit, "compute_semantic_consistency_score", lambda *_args: 100.0)
    monkeypatch.setattr(
        full_audit,
        "detect_text_duplicates",
        lambda *_args, **_kwargs: {"training_rows": 6},
    )

    result = asyncio.run(
        full_audit.run_text_audits_parallel(
            pd.DataFrame({"text": ["a"] * 6, "label": [0, 0, 0, 1, 1, 1]}),
            "text",
            "label",
        )
    )

    assert result[5]["label_noise_issues"] == "skipped"
    assert result[5]["label_noise_score"] == "skipped"
    assert result[7] == {
        "label_noise_issues": reason,
        "label_noise_score": reason,
    }


def test_full_audit_marks_unrequested_text_checks_as_skipped():
    statuses = full_audit._build_full_check_status(None)

    assert statuses["label_noise"] == "skipped"
    assert statuses["semantic_consistency"] == "skipped"
    assert statuses["missing_values"] == "completed"


def test_text_endpoint_marks_failed_checks(monkeypatch):
    monkeypatch.setattr(text, "get_file_bytes", lambda _file_id: b"text,label\nsample,A\n")
    monkeypatch.setattr(text, "detect_semantic_inconsistencies", lambda *_args, **_kwargs: (_ for _ in ()).throw(RuntimeError()))
    monkeypatch.setattr(text, "detect_label_noise", lambda *_args, **_kwargs: (_ for _ in ()).throw(RuntimeError()))
    monkeypatch.setattr(text, "detect_spurious_correlations", lambda *_args, **_kwargs: {})

    response = asyncio.run(
        text.audit_text(
            TextAuditRequest(file_id="file", text_column="text", label_column="label")
        )
    )

    assert response.check_status["semantic_inconsistencies"] == "failed"
    assert response.check_status["label_noise_issues"] == "failed"
    assert response.check_status["spurious_correlations"] == "completed"
    assert response.label_noise_checked_rows == 0


class _DeterministicEmbeddingModel:
    def encode(self, texts, convert_to_numpy=True):
        vectors = []
        for text_value in texts:
            text_value = str(text_value)
            seed = int.from_bytes(hashlib.sha256(text_value.encode()).digest()[:4], "little")
            vector = np.random.default_rng(seed).normal(size=16)
            if "class_a" in text_value:
                vector[0] = 4.0
            elif "class_b" in text_value:
                vector[0] = -4.0
            vectors.append(vector)
        return np.vstack(vectors)


def _run_full_audit(monkeypatch, df, project_intent=None):
    monkeypatch.setattr(
        full_audit,
        "get_file_bytes",
        lambda _file_id: df.to_csv(index=False).encode("utf-8"),
    )
    monkeypatch.setattr(full_audit, "ingest_dataset", lambda *_args: None)
    monkeypatch.setattr(text_service, "get_embedding_model", lambda: _DeterministicEmbeddingModel())
    return asyncio.run(
        full_audit.run_full_dataset_audit(
            FullAuditRequest(
                file_id="phase0-test",
                label_column="label",
                text_column="text",
                project_intent=project_intent,
            ),
            BackgroundTasks(),
        )
    )


def test_full_audit_random_labels_are_reported_as_unlearnable(monkeypatch):
    rng = np.random.default_rng(42)
    df = pd.DataFrame(
        {
            "text": [f"random sample {index}" for index in range(600)],
            "label": rng.integers(0, 2, size=600),
        }
    )

    report = _run_full_audit(monkeypatch, df)

    assert report.check_status["label_noise"] == "completed"
    assert report.score_breakdown["label_noise"] == 30


def test_full_audit_with_all_text_checks_failed_has_incomplete_grade(monkeypatch):
    def fail(*_args, **_kwargs):
        raise RuntimeError("expected test failure")

    monkeypatch.setattr(full_audit, "detect_semantic_inconsistencies", fail)
    monkeypatch.setattr(full_audit, "compute_label_noise_analysis", fail)
    monkeypatch.setattr(full_audit, "detect_spurious_correlations", fail)
    monkeypatch.setattr(full_audit, "compute_semantic_consistency_score", fail)
    df = pd.DataFrame(
        {
            "text": [f"class_{'a' if index % 2 == 0 else 'b'} sample {index}" for index in range(100)],
            "label": [index % 2 for index in range(100)],
        }
    )

    report = _run_full_audit(monkeypatch, df)

    assert set(report.check_status[key] for key in (
        "semantic_inconsistencies",
        "label_noise_issues",
        "spurious_correlations",
        "semantic_consistency",
        "label_noise",
    )) == {"failed"}
    assert report.grade == "Incomplete"
    assert report.grade != "A"
    assert report.score_breakdown["label_noise"] is None
    assert report.score_breakdown["semantic_consistency"] is None
    assert report.check_confidence["label_noise"].level == "unavailable"


def test_full_audit_exposes_reason_for_skipped_duplicate_safe_label_noise(monkeypatch):
    reason = "No duplicate-safe stratified cross-validation split is possible with 2 groups."

    async def skipped_text_checks(*_args):
        return (
            [],
            [],
            {},
            100.0,
            None,
            {
                "semantic_inconsistencies": "completed",
                "label_noise_issues": "skipped",
                "spurious_correlations": "completed",
                "semantic_consistency_score": "completed",
                "label_noise_score": "skipped",
                "text_duplicate_analysis": "completed",
                "train_test_leakage": "skipped",
            },
            {"training_rows": 100, "test_rows": 0},
            {
                "label_noise_issues": reason,
                "label_noise_score": reason,
            },
        )

    monkeypatch.setattr(full_audit, "run_text_audits_parallel", skipped_text_checks)
    df = pd.DataFrame(
        {
            "text": [f"example {index}" for index in range(100)],
            "label": [index % 2 for index in range(100)],
        }
    )

    report = _run_full_audit(monkeypatch, df)

    assert report.check_status["label_noise"] == "skipped"
    assert report.check_reasons["label_noise_score"] == reason
    assert reason in report.check_confidence["label_noise"].reason
    assert report.score_breakdown["label_noise"] is None


def test_full_audit_finds_ninety_percent_duplicates_despite_unique_ids(monkeypatch):
    unique_rows = [
        {"text": f"class_{'a' if index < 50 else 'b'} sample {index}", "label": index >= 50}
        for index in range(100)
    ]
    df = pd.DataFrame(
        [
            {"id": row_index, **unique_rows[row_index % len(unique_rows)]}
            for row_index in range(1_000)
        ]
    )

    report = _run_full_audit(monkeypatch, df)

    assert report.tabular_summary["duplicate_rows"]["count"] == 900


def test_full_audit_large_noisy_dataset_reports_per_check_sample_sizes(monkeypatch):
    rows = []
    for index in range(2_100):
        true_label = index % 2
        given_label = 1 - true_label if index % 10 == 0 else true_label
        rows.append(
            {
                "text": f"class_{'a' if true_label == 0 else 'b'} sample {index}",
                "label": given_label,
            }
        )
    df = pd.DataFrame(rows)

    report = _run_full_audit(monkeypatch, df, project_intent="classify samples")
    counts = report.text_summary["check_row_counts"]

    assert counts["semantic_inconsistencies"] == 2_100
    assert counts["label_noise_issues"] == 2_000
    assert counts["spurious_correlations"] == 2_100
    assert counts["semantic_consistency_score"] == 2_000
    assert counts["label_noise_score"] == 2_000
    assert counts["domain_relevance"] == 50
    assert report.text_summary["label_noise_checked_rows"] == 2_000
    assert report.score_breakdown["label_noise"] < 100


def test_skipped_optional_train_test_leakage_does_not_make_grade_incomplete():
    report = compute_health_score(
        _tabular_result(),
        {
            "row_count": 100,
            "label_noise_issues": [],
            "semantic_inconsistencies": [],
            "label_noise_score": 97.05,
            "semantic_consistency_score": 100.0,
            "check_status": {
                "semantic_inconsistencies": "completed",
                "label_noise_issues": "completed",
                "spurious_correlations": "completed",
                "semantic_consistency_score": "completed",
                "label_noise_score": "completed",
                "text_duplicate_analysis": "completed",
                "train_test_leakage": "skipped",
            },
        },
    )

    assert report["overall_score"] == 99.26
    assert report["grade"] == "A"


def test_failed_requested_train_test_leakage_makes_grade_incomplete():
    report = compute_health_score(
        _tabular_result(),
        {
            "row_count": 100,
            "label_noise_issues": [],
            "semantic_inconsistencies": [],
            "label_noise_score": 97.05,
            "semantic_consistency_score": 100.0,
            "check_status": {
                "semantic_inconsistencies": "completed",
                "label_noise_issues": "completed",
                "spurious_correlations": "completed",
                "semantic_consistency_score": "completed",
                "label_noise_score": "completed",
                "text_duplicate_analysis": "completed",
                "train_test_leakage": "failed",
            },
        },
    )

    assert report["grade"] == "Incomplete"


def test_full_audit_without_test_file_or_split_assigns_letter_grade(monkeypatch):
    df = pd.DataFrame(
        {
            "text": [f"class_{'a' if index % 2 == 0 else 'b'} sample {index}" for index in range(100)],
            "label": [index % 2 for index in range(100)],
        }
    )

    report = _run_full_audit(monkeypatch, df)

    assert report.check_status["train_test_leakage"] == "skipped"
    assert report.check_confidence["train_test_leakage"].level == "unavailable"
    assert report.grade != "Incomplete"
    assert report.grade in {"A", "B", "C", "D"}


def test_streaming_full_audit_emits_real_per_check_progress(monkeypatch):
    import json

    df = pd.DataFrame(
        {
            "text": [f"class_{'a' if index % 2 == 0 else 'b'} sample {index}" for index in range(100)],
            "label": [index % 2 for index in range(100)],
        }
    )
    monkeypatch.setattr(
        full_audit,
        "get_file_bytes",
        lambda _file_id: df.to_csv(index=False).encode("utf-8"),
    )
    monkeypatch.setattr(full_audit, "ingest_dataset", lambda *_args: None)
    monkeypatch.setattr(
        text_service,
        "get_embedding_model",
        lambda: _DeterministicEmbeddingModel(),
    )

    async def collect():
        response = await full_audit.audit_full_streaming(
            FullAuditRequest(
                file_id="stream-progress-test",
                label_column="label",
                text_column="text",
            ),
            BackgroundTasks(),
        )
        events = []
        async for chunk in response.body_iterator:
            if chunk.startswith("data: "):
                events.append(json.loads(chunk[6:].strip()))
        return events

    events = asyncio.run(collect())
    progress_values = [event["progress"] for event in events if event["stage"] == "text"]

    assert progress_values == [40, 50, 60, 70, 80]
    assert events[-1]["stage"] == "complete"
    assert events[-1]["progress"] == 100
    assert events[0]["progress"] < 30
    all_progress = [event["progress"] for event in events]
    assert all_progress == sorted(all_progress)


def test_failed_domain_relevance_makes_grade_incomplete():
    base_text = {
        "row_count": 100,
        "label_noise_issues": [],
        "semantic_inconsistencies": [],
        "label_noise_score": 100.0,
        "semantic_consistency_score": 100.0,
        "check_status": {
            "semantic_inconsistencies": "completed",
            "label_noise_issues": "completed",
            "spurious_correlations": "completed",
            "semantic_consistency_score": "completed",
            "label_noise_score": "completed",
            "text_duplicate_analysis": "completed",
            "train_test_leakage": "skipped",
        },
    }

    skipped = compute_health_score(_tabular_result(), {**base_text, "domain_check_status": "skipped"})
    failed = compute_health_score(_tabular_result(), {**base_text, "domain_check_status": "failed"})

    assert skipped["grade"] == "A"
    assert failed["grade"] == "Incomplete"
