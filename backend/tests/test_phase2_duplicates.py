import asyncio
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi import BackgroundTasks, HTTPException

sys.path.insert(0, str(Path(__file__).parents[1]))

from routers import full_audit, text
from schemas.tabular_schemas import FullAuditRequest, TextAuditRequest
from services import text_service


class _TextVectorModel:
    def encode(self, texts, convert_to_numpy=True):
        vectors = {
            "Exact duplicate": [1.0, 0.0, 0.0, 0.0],
            "hello world": [0.0, 1.0, 0.0, 0.0],
            "  Hello   world  ": [0.0, 1.0, 0.0, 0.0],
            "A quick fox leaps over the dog": [0.0, 0.0, 1.0, 0.0],
            "A fox jumps over a dog quickly": [0.0, 0.1, 1.0, 0.0],
            "The dog slept in the yard": [0.5, 0.5, 0.707, 0.0],
            "HELLO WORLD": [0.0, 1.0, 0.0, 0.0],
            "The dog quickly jumped over a fox": [0.0, 0.05, 1.0, 0.0],
            "train only": [0.0, 0.0, 0.0, 1.0],
            "shared": [1.0, 0.0, 0.0, 0.0],
        }
        return np.asarray([vectors[text] for text in texts], dtype=float)


def test_reports_exact_normalized_and_embedding_duplicates_separately(monkeypatch):
    monkeypatch.setattr(
        text_service,
        "get_embedding_model",
        lambda: _TextVectorModel(),
    )
    train = pd.DataFrame(
        {
            "text": [
                "Exact duplicate",
                "Exact duplicate",
                "hello world",
                "  Hello   world  ",
                "A quick fox leaps over the dog",
                "A fox jumps over a dog quickly",
                "The dog slept in the yard",
            ]
        }
    )
    test = pd.DataFrame(
        {
            "text": [
                "Exact duplicate",
                "HELLO WORLD",
                "The dog quickly jumped over a fox",
            ]
        }
    )

    report = text_service.detect_text_duplicates(train, "text", test, "text")

    assert report["train"]["exact_duplicates"]["pair_count"] == 1
    assert report["train"]["normalized_text_duplicates"]["pair_count"] == 1
    assert report["train"]["embedding_near_duplicates"]["pair_count"] == 1
    assert report["train_test_leakage"]["exact_duplicates"]["pair_count"] == 2
    assert report["train_test_leakage"]["normalized_text_duplicates"]["pair_count"] == 2
    assert report["train_test_leakage"]["embedding_near_duplicates"]["pair_count"] == 2
    assert report["train"]["duplicate_group_count"] == 3
    assert report["training_rows"] == len(train)
    assert report["test_rows"] == len(test)
    assert report["rows_removed"] == 0
    assert len(train) == 7


def test_duplicate_groups_never_cross_stratified_cv_folds():
    texts = []
    labels = []
    embeddings = []
    for label in (0, 1):
        for group in range(6):
            text = f"class {label} text {group}"
            texts.extend([text, f" {text.upper()} "])
            labels.extend([label, label])
            vector = np.eye(12, dtype=float)[label * 6 + group]
            embeddings.extend([vector, vector])

    labels = np.asarray(labels)
    embeddings = np.vstack(embeddings)
    groups = text_service.get_text_duplicate_group_ids(texts, embeddings)

    folds = text_service._cross_validation_splits(labels, groups)

    assert folds is not None
    for training_rows, validation_rows in folds:
        assert set(groups[training_rows]).isdisjoint(groups[validation_rows])


def test_label_noise_is_skipped_when_duplicate_groups_make_cv_impossible():
    labels = ["billing"] * 6 + ["technical_support"] * 6
    embeddings = np.vstack([np.eye(12, dtype=float)[index] for index in range(12)])
    groups = np.array([0] * 6 + [1] * 6)

    with pytest.raises(
        text_service.LabelNoiseCheckSkippedError,
        match="duplicate-safe stratified",
    ):
        text_service._out_of_fold_label_quality(
            embeddings,
            labels,
            groups=groups,
        )


def test_split_column_limits_training_checks_and_reports_test_leakage(monkeypatch):
    monkeypatch.setattr(
        text,
        "get_file_bytes",
        lambda _file_id: b"text,label,split\nshared,A,train\ntrain only,B,train\nshared,A,test\n",
    )
    monkeypatch.setattr(text, "detect_semantic_inconsistencies", lambda *_args, **_kwargs: [])
    captured_training_sizes = []
    monkeypatch.setattr(
        text,
        "detect_label_noise",
        lambda df, *_args, **_kwargs: captured_training_sizes.append(len(df)) or [],
    )
    monkeypatch.setattr(text, "detect_spurious_correlations", lambda *_args: {})
    monkeypatch.setattr(
        text_service,
        "get_embedding_model",
        lambda: _TextVectorModel(),
    )

    response = asyncio.run(
        text.audit_text(
            TextAuditRequest(
                file_id="train-test",
                text_column="text",
                label_column="label",
                split_column="split",
            )
        )
    )

    assert captured_training_sizes == [2]
    assert response.row_count == 3
    assert response.training_row_count == 2
    assert response.train_test_leakage["exact_duplicates"]["pair_count"] == 1
    assert response.check_status["train_test_leakage"] == "completed"
    assert response.check_confidence["label_noise_issues"].level in {
        "high",
        "medium",
        "low",
    }
    assert response.check_confidence["label_noise_issues"].class_count == 2
    assert response.duplicate_analysis["rows_removed"] == 0


def test_text_endpoint_exposes_skipped_label_noise_reason(monkeypatch):
    reason = "No duplicate-safe stratified cross-validation split is possible."
    monkeypatch.setattr(
        text,
        "get_file_bytes",
        lambda _file_id: b"text,label\nbilling a,billing\nsupport a,support\n",
    )
    monkeypatch.setattr(text, "detect_semantic_inconsistencies", lambda *_args, **_kwargs: [])

    def skip_label_noise(*_args, **_kwargs):
        raise text_service.LabelNoiseCheckSkippedError(reason)

    monkeypatch.setattr(text, "detect_label_noise", skip_label_noise)
    monkeypatch.setattr(text, "detect_spurious_correlations", lambda *_args: {})
    monkeypatch.setattr(
        text,
        "detect_text_duplicates",
        lambda *_args, **_kwargs: {
            "training_rows": 2,
            "test_rows": 0,
            "train_test_leakage": None,
        },
    )

    response = asyncio.run(
        text.audit_text(
            TextAuditRequest(
                file_id="skipped-label-noise",
                text_column="text",
                label_column="label",
            )
        )
    )

    assert response.check_status["label_noise_issues"] == "skipped"
    assert response.check_reasons["label_noise_issues"] == reason
    assert reason in response.check_confidence["label_noise_issues"].reason


def test_full_audit_includes_split_leakage_summary(monkeypatch):
    frame = pd.DataFrame(
        {
            "text": ["shared", "train only", "shared"],
            "label": ["A", "B", "A"],
            "split": ["train", "train", "test"],
        }
    )
    monkeypatch.setattr(
        full_audit,
        "get_file_bytes",
        lambda _file_id: frame.to_csv(index=False).encode("utf-8"),
    )
    monkeypatch.setattr(full_audit, "ingest_dataset", lambda *_args: None)
    monkeypatch.setattr(
        text_service,
        "get_embedding_model",
        lambda: _TextVectorModel(),
    )

    report = asyncio.run(
        full_audit.run_full_dataset_audit(
            FullAuditRequest(
                file_id="full-split",
                label_column="label",
                text_column="text",
                split_column="split",
            ),
            BackgroundTasks(),
        )
    )

    assert report.text_summary["row_count"] == 3
    assert report.text_summary["training_row_count"] == 2
    assert report.text_summary["train_test_leakage"]["exact_duplicates"]["pair_count"] == 1
    assert report.check_status["train_test_leakage"] == "completed"


def test_split_values_must_produce_both_sides():
    frame = pd.DataFrame({"text": ["a", "b"], "split": ["train", "train"]})

    with pytest.raises(ValueError, match="both"):
        text_service.resolve_train_test_frames(frame, split_column="split")


def test_test_file_and_split_column_are_mutually_exclusive(monkeypatch):
    monkeypatch.setattr(text, "get_file_bytes", lambda _file_id: b"text,label,split\na,A,train\n")

    with pytest.raises(HTTPException) as error:
        asyncio.run(
            text.audit_text(
                TextAuditRequest(
                    file_id="train",
                    text_column="text",
                    label_column="label",
                    test_file_id="test",
                    split_column="split",
                )
            )
        )

    assert error.value.status_code == 400
