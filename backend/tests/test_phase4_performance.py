import asyncio
import io
import sys
import threading
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi import HTTPException
from scipy.sparse import csr_matrix
from starlette.datastructures import UploadFile

sys.path.insert(0, str(Path(__file__).parents[1]))

from routers import full_audit, tabular, text
from services import text_service
import storage


class _CountingEmbeddingModel:
    def __init__(self):
        self.encoded_batches = []

    def encode(self, texts, convert_to_numpy=True):
        values = list(texts)
        self.encoded_batches.append(values)
        return np.asarray([[len(value), 1.0] for value in values], dtype=float)


def test_audit_embedding_cache_encodes_each_unique_text_once(monkeypatch):
    model = _CountingEmbeddingModel()
    monkeypatch.setattr(text_service, "get_embedding_model", lambda: model)
    cache = text_service.AuditEmbeddingCache()

    first = cache.encode(["alpha", "beta", "alpha"])
    second = cache.encode(["beta", "gamma", "alpha"])

    assert model.encoded_batches == [["alpha", "beta"], ["gamma"]]
    assert first[0].tolist() == first[2].tolist()
    assert second[0].tolist() == first[1].tolist()


def test_full_audit_runs_one_combined_label_noise_analysis(monkeypatch):
    label_calls = []
    issues = [{"idx": 3, "given_label": "billing"}]

    def label_analysis(_df, _text_col, _label_col, embedding_cache=None):
        label_calls.append(embedding_cache)
        return issues, 88.0

    monkeypatch.setattr(full_audit, "compute_label_noise_analysis", label_analysis)
    monkeypatch.setattr(
        full_audit,
        "detect_semantic_inconsistencies",
        lambda *_args, **_kwargs: [],
    )
    monkeypatch.setattr(full_audit, "detect_spurious_correlations", lambda *_args: {})
    monkeypatch.setattr(
        full_audit,
        "compute_semantic_consistency_score",
        lambda *_args, **_kwargs: 100.0,
    )
    monkeypatch.setattr(
        full_audit,
        "detect_text_duplicates",
        lambda *_args, **_kwargs: {"train_test_leakage": None},
    )

    result = asyncio.run(
        full_audit.run_text_audits_parallel(
            pd.DataFrame({"text": ["a", "b"], "label": [0, 1]}),
            "text",
            "label",
        )
    )

    assert len(label_calls) == 1
    assert label_calls[0] is not None
    assert result[1] == issues
    assert result[4] == 88.0
    assert result[5]["label_noise_issues"] == "completed"
    assert result[5]["label_noise_score"] == "completed"


def test_spurious_token_analysis_keeps_large_vocabulary_sparse(monkeypatch):
    rows = [
        " ".join(f"alpha_token_{index:04d}" for index in range(1_200)),
        " ".join(f"alpha_token_{index:04d}" for index in range(1_200)),
        " ".join(f"beta_token_{index:04d}" for index in range(1_200)),
        " ".join(f"beta_token_{index:04d}" for index in range(1_200)),
    ]
    frame = pd.DataFrame({"text": rows, "label": ["alpha", "alpha", "beta", "beta"]})

    original_toarray = csr_matrix.toarray

    def reject_dense_document_matrix(matrix, *_args, **_kwargs):
        if matrix.shape[1] > 100:
            pytest.fail("spurious-token analysis densified its document-term matrix")
        return original_toarray(matrix, *_args, **_kwargs)

    monkeypatch.setattr(csr_matrix, "toarray", reject_dense_document_matrix)

    result = text_service.detect_spurious_correlations(frame, "text", "label")

    assert len(result["alpha"]) == 10
    assert len(result["beta"]) == 10
    assert all(item["token"].startswith("alpha_token_") for item in result["alpha"])
    assert all(item["token"].startswith("beta_token_") for item in result["beta"])


def test_upload_size_limit_returns_http_413(monkeypatch):
    monkeypatch.setattr(tabular, "get_max_upload_size_bytes", lambda: 5)

    with pytest.raises(HTTPException) as error:
        asyncio.run(
            tabular.upload_csv(
                UploadFile(filename="dataset.csv", file=io.BytesIO(b"a,b\n1,2\n"))
            )
        )

    assert error.value.status_code == 413


def test_expiration_waits_for_active_audit_then_removes_search_index(monkeypatch):
    clock = [100.0]
    removed_indexes = []
    monkeypatch.setattr(storage, "_now", lambda: clock[0])
    monkeypatch.setattr(storage, "_store", {})
    monkeypatch.setattr(storage, "_pending_index_cleanup", set())
    monkeypatch.setattr(storage, "_index_expirer", removed_indexes.append)
    monkeypatch.setenv("UPLOAD_TTL_SECONDS", "10")
    file_id = storage.store_file_bytes(b"text,label\nsample,A\n")

    with storage.lease_file_ids([file_id]):
        clock[0] = 120.0
        assert storage.expire_old_uploads() == []

    assert file_id not in storage._store
    assert removed_indexes == [file_id]


def test_text_checks_run_outside_the_async_event_loop(monkeypatch):
    worker_thread_ids = []
    monkeypatch.setattr(text, "get_file_bytes", lambda _file_id: b"text,label\na,A\nb,B\n")
    monkeypatch.setattr(
        text,
        "detect_semantic_inconsistencies",
        lambda *_args, **_kwargs: [],
    )
    monkeypatch.setattr(
        text,
        "detect_label_noise",
        lambda *_args, **_kwargs: [],
    )

    def spurious_check(*_args):
        worker_thread_ids.append(threading.get_ident())
        return {}

    monkeypatch.setattr(text, "detect_spurious_correlations", spurious_check)
    monkeypatch.setattr(text, "detect_text_duplicates", lambda *_args, **_kwargs: None)
    event_loop_thread_id = threading.get_ident()

    asyncio.run(
        text.audit_text(
            text.TextAuditRequest(
                file_id="thread-check",
                text_column="text",
                label_column="label",
            )
        )
    )

    assert worker_thread_ids
    assert worker_thread_ids[0] != event_loop_thread_id
