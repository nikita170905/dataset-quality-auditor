import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parents[1]))

from services import rag_service
from storage import store_file_bytes


class _FakeEmbedder:
    def encode(self, texts, convert_to_numpy=True):
        vectors = []
        for text in texts:
            value = str(text).lower()
            if "waco" in value:
                vectors.append([1.0, 0.0, 0.0])
            elif "cake" in value:
                vectors.append([0.0, 0.0, 1.0])
            else:
                vectors.append([0.0, 1.0, 0.0])
        return np.asarray(vectors, dtype=float)


class _FakeReranker:
    def __init__(self, scores_by_substring):
        self.scores_by_substring = scores_by_substring

    def predict(self, pairs, show_progress_bar=False):
        scores = []
        for _query, doc in pairs:
            lower = doc.lower()
            matched = next(
                (score for key, score in self.scores_by_substring.items() if key in lower),
                -10.0,
            )
            scores.append(matched)
        return np.asarray(scores, dtype=float)


def test_hybrid_bm25_rescues_exact_term_and_filters_off_topic(monkeypatch):
    monkeypatch.setattr(rag_service, "get_embedding_model", lambda: _FakeEmbedder())
    monkeypatch.setattr(
        rag_service,
        "get_reranker",
        lambda: _FakeReranker({"raretoken99": 3.5}),
    )

    df = pd.DataFrame(
        {
            "review": [
                "ordinary film review number one",
                "another ordinary movie note",
                "contains raretoken99 documentary fact",
            ],
            "sentiment": ["positive", "negative", "positive"],
        }
    )
    file_id = store_file_bytes(df.to_csv(index=False).encode("utf-8"))
    rag_service.ingest_dataset(df, file_id, "review", "sentiment")

    hits = rag_service.search_dataset(file_id, "raretoken99", top_k=5)
    assert len(hits) == 1
    assert hits[0]["row_index"] == 2
    assert hits[0]["score"] == 1.0

    monkeypatch.setattr(rag_service, "get_reranker", lambda: _FakeReranker({}))
    off_topic = rag_service.search_dataset(file_id, "chocolate cake", top_k=5)
    assert off_topic == []

    rag_service.delete_dataset_index(file_id)
    assert file_id not in rag_service._bm25_indexes


def test_cosine_cutoff_filters_weak_matches_without_reranker(monkeypatch):
    monkeypatch.setattr(rag_service, "get_embedding_model", lambda: _FakeEmbedder())
    monkeypatch.setattr(rag_service, "get_reranker", lambda: None)

    df = pd.DataFrame(
        {
            "review": ["ordinary film review", "waco siege documentary"],
            "sentiment": ["positive", "positive"],
        }
    )
    file_id = store_file_bytes(df.to_csv(index=False).encode("utf-8"))
    rag_service.ingest_dataset(df, file_id, "review", "sentiment")

    hits = rag_service.search_dataset(file_id, "chocolate cake", top_k=5)
    assert hits == []

    rag_service.delete_dataset_index(file_id)
