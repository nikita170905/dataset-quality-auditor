from __future__ import annotations

import logging
import math
import re
from collections import Counter
from typing import Any

import numpy as np
import pandas as pd
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

from services.text_service import AuditEmbeddingCache, get_embedding_model, get_reranker
from storage import (
    get_file_bytes,
    lease_file_ids,
    register_index_expirer,
)

logger = logging.getLogger(__name__)

qdrant_client = QdrantClient(":memory:")
_bm25_indexes: dict[str, dict[str, Any]] = {}

# Calibrated conservatively from real IMDB Dataset.csv (508 rows) probes:
# true matches had reranker logits +0.75 to +6.77; off-topic queries <= -9.65.
MIN_RERANK_LOGIT = -5.5
MIN_COSINE_SCORE = 0.25
BM25_K1 = 1.5
BM25_B = 0.75


def _tokenize_bm25(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", str(text).lower())


def _build_bm25_index(
    row_indices: list[int],
    texts: list[str],
    embed_texts: list[str],
) -> dict[str, Any]:
    doc_freqs: list[Counter[str]] = []
    doc_lengths: list[int] = []
    df_counts: Counter[str] = Counter()
    for content in embed_texts:
        tokens = _tokenize_bm25(content)
        counts = Counter(tokens)
        doc_freqs.append(counts)
        doc_lengths.append(len(tokens))
        for term in counts:
            df_counts[term] += 1
    total_docs = len(embed_texts)
    avgdl = (sum(doc_lengths) / total_docs) if total_docs else 0.0
    return {
        "row_indices": row_indices,
        "texts": texts,
        "embed_texts": embed_texts,
        "doc_freqs": doc_freqs,
        "doc_lengths": doc_lengths,
        "df_counts": df_counts,
        "total_docs": total_docs,
        "avgdl": avgdl,
    }


def _bm25_candidates(file_id: str, query: str, limit: int) -> list[dict[str, Any]]:
    index = _bm25_indexes.get(file_id)
    if not index or index["total_docs"] == 0 or index["avgdl"] <= 0:
        return []
    query_tokens = _tokenize_bm25(query)
    if not query_tokens:
        return []

    total_docs = index["total_docs"]
    avgdl = index["avgdl"]
    df_counts = index["df_counts"]
    scored: list[tuple[float, int]] = []
    for position, counts in enumerate(index["doc_freqs"]):
        doc_len = index["doc_lengths"][position]
        if doc_len == 0:
            continue
        score = 0.0
        for token in query_tokens:
            tf = counts.get(token, 0)
            if tf == 0:
                continue
            df = df_counts.get(token, 0)
            idf = math.log(1.0 + (total_docs - df + 0.5) / (df + 0.5))
            denom = tf + BM25_K1 * (1.0 - BM25_B + BM25_B * (doc_len / avgdl))
            score += idf * (tf * (BM25_K1 + 1.0)) / denom
        if score > 0.0:
            scored.append((score, position))

    scored.sort(key=lambda item: item[0], reverse=True)
    return [
        {
            "text": index["texts"][position],
            "score": round(float(score), 4),
            "row_index": int(index["row_indices"][position]),
            "rerank_text": index["embed_texts"][position],
        }
        for score, position in scored[:limit]
    ]


def _collection_name(file_id: str) -> str:
    return file_id


def ingest_dataset(
    df: pd.DataFrame,
    file_id: str,
    text_column: str | None,
    label_column: str | None = None,
    embedding_cache: AuditEmbeddingCache | None = None,
) -> None:
    with lease_file_ids([file_id]):
        if get_file_bytes(file_id) is None:
            logger.info("Skipping search indexing for expired upload %s.", file_id)
            return
        _ingest_dataset(df, file_id, text_column, label_column, embedding_cache)


def _ingest_dataset(
    df: pd.DataFrame,
    file_id: str,
    text_column: str | None,
    label_column: str | None,
    embedding_cache: AuditEmbeddingCache | None,
) -> None:
    """Embed a dataset text column into an in-memory Qdrant collection."""
    if not text_column or text_column not in df.columns:
        feature_columns = [column for column in df.columns if column != label_column]
        source_columns = feature_columns or list(df.columns)
        if not source_columns:
            logger.info("Skipping RAG ingestion: dataset has no columns.")
            return
        text_rows = df[source_columns].apply(
            lambda row: " | ".join(
                f"{column}: {value}"
                for column, value in row.items()
                if pd.notna(value) and str(value).strip()
            ),
            axis=1,
        )
    else:
        text_rows = df[text_column].dropna().astype(str)
        text_rows = text_rows[text_rows.str.strip() != ""]

    text_rows = text_rows[text_rows.str.strip() != ""]
    if text_rows.empty:
        logger.info("Skipping RAG ingestion: text column %r has no usable rows.", text_column)
        return

    # Index "label: value | text" so questions like "negative reviews" or
    # "Iris-setosa" can match the label too. The stored/displayed text stays the
    # original row text.
    label_series = df[label_column] if label_column and label_column in df.columns else None

    def _labeled(index, text):
        if label_series is None:
            return text
        value = label_series.get(index)
        return text if value is None or pd.isna(value) else f"{label_column}: {value} | {text}"

    embed_texts = [_labeled(i, t) for i, t in zip(text_rows.index, text_rows.tolist())]
    if embedding_cache is None:
        embeddings = get_embedding_model().encode(embed_texts, convert_to_numpy=True)
    else:
        embeddings = embedding_cache.encode(embed_texts)
    collection_name = _collection_name(file_id)

    if qdrant_client.collection_exists(collection_name):
        qdrant_client.delete_collection(collection_name)

    qdrant_client.create_collection(
        collection_name=collection_name,
        vectors_config=VectorParams(size=int(embeddings.shape[1]), distance=Distance.COSINE),
    )

    points = [
        PointStruct(
            id=int(row_index),
            vector=embedding.tolist(),
            payload={"row_index": int(row_index), "text": text, "embed_text": embed_text},
        )
        for row_index, text, embed_text, embedding in zip(
            text_rows.index, text_rows.tolist(), embed_texts, embeddings
        )
    ]
    qdrant_client.upsert(collection_name=collection_name, points=points)
    _bm25_indexes[collection_name] = _build_bm25_index(
        [int(row_index) for row_index in text_rows.index],
        text_rows.tolist(),
        embed_texts,
    )
    logger.info("Indexed %d rows for dataset %s.", len(points), file_id)


def delete_dataset_index(file_id: str) -> None:
    """Delete the in-memory search collection and BM25 index for an expired upload."""
    collection_name = _collection_name(file_id)
    _bm25_indexes.pop(collection_name, None)
    if qdrant_client.collection_exists(collection_name):
        qdrant_client.delete_collection(collection_name)


def search_dataset(file_id: str, query: str, top_k: int = 5) -> list[dict[str, Any]]:
    """Return the closest indexed dataset rows using hybrid dense + BM25 search and reranking."""
    collection_name = _collection_name(file_id)
    if not qdrant_client.collection_exists(collection_name):
        return []

    query_text = query.strip()
    if not query_text:
        return []

    pool_limit = max(top_k * 4, 20)
    query_vector = get_embedding_model().encode([query_text], convert_to_numpy=True)[0].tolist()
    results = qdrant_client.query_points(
        collection_name=collection_name,
        query=query_vector,
        limit=pool_limit,
        with_payload=True,
    ).points

    dense_candidates = [
        {
            "text": str((result.payload or {}).get("text", "")),
            "score": round(float(result.score), 4),
            "row_index": int((result.payload or {}).get("row_index", result.id)),
            "rerank_text": str((result.payload or {}).get("embed_text") or (result.payload or {}).get("text", "")),
        }
        for result in results
    ]

    # Hybrid pool: merge dense vector matches with exact-term BM25 matches.
    seen_rows: set[int] = set()
    candidates: list[dict[str, Any]] = []
    for candidate in (*dense_candidates, *_bm25_candidates(collection_name, query_text, pool_limit)):
        row_index = candidate["row_index"]
        if row_index in seen_rows:
            continue
        seen_rows.add(row_index)
        candidates.append(candidate)

    reranker = get_reranker()
    if reranker and candidates:
        pairs = [(query_text, candidate["rerank_text"]) for candidate in candidates]
        rerank_scores = np.asarray(reranker.predict(pairs, show_progress_bar=False), dtype=float)
        order = [
            int(position)
            for position in np.argsort(-rerank_scores)
            if float(rerank_scores[position]) >= MIN_RERANK_LOGIT
        ]
        if not order:
            return []

        # The ms-marco CrossEncoder returns raw logits that are strongly negative
        # for command-style queries, so sigmoid(logit) rounds to 0.0000 for every
        # row. Rank by the raw logit, filter weak off-topic matches above, and
        # display a relative 0-1 score (best match in this result set = 1.0).
        kept_scores = [float(rerank_scores[position]) for position in order]
        low, high = min(kept_scores), max(kept_scores)
        span = high - low
        reranked = []
        for position in order:
            candidate = dict(candidates[position])
            if len(order) == 1:
                candidate["score"] = 1.0
            elif span > 1e-9:
                candidate["score"] = round((float(rerank_scores[position]) - low) / span, 4)
            reranked.append(candidate)
        candidates = reranked
    else:
        candidates = [
            candidate
            for candidate in dense_candidates
            if float(candidate["score"]) >= MIN_COSINE_SCORE
        ]

    return [{k: v for k, v in c.items() if k != "rerank_text"} for c in candidates[:top_k]]


register_index_expirer(delete_dataset_index)