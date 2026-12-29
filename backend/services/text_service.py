from __future__ import annotations

import logging
import re
import unicodedata
import heapq
from itertools import combinations, product
from threading import RLock
from typing import Dict, List

import numpy as np
import pandas as pd
from sentence_transformers import CrossEncoder, SentenceTransformer
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.feature_selection import chi2
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, cross_val_predict
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import normalize

logger = logging.getLogger(__name__)

SEMANTIC_MAX_ROWS = 5000
LABEL_NOISE_MAX_ROWS = 2000
TEXT_SCORE_MAX_ROWS = 2000
DOMAIN_SAMPLE_SIZE = 50
EMBEDDING_DUPLICATE_SIMILARITY = 0.92
EMBEDDING_DUPLICATE_MAX_EXAMPLES = 50
EMBEDDING_DUPLICATE_RADIUS = 1.0 - EMBEDDING_DUPLICATE_SIMILARITY
EMBEDDING_QUERY_BATCH_SIZE = 16


class LabelNoiseCheckSkippedError(ValueError):
    """Raised when a duplicate-safe out-of-fold label-noise check cannot run."""


# Module-level thread-safe singleton state memory indicators
_model: SentenceTransformer | None = None
_reranker: CrossEncoder | None = None


def get_embedding_model() -> SentenceTransformer:
    """Returns a cached singleton instance of the embedding model.

    Initializes once on first call, reuses on all subsequent calls.
    Never re-downloads or re-loads weights mid-session.
    
    Returns:
        SentenceTransformer: Pre-loaded all-MiniLM-L6-v2 vectorization instance.
    """
    global _model
    if _model is None:
        logger.info("Initializing SentenceTransformer model (first load)...")
        _model = SentenceTransformer('all-MiniLM-L6-v2')
        logger.info("Model loaded and cached seamlessly in memory.")
    return _model


class AuditEmbeddingCache:
    """Cache embeddings by exact text for the lifetime of one audit."""

    def __init__(self) -> None:
        self._vectors: dict[str, np.ndarray] = {}
        self._lock = RLock()

    def encode(self, texts: list[str]) -> np.ndarray:
        values = [str(text) for text in texts]
        with self._lock:
            missing = list(dict.fromkeys(text for text in values if text not in self._vectors))
            if missing:
                encoded = get_embedding_model().encode(missing, convert_to_numpy=True)
                if len(encoded) != len(missing):
                    raise ValueError("Embedding model returned an unexpected number of vectors")
                self._vectors.update(
                    (text, np.asarray(vector))
                    for text, vector in zip(missing, encoded)
                )
            if not values:
                return np.empty((0, 0), dtype=float)
            return np.stack([self._vectors[text] for text in values])


def _encode_texts(
    texts: list[str],
    embedding_cache: AuditEmbeddingCache | None = None,
) -> np.ndarray:
    if embedding_cache is not None:
        return embedding_cache.encode(texts)
    return get_embedding_model().encode(texts, convert_to_numpy=True)


def _normalize_duplicate_text(text: str) -> str:
    normalized = unicodedata.normalize("NFKC", str(text)).casefold()
    return " ".join(normalized.split())


def _row_index_value(value: object) -> int | str:
    if isinstance(value, (int, np.integer)):
        return int(value)
    return str(value)


def _iter_radius_neighbors(
    neighbor_index: NearestNeighbors,
    features: np.ndarray,
    radius: float,
):
    for batch_start in range(0, len(features), EMBEDDING_QUERY_BATCH_SIZE):
        batch_stop = min(batch_start + EMBEDDING_QUERY_BATCH_SIZE, len(features))
        distances, neighbors = neighbor_index.radius_neighbors(
            features[batch_start:batch_stop],
            radius=radius,
            return_distance=True,
            sort_results=True,
        )
        for batch_offset, (batch_distances, batch_neighbors) in enumerate(
            zip(distances, neighbors)
        ):
            yield batch_start + batch_offset, batch_distances, batch_neighbors


def _build_duplicate_index(
    texts: list[str],
    embeddings: np.ndarray,
    sides: np.ndarray,
    row_indices: list[object],
    similarity_threshold: float = EMBEDDING_DUPLICATE_SIMILARITY,
) -> tuple[dict[str, dict], np.ndarray]:
    if not (len(texts) == len(embeddings) == len(sides) == len(row_indices)):
        raise ValueError("Text, embedding, side, and row-index counts must match")
    if not 0.0 < similarity_threshold <= 1.0:
        raise ValueError("Embedding duplicate threshold must be in (0, 1]")

    normalized_texts = [_normalize_duplicate_text(text) for text in texts]
    parent = list(range(len(texts)))

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def union(first: int, second: int) -> None:
        first_root = find(first)
        second_root = find(second)
        if first_root != second_root:
            parent[second_root] = first_root

    def add_bucket_report(
        bucket_map: dict[str, list[int]],
        exclude_same_text: bool,
    ) -> tuple[dict, dict]:
        train_pair_count = 0
        cross_pair_count = 0
        train_group_count = 0
        cross_group_count = 0
        train_examples: list[dict] = []
        cross_examples: list[dict] = []

        for bucket in bucket_map.values():
            for index in bucket[1:]:
                union(bucket[0], index)

            train_rows = [index for index in bucket if sides[index] == 0]
            test_rows = [index for index in bucket if sides[index] == 1]
            train_by_text: dict[str, list[int]] = {}
            test_by_text: dict[str, list[int]] = {}
            for index in train_rows:
                train_by_text.setdefault(texts[index], []).append(index)
            for index in test_rows:
                test_by_text.setdefault(texts[index], []).append(index)

            if exclude_same_text:
                train_groups = list(train_by_text.values())
                train_pair_count += sum(
                    len(left) * len(right)
                    for left, right in combinations(train_groups, 2)
                )
                bucket_cross_count = sum(
                    len(train_group) * len(test_group)
                    for train_text, train_group in train_by_text.items()
                    for test_text, test_group in test_by_text.items()
                    if train_text != test_text
                )
                cross_pair_count += bucket_cross_count
                train_group_count += int(len(train_groups) > 1)
                cross_group_count += int(bucket_cross_count > 0)
                train_pair_iter = (
                    (first, second)
                    for first_group, second_group in combinations(train_groups, 2)
                    for first, second in product(first_group, second_group)
                )
                cross_pair_iter = (
                    (train_index, test_index)
                    for train_text, train_group in train_by_text.items()
                    for test_text, test_group in test_by_text.items()
                    if train_text != test_text
                    for train_index, test_index in product(train_group, test_group)
                )
            else:
                train_pair_count += len(train_rows) * (len(train_rows) - 1) // 2
                cross_count = len(train_rows) * len(test_rows)
                cross_pair_count += cross_count
                train_group_count += int(len(train_rows) > 1)
                cross_group_count += int(cross_count > 0)
                train_pair_iter = combinations(train_rows, 2)
                cross_pair_iter = product(train_rows, test_rows)

            for first, second in train_pair_iter:
                if len(train_examples) >= EMBEDDING_DUPLICATE_MAX_EXAMPLES:
                    break
                train_examples.append(
                    {
                        "row_index_1": _row_index_value(row_indices[first]),
                        "row_index_2": _row_index_value(row_indices[second]),
                    }
                )
            for first, second in cross_pair_iter:
                if len(cross_examples) >= EMBEDDING_DUPLICATE_MAX_EXAMPLES:
                    break
                cross_examples.append(
                    {
                        "train_row_index": _row_index_value(row_indices[first]),
                        "test_row_index": _row_index_value(row_indices[second]),
                    }
                )

        train_result = {
            "pair_count": train_pair_count,
            "group_count": train_group_count,
            "examples": train_examples,
            "examples_truncated": train_pair_count > len(train_examples),
        }
        cross_result = {
            "pair_count": cross_pair_count,
            "group_count": cross_group_count,
            "examples": cross_examples,
            "examples_truncated": cross_pair_count > len(cross_examples),
        }
        return train_result, cross_result

    exact_buckets: dict[str, list[int]] = {}
    normalized_buckets: dict[str, list[int]] = {}
    for index, (text, normalized_text) in enumerate(zip(texts, normalized_texts)):
        exact_buckets.setdefault(text, []).append(index)
        normalized_buckets.setdefault(normalized_text, []).append(index)

    exact_train, exact_cross = add_bucket_report(exact_buckets, exclude_same_text=False)
    normalized_train, normalized_cross = add_bucket_report(
        normalized_buckets,
        exclude_same_text=True,
    )

    embedding_train_pair_count = 0
    embedding_cross_pair_count = 0
    embedding_train_nodes: set[int] = set()
    embedding_cross_train_nodes: set[int] = set()
    embedding_train_examples: list[dict] = []
    embedding_cross_examples: list[dict] = []
    if len(texts) > 1:
        features = normalize(embeddings)
        neighbor_index = NearestNeighbors(
            metric="cosine",
            algorithm="brute",
            n_jobs=1,
        ).fit(features)
        radius = 1.0 - similarity_threshold
        for index, distances, neighbors in _iter_radius_neighbors(
            neighbor_index,
            features,
            radius,
        ):
            for neighbor, distance in zip(neighbors, distances):
                neighbor_index_value = int(neighbor)
                if neighbor_index_value <= index:
                    continue
                if normalized_texts[index] == normalized_texts[neighbor_index_value]:
                    continue
                similarity = float(1.0 - distance)
                union(index, neighbor_index_value)
                if sides[index] == sides[neighbor_index_value] == 0:
                    embedding_train_pair_count += 1
                    embedding_train_nodes.update((index, neighbor_index_value))
                    if len(embedding_train_examples) < EMBEDDING_DUPLICATE_MAX_EXAMPLES:
                        embedding_train_examples.append(
                            {
                                "row_index_1": _row_index_value(row_indices[index]),
                                "row_index_2": _row_index_value(row_indices[neighbor_index_value]),
                                "similarity": round(similarity, 4),
                            }
                        )
                elif sides[index] != sides[neighbor_index_value]:
                    embedding_cross_pair_count += 1
                    train_index = index if sides[index] == 0 else neighbor_index_value
                    test_index = neighbor_index_value if sides[index] == 0 else index
                    embedding_cross_train_nodes.add(train_index)
                    if len(embedding_cross_examples) < EMBEDDING_DUPLICATE_MAX_EXAMPLES:
                        embedding_cross_examples.append(
                            {
                                "train_row_index": _row_index_value(row_indices[train_index]),
                                "test_row_index": _row_index_value(row_indices[test_index]),
                                "similarity": round(similarity, 4),
                            }
                        )

    embedding_train_roots = {
        find(index) for index in embedding_train_nodes
    }
    embedding_cross_roots = {
        find(index) for index in embedding_cross_train_nodes
    }
    embedding_train_summary = {
        "pair_count": embedding_train_pair_count,
        "group_count": len(embedding_train_roots),
        "examples": embedding_train_examples,
        "examples_truncated": embedding_train_pair_count > len(embedding_train_examples),
    }
    embedding_cross_summary = {
        "pair_count": embedding_cross_pair_count,
        "group_count": len(embedding_cross_roots),
        "examples": embedding_cross_examples,
        "examples_truncated": embedding_cross_pair_count > len(embedding_cross_examples),
    }

    train_groups: dict[int, list[int]] = {}
    for index, side in enumerate(sides):
        if side == 0:
            train_groups.setdefault(find(index), []).append(index)
    root_to_group = {
        root: group_id
        for group_id, root in enumerate(sorted(train_groups))
    }
    group_ids = np.arange(len(texts), dtype=int)
    for index, side in enumerate(sides):
        if side == 0:
            group_ids[index] = root_to_group[find(index)]

    train_duplicate_group_count = sum(
        len(indices) > 1 for indices in train_groups.values()
    )
    train_result = {
        "exact_duplicates": exact_train,
        "normalized_text_duplicates": normalized_train,
        "embedding_near_duplicates": embedding_train_summary,
        "duplicate_group_count": train_duplicate_group_count,
    }
    leakage_result = {
        "exact_duplicates": exact_cross,
        "normalized_text_duplicates": normalized_cross,
        "embedding_near_duplicates": embedding_cross_summary,
        "near_duplicate_similarity_threshold": similarity_threshold,
    }
    return {
        "train": train_result,
        "train_test_leakage": leakage_result,
        "near_duplicate_similarity_threshold": similarity_threshold,
    }, group_ids


def get_text_duplicate_group_ids(
    texts: list[str],
    embeddings: np.ndarray,
    similarity_threshold: float = EMBEDDING_DUPLICATE_SIMILARITY,
) -> np.ndarray:
    """Return duplicate-connected group IDs for leakage-safe cross-validation."""
    valid_positions = [
        index for index, text in enumerate(texts) if str(text).strip()
    ]
    group_ids = np.arange(len(texts), dtype=int) + len(texts)
    if not valid_positions:
        return group_ids

    report, valid_groups = _build_duplicate_index(
        [str(texts[index]) for index in valid_positions],
        embeddings[valid_positions],
        np.zeros(len(valid_positions), dtype=int),
        valid_positions,
        similarity_threshold,
    )
    del report
    for index, group_id in zip(valid_positions, valid_groups):
        group_ids[index] = group_id
    return group_ids


def detect_text_duplicates(
    df: pd.DataFrame,
    text_column: str,
    test_df: pd.DataFrame | None = None,
    test_text_column: str | None = None,
    embedding_cache: AuditEmbeddingCache | None = None,
) -> dict:
    """Report exact, normalized, and embedding duplicates without changing rows."""
    if text_column not in df.columns:
        raise ValueError(f"Missing text column '{text_column}'")
    if test_df is not None:
        test_text_column = test_text_column or text_column
        if test_text_column not in test_df.columns:
            raise ValueError(f"Missing test text column '{test_text_column}'")

    train_values = df[text_column].dropna().astype(str)
    train_values = train_values[train_values.str.strip() != ""]
    test_values = pd.Series(dtype=str)
    if test_df is not None:
        test_values = test_df[test_text_column].dropna().astype(str)
        test_values = test_values[test_values.str.strip() != ""]
        if test_values.empty:
            raise ValueError("No nonblank test text rows are available")
    if train_values.empty:
        raise ValueError("No nonblank training text rows are available")

    texts = train_values.tolist() + test_values.tolist()
    sides = np.concatenate(
        [
            np.zeros(len(train_values), dtype=int),
            np.ones(len(test_values), dtype=int),
        ]
    )
    indices = train_values.index.tolist() + test_values.index.tolist()
    embeddings = _encode_texts(texts, embedding_cache)
    report, _ = _build_duplicate_index(texts, embeddings, sides, indices)
    report["training_rows"] = len(train_values)
    report["test_rows"] = len(test_values)
    report["rows_removed"] = 0
    if test_df is None:
        report["train_test_leakage"] = None
    return report


def resolve_train_test_frames(
    df: pd.DataFrame,
    test_df: pd.DataFrame | None = None,
    split_column: str | None = None,
    train_split_value: str = "train",
    test_split_value: str = "test",
) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    if test_df is not None and split_column:
        raise ValueError("Provide either test_file_id or split_column, not both")
    if not split_column:
        return df, test_df
    if split_column not in df.columns:
        raise ValueError(f"Missing split column '{split_column}'")
    train_value = str(train_split_value).strip().casefold()
    test_value = str(test_split_value).strip().casefold()
    if not train_value or not test_value or train_value == test_value:
        raise ValueError("Train and test split values must be nonempty and different")

    split_values = df[split_column].astype("string").str.strip().str.casefold()
    train_df = df.loc[split_values == train_value].copy()
    heldout_df = df.loc[split_values == test_value].copy()
    if train_df.empty or heldout_df.empty:
        raise ValueError(
            f"Split column '{split_column}' must contain rows for both "
            f"'{train_split_value}' and '{test_split_value}'"
        )
    return train_df, heldout_df


def get_reranker() -> CrossEncoder | None:
    """Return the optional free local passage reranker, loaded on first search."""
    global _reranker
    if _reranker is None:
        try:
            logger.info("Initializing local semantic reranker (first search)...")
            _reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
        except Exception as exc:
            logger.warning("Semantic reranker unavailable; using embedding scores: %s", exc)
    return _reranker


def _stratified_sample(df: pd.DataFrame, label_col: str, max_rows: int) -> pd.DataFrame:
    """Returns a stratified sample preserving class proportions.
    
    Falls back to a standard random sample if group sizes are too small 
    or if stratification fails due to extreme skew.

    Args:
        df: Cleaned pandas DataFrame containing the target label column.
        label_col: Name of the column tracking categorical class distributions.
        max_rows: The absolute ceiling limit of indices allowed in the slice.

    Returns:
        pd.DataFrame: A proportion-retaining balanced snapshot of the dataset.
    """
    if len(df) <= max_rows:
        return df

    # Proportional per-group quotas, then sample each group independently.
    # Deliberately avoids groupby().apply(): under pandas 3.x it pushes the
    # grouping key out of the result frame, silently dropping the label
    # column and causing downstream KeyError crashes in the text audits.
    try:
        counts = df[label_col].value_counts()
        quotas = (counts * (max_rows / len(df))).astype(int)

        parts = []
        for label, quota in quotas.items():
            group = df[df[label_col] == label]
            # Keep at least one row of every class present in the data.
            take = min(max(1, int(quota)), len(group))
            if take > 0:
                parts.append(group.sample(n=take, random_state=42))
        sampled = pd.concat(parts)

        # Rounding can push the total a few rows over the cap; enforce it.
        if len(sampled) > max_rows:
            sampled = sampled.sample(n=max_rows, random_state=42)
    except Exception as exc:
        logger.warning(
            "Stratified sampling encountered an anomaly: %s. "
            "Falling back to uniform random sampling.",
            exc,
        )
        sampled = df.sample(n=max_rows, random_state=42)
    # Keep the ORIGINAL row index so reported idx values stay meaningful.
    return sampled.sort_index()


def _text_label_sample(
    df: pd.DataFrame,
    text_column: str,
    label_column: str,
    max_rows: int | None,
) -> pd.DataFrame:
    if text_column not in df.columns or label_column not in df.columns:
        raise ValueError("Text and label columns are required")

    df_clean = df[[text_column, label_column]].dropna().copy()
    if max_rows is not None and len(df_clean) > max_rows:
        df_clean = _stratified_sample(df_clean, label_column, max_rows)
    return df_clean


def detect_semantic_inconsistencies(
    df: pd.DataFrame,
    text_column: str,
    label_column: str,
    similarity_threshold: float = 0.95,
    max_rows: int = SEMANTIC_MAX_ROWS,
    max_pairs: int = 500,
    embedding_cache: AuditEmbeddingCache | None = None,
) -> List[Dict[str, object]]:
    """Detect semantically similar text pairs with differing labels using stratified tracking loops.

    Args:
        df: Pre-validated pandas DataFrame containing text and label columns.
        text_column: Name of the text column to compare.
        label_column: Name of the label column for disagreement detection.
        similarity_threshold: Minimum cosine similarity to consider a pair inconsistent.
        max_rows: Maximum number of rows to process after dropping missing values.

    Returns:
        List[Dict[str, object]]: Array of dictionaries describing inconsistent text pairs.
    """
    df_clean = _text_label_sample(df, text_column, label_column, max_rows)
    if len(df[[text_column, label_column]].dropna()) > max_rows:
        logger.info(
            "Text audit dataset dimensions (%d rows) breach optimization limits. "
            "Triggering balanced stratified sampling matrix generation down to max_rows=%d.",
            len(df[[text_column, label_column]].dropna()),
            max_rows,
        )

    if df_clean.empty:
        raise ValueError("No valid text and label rows for semantic inconsistency detection")

    text_values = df_clean[text_column].astype(str).tolist()
    label_values = df_clean[label_column].tolist()
    original_indices = df_clean.index.to_numpy()

    embeddings = _encode_texts(text_values, embedding_cache)

    label_codes, _ = pd.factorize(pd.Series(label_values))
    neighbors = NearestNeighbors(metric="cosine", algorithm="brute", n_jobs=1).fit(
        normalize(embeddings)
    )
    pair_heap: list[tuple[float, int, int]] = []
    pair_count = 0
    radius = 1.0 - similarity_threshold
    if max_pairs < 1:
        raise ValueError("max_pairs must be positive")
    features = normalize(embeddings)
    for row_index, distances, neighbor_rows in _iter_radius_neighbors(
        neighbors,
        features,
        radius,
    ):
        for neighbor, distance in zip(neighbor_rows, distances):
            neighbor_index = int(neighbor)
            similarity = float(1.0 - distance)
            if (
                neighbor_index <= row_index
                or similarity <= similarity_threshold
                or label_codes[row_index] == label_codes[neighbor_index]
            ):
                continue
            pair_count += 1
            pair = (similarity, row_index, neighbor_index)
            if len(pair_heap) < max_pairs:
                heapq.heappush(pair_heap, pair)
            elif pair > pair_heap[0]:
                heapq.heapreplace(pair_heap, pair)
    if pair_count > max_pairs:
        logger.info(
            "Found %d conflicting pairs; reporting the %d most similar.",
            pair_count,
            max_pairs,
        )
    selected_pairs = sorted(pair_heap, reverse=True)

    inconsistencies: List[Dict[str, object]] = [
        {
            "idx_1": _row_index_value(original_indices[i]),
            "idx_2": _row_index_value(original_indices[j]),
            "text_1": str(text_values[i]),
            "text_2": str(text_values[j]),
            "label_1": str(label_values[i]),
            "label_2": str(label_values[j]),
            "similarity": round(similarity, 4),
        }
        for similarity, i, j in selected_pairs
    ]
    return inconsistencies


# Only neighbours at least this similar count as evidence. For ordinary prose a
# nearest neighbour is usually just "another text on the same topic" (e.g. any
# movie review), and topic similarity says nothing about whether labels agree,
# so using every neighbour made clean real datasets look inconsistent.
SEMANTIC_NEIGHBOR_MIN_SIM = 0.85
SEMANTIC_MIN_EVIDENCE_ROWS = 5


def compute_semantic_consistency_score(
    df: pd.DataFrame,
    text_column: str,
    label_column: str,
    max_rows: int = TEXT_SCORE_MAX_ROWS,
    embedding_cache: AuditEmbeddingCache | None = None,
) -> float:
    """0-100: share of near-duplicate text pairs whose labels agree.

    For every row we find its nearest neighbour; only rows whose neighbour is a
    near-duplicate (cosine >= SEMANTIC_NEIGHBOR_MIN_SIM) are evidence. The score
    is the percentage of those pairs with the same label. With too little
    near-duplicate evidence the dataset has no detectable conflicts, so 100.
    """
    df_clean = _text_label_sample(df, text_column, label_column, max_rows)
    if len(df_clean) < 2:
        raise ValueError("Too few samples for semantic consistency scoring (min 2 required)")

    texts = df_clean[text_column].astype(str).tolist()
    label_codes, _ = pd.factorize(pd.Series(df_clean[label_column].tolist()))
    embeddings = _encode_texts(texts, embedding_cache)
    neighbors = NearestNeighbors(
        n_neighbors=1,
        metric="cosine",
        algorithm="brute",
        n_jobs=1,
    ).fit(normalize(embeddings))
    nearest_distances, nearest = neighbors.kneighbors()
    nearest_sim = 1.0 - nearest_distances[:, 0]
    nearest = nearest[:, 0]

    close = nearest_sim >= SEMANTIC_NEIGHBOR_MIN_SIM
    if int(close.sum()) < SEMANTIC_MIN_EVIDENCE_ROWS:
        return 100.0

    agree = label_codes[close] == label_codes[nearest[close]]
    return round(float(agree.mean() * 100.0), 2)


# A row is flagged as a label-noise candidate when a model trained on the OTHER
# rows (out-of-fold) gives its assigned label a probability below this value
# AND prefers a different class. Same idea as Cleanlab's confident learning.
LABEL_NOISE_CONFIDENCE = 0.25
# Inverse regularization of the label-quality model. Lower = softer probabilities.
# Chosen on a real flip test (1,500 airline tweets, 0/5/10/20% labels flipped):
# C=10 was overconfident on ambiguous tweets (13.7% of a CLEAN file flagged, lowest
# AUC); C=1 flagged 8.6% of the clean file with the same ~0.7 recall on planted flips.
LABEL_NOISE_C = 1.0
# Score = 100 - LABEL_NOISE_SCORE_SLOPE * (fraction of rows flagged).
# 5% flagged -> 85, 10% -> 70, 20% -> 40, 33%+ -> 0.
LABEL_NOISE_SCORE_SLOPE = 300.0
# If a model that never saw a row can barely beat chance at predicting the labels
# from the text, the labels are (nearly) unrelated to the text. Per-row "noise"
# flags are meaningless then, so we report one dataset-level failure instead.
# signal = (balanced_accuracy - chance) / (1 - chance); 0 = random, 1 = perfect.
LABEL_MIN_SIGNAL = 0.15
LABEL_UNLEARNABLE_SCORE = 30.0


def _cross_validation_splits(
    labels: np.ndarray,
    groups: np.ndarray | None = None,
) -> list[tuple[np.ndarray, np.ndarray]] | None:
    class_counts = np.bincount(labels)
    split_count = int(min(5, class_counts.min()))
    if split_count < 2:
        return None

    row_indices = np.arange(len(labels))
    if groups is None or len(np.unique(groups)) == len(groups):
        splitter = StratifiedKFold(
            n_splits=split_count,
            shuffle=True,
            random_state=42,
        )
        return list(splitter.split(row_indices, labels))

    maximum_splits = min(split_count, len(np.unique(groups)))
    for candidate_splits in range(maximum_splits, 1, -1):
        splitter = StratifiedGroupKFold(
            n_splits=candidate_splits,
            shuffle=True,
            random_state=42,
        )
        folds = list(splitter.split(row_indices, labels, groups))
        if all(np.unique(labels[train]).size == class_counts.size for train, _ in folds):
            return folds
    return None


def _out_of_fold_label_quality(
    embeddings: np.ndarray,
    labels: list,
    C: float = LABEL_NOISE_C,
    confidence: float = LABEL_NOISE_CONFIDENCE,
    groups: np.ndarray | None = None,
) -> dict:
    """Estimate, for every row, how plausible its label is given all other rows.

    Trains a logistic regression on normalized embeddings with stratified
    cross-validation, so each row is scored by a model that never saw it.
    Raises LabelNoiseCheckSkippedError when usable labels or duplicate-safe
    stratified folds are unavailable.
    """
    y = np.asarray([str(label) for label in labels])
    if groups is not None and len(groups) != len(y):
        raise ValueError("Duplicate group count must match label count")
    class_names, y_idx = np.unique(y, return_inverse=True)
    keep = np.bincount(y_idx)[y_idx] >= 2
    if keep.sum() < 6 or len(np.unique(y_idx[keep])) < 2:
        raise LabelNoiseCheckSkippedError(
            "Too few usable rows or classes remain for out-of-fold label-noise checks."
        )

    kept_classes, y_kept = np.unique(y_idx[keep], return_inverse=True)
    features = normalize(embeddings[keep])
    kept_groups = np.asarray(groups)[keep] if groups is not None else None
    folds = _cross_validation_splits(y_kept, kept_groups)
    if folds is None:
        if kept_groups is not None and len(np.unique(kept_groups)) < 2:
            reason = (
                "Only one duplicate group remains; no valid cross-validation split "
                "can keep that group intact."
            )
        elif kept_groups is not None:
            reason = (
                f"No duplicate-safe stratified cross-validation split is possible "
                f"with {len(np.unique(kept_groups))} groups across "
                f"{len(kept_classes)} classes. Duplicate groups were kept intact."
            )
        else:
            reason = "No stratified cross-validation split is possible for the available labels."
        raise LabelNoiseCheckSkippedError(reason)

    classifier = LogisticRegression(max_iter=1000, C=C, class_weight="balanced")
    proba = cross_val_predict(classifier, features, y_kept, cv=folds, method="predict_proba")

    p_given = proba[np.arange(len(y_kept)), y_kept]
    predicted = proba.argmax(axis=1)

    chance = 1.0 / len(kept_classes)
    balanced_acc = float(balanced_accuracy_score(y_kept, predicted))
    signal = (balanced_acc - chance) / (1.0 - chance)
    learnable = signal >= LABEL_MIN_SIGNAL

    flagged = (p_given < confidence) & (predicted != y_kept) & learnable
    return {
        "learnable": learnable,
        "signal": signal,
        "keep": keep,
        "class_names": class_names[kept_classes],
        "pred_probs": proba,
        "p_given": p_given,
        "predicted": predicted,
        "flagged": flagged,
    }


def _label_noise_sample(
    df: pd.DataFrame,
    text_column: str,
    label_column: str,
    max_rows: int = LABEL_NOISE_MAX_ROWS,
) -> pd.DataFrame:
    return _text_label_sample(df, text_column, label_column, max_rows)


def get_label_noise_checked_row_count(
    df: pd.DataFrame,
    text_column: str,
    label_column: str,
    max_rows: int = LABEL_NOISE_MAX_ROWS,
) -> int:
    """Return the number of valid rows passed to label-noise detection."""
    return len(_label_noise_sample(df, text_column, label_column, max_rows))


def detect_label_noise(
    df: pd.DataFrame,
    text_column: str,
    label_column: str,
    embedding_cache: AuditEmbeddingCache | None = None,
) -> List[Dict[str, object]]:
    """Flag rows whose label disagrees with what the rest of the dataset implies.

    Uses out-of-fold logistic regression on sentence embeddings: a row is
    suspicious when a model that never saw it assigns its given label a low
    probability and prefers another class. This is evidence for human review,
    not proof of annotation error.
    """
    issues, _ = compute_label_noise_analysis(
        df,
        text_column,
        label_column,
        embedding_cache=embedding_cache,
    )
    return issues


def get_text_check_row_counts(
    df: pd.DataFrame,
    text_column: str,
    label_column: str,
    domain_sample_size: int = DOMAIN_SAMPLE_SIZE,
) -> dict[str, int]:
    """Return each text check's sample size using its own filtering and cap."""
    valid_rows = _text_label_sample(df, text_column, label_column, None)
    nonblank_texts = valid_rows[text_column].astype(str)
    nonblank_texts = nonblank_texts[nonblank_texts.str.strip() != ""]

    return {
        "semantic_inconsistencies": len(
            _text_label_sample(df, text_column, label_column, SEMANTIC_MAX_ROWS)
        ),
        "label_noise_issues": get_label_noise_checked_row_count(
            df, text_column, label_column
        ),
        "spurious_correlations": len(valid_rows),
        "semantic_consistency_score": len(
            _text_label_sample(df, text_column, label_column, TEXT_SCORE_MAX_ROWS)
        ),
        "label_noise_score": get_label_noise_checked_row_count(
            df, text_column, label_column
        ),
        "domain_relevance": min(domain_sample_size, len(nonblank_texts)),
    }


def compute_label_noise_score(
    df: pd.DataFrame,
    text_column: str,
    label_column: str,
    max_rows: int = LABEL_NOISE_MAX_ROWS,
    embedding_cache: AuditEmbeddingCache | None = None,
) -> float:
    """0-100 label-quality score = 100 - slope * (fraction of rows flagged as noisy).

    Uses exactly the same criterion as detect_label_noise, so the score, the
    issue list and the advisor can never contradict each other.
    """
    if text_column not in df.columns or label_column not in df.columns:
        raise ValueError("Text and label columns are required for label scoring")

    _, score = compute_label_noise_analysis(
        df,
        text_column,
        label_column,
        max_rows=max_rows,
        embedding_cache=embedding_cache,
    )
    return score


def compute_label_noise_analysis(
    df: pd.DataFrame,
    text_column: str,
    label_column: str,
    max_rows: int = LABEL_NOISE_MAX_ROWS,
    embedding_cache: AuditEmbeddingCache | None = None,
) -> tuple[List[Dict[str, object]], float]:
    """Compute label-noise findings and score from one out-of-fold model fit."""
    df_clean = _label_noise_sample(df, text_column, label_column, max_rows)
    if len(df_clean) < 6 or df_clean[label_column].nunique() < 2:
        raise LabelNoiseCheckSkippedError(
            "Too few valid text-label rows or classes are available for label-noise checks."
        )

    texts = df_clean[text_column].astype(str).tolist()
    labels = df_clean[label_column].tolist()
    original_indices = df_clean.index.to_numpy()
    embeddings = _encode_texts(texts, embedding_cache)
    groups = get_text_duplicate_group_ids(texts, embeddings)
    result = _out_of_fold_label_quality(embeddings, labels, groups=groups)

    kept_rows = np.flatnonzero(result["keep"])
    issues: List[Dict[str, object]] = []
    for position in np.flatnonzero(result["flagged"]):
        row = int(kept_rows[position])
        issues.append(
            {
                "idx": int(original_indices[row]),
                "text": str(texts[row]),
                "given_label": str(labels[row]),
                "suggested_label": str(
                    result["class_names"][result["predicted"][position]]
                ),
                "label_quality": round(float(result["p_given"][position]), 4),
            }
        )
    issues.sort(key=lambda item: item["label_quality"])

    if not result["learnable"]:
        logger.info("Labels look unrelated to the text (signal=%.3f).", result["signal"])
        score = LABEL_UNLEARNABLE_SCORE
    else:
        noise_rate = float(result["flagged"].mean())
        score = round(
            float(
                np.clip(
                    100.0 - LABEL_NOISE_SCORE_SLOPE * noise_rate,
                    0.0,
                    100.0,
                )
            ),
            2,
        )
    return issues, score


def detect_spurious_correlations(
    df: pd.DataFrame,
    text_column: str,
    label_column: str,
    top_n: int = 10,
) -> dict[str, list[dict]]:
    """Detect tokens that are statistically correlated with each class label,
    ensuring directionality and removing raw HTML noise.

    Args:
        df: Pre-validated pandas DataFrame containing text and label columns.
        text_column: Name of the text column to analyze.
        label_column: Name of the label column for tracking correlations.
        top_n: Maximum number of highly correlated keywords to return per class.

    Returns:
        dict[str, list[dict]]: Structured keywords mapped per label signature.
    """
    if text_column not in df.columns:
        raise ValueError(f"Missing text_column '{text_column}' in DataFrame.")
    if label_column not in df.columns:
        raise ValueError(f"Missing label_column '{label_column}' in DataFrame.")

    df_clean = df[[text_column, label_column]].copy()
    df_clean = df_clean.dropna(subset=[text_column, label_column])

    unique_classes = df_clean[label_column].nunique()
    if unique_classes < 2:
        raise ValueError("Need at least 2 classes for spurious correlation detection")

    def clean_text(text: str) -> str:
        text = str(text)
        text = re.sub(r"<br\s*/?>", " ", text, flags=re.IGNORECASE)
        text = re.sub(r"<[^>]+>", " ", text)
        text = re.sub(r"\s+", " ", text)
        return text.strip()

    cleaned_texts = [clean_text(t) for t in df_clean[text_column].tolist()]

    vectorizer = CountVectorizer(stop_words='english', min_df=2)
    X = vectorizer.fit_transform(cleaned_texts)

    vocab = vectorizer.get_feature_names_out()
    if len(vocab) == 0 or X.shape[1] == 0:
        logger.warning("CountVectorizer produced empty vocabulary; returning empty dictionary.")
        return {}

    global_means = np.asarray(X.mean(axis=0)).ravel()

    result: dict[str, list[dict]] = {}
    class_names = df_clean[label_column].unique()

    for class_name in class_names:
        y_binary = (df_clean[label_column] == class_name).astype(int).to_numpy()
        chi2_scores, _ = chi2(X, y_binary)
        
        class_mask = (y_binary == 1)
        class_means = np.asarray(X[class_mask].mean(axis=0)).ravel()
        
        valid_direction_mask = class_means > global_means
        directional_scores = np.where(valid_direction_mask, chi2_scores, -1.0)
        
        ordered_indices = np.argsort(directional_scores)[::-1]
        
        top_tokens = []
        for i in ordered_indices:
            if len(top_tokens) >= top_n or directional_scores[i] < 0:
                break
            top_tokens.append(
                {
                    "token": str(vocab[i]),
                    "correlation_score": float(round(float(directional_scores[i]), 4)),
                }
            )

        result[str(class_name)] = top_tokens

    return result


# Calibration constants for the domain relevance score (all-MiniLM-L6-v2).
# Measured mean intent-vs-row cosine similarities:
#   on-domain pairs      ~ 0.21 - 0.30
#   topically related    ~ 0.10 - 0.21
#   clearly off-domain   ~ 0.00 - 0.05
# Raw similarities therefore occupy a narrow band near zero, so the score
# stretches the observed band [SIM_FLOOR, SIM_CEILING] onto 0-100. Anything
# at or below SIM_FLOOR scores 0; anything at or above SIM_CEILING scores 100.
DOMAIN_SIM_FLOOR = 0.0
DOMAIN_SIM_CEILING = 0.5


def _calibrate_similarity(mean_similarity: float) -> float:
    """Stretch the observed MiniLM similarity band onto a 0-100 score.

    Piecewise-linear band scaling using only numpy math: below DOMAIN_SIM_FLOOR
    clamps to 0, above DOMAIN_SIM_CEILING clamps to 100, and in between the
    value maps linearly. This spreads realistic intent-vs-row similarities
    (which cluster near 0.0-0.3) across the full score range, so off-domain
    intents drop well under the warning threshold instead of hovering near 50.
    """
    span = DOMAIN_SIM_CEILING - DOMAIN_SIM_FLOOR
    scaled = (mean_similarity - DOMAIN_SIM_FLOOR) / span * 100.0
    return float(np.clip(scaled, 0.0, 100.0))


def compute_domain_relevance(
    df: pd.DataFrame,
    text_column: str,
    project_intent: str,
    sample_size: int = DOMAIN_SAMPLE_SIZE,
    low_score_threshold: float = 40.0,
    embedding_cache: AuditEmbeddingCache | None = None,
) -> Dict[str, object]:
    """Estimate how well a dataset's text semantics match the user's project goal.

    Encodes the project intent string and a sample of rows from the text column
    with the shared MiniLM embedding model, then reports the average cosine
    similarity, calibrated against the model's empirically observed similarity
    band, as a 0-100 suitability score.

    Args:
        df: Source pandas DataFrame containing the text column.
        text_column: Name of the free-text column to compare against the intent.
        project_intent: Free-text description of what the user is building.
        sample_size: Number of rows to sample for the comparison (default 50).
        low_score_threshold: Score below which a domain mismatch warning fires.

    Returns:
        Dict with keys:
            domain_suitability_score: float in 0-100, or None if the check
                could not be performed.
            domain_warning: human-readable warning string, or None.
    """
    empty_result: Dict[str, object] = {
        "domain_suitability_score": None,
        "domain_warning": None,
    }

    intent = (project_intent or "").strip()
    if not intent:
        return empty_result
    if text_column not in df.columns:
        return empty_result

    texts = df[text_column].dropna().astype(str)
    texts = texts[texts.str.strip() != ""]
    if texts.empty:
        return empty_result

    # Fixed seed keeps the sample (and therefore the score) reproducible.
    sample = texts.sample(n=min(sample_size, len(texts)), random_state=42)

    try:
        intent_embedding = _encode_texts([intent], embedding_cache)[0]
        row_embeddings = _encode_texts(sample.tolist(), embedding_cache)
    except Exception as exc:
        logger.error("Domain relevance: embedding model failure: %s", exc, exc_info=True)
        return empty_result

    # Average cosine similarity between the intent and every sampled row.
    intent_norm = np.linalg.norm(intent_embedding)
    row_norms = np.linalg.norm(row_embeddings, axis=1)
    valid_mask = (intent_norm > 0) & (row_norms > 0)
    if not valid_mask.any():
        return empty_result

    similarities = (
        row_embeddings[valid_mask]
        @ intent_embedding
        / (row_norms[valid_mask] * intent_norm)
    )
    mean_similarity = float(np.clip(np.mean(similarities), -1.0, 1.0))

    # Calibrated band scaling instead of the naive [-1, 1] linear mapping:
    # MiniLM intent-vs-row similarities cluster near 0.0-0.3, so the naive
    # mapping compressed every realistic case into 45-65 points and off-topic
    # intents could never drop under the warning threshold.
    score = round(_calibrate_similarity(mean_similarity), 2)

    warning = None
    if score < low_score_threshold:
        warning = (
            f"Warning: Dataset semantics may not match your intended use case "
            f"(average semantic similarity {mean_similarity:.2f}). "
            "This score compares TOPICS, not tasks: describe your data or domain "
            "(e.g. 'customer reviews of products') rather than only the task name "
            "(e.g. 'sentiment analysis'), or consider a dataset closer to your project goal."
        )

    return {
        "domain_suitability_score": score,
        "domain_warning": warning,
    }