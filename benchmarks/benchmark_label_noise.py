from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import sys
import tarfile
import zipfile
from pathlib import Path, PurePosixPath
from urllib.request import urlretrieve

import numpy as np
import pandas as pd
from cleanlab.filter import find_label_issues
from sklearn.model_selection import train_test_split


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from services import text_service  # noqa: E402


DATASETS = {
    "airline_tweets": {
        "role": "tune",
        "source": "https://www.kaggle.com/datasets/drnimishadavis/twitter-us-airline-sentiment",
    },
    "imdb": {
        "role": "tune",
        "source": "https://ai.stanford.edu/~amaas/data/sentiment/",
    },
    "sms_spam": {
        "role": "held out",
        "source": "https://archive.ics.uci.edu/dataset/228/sms+spam+collection",
    },
    "twenty_newsgroups": {
        "role": "held out",
        "source": "https://archive.ics.uci.edu/dataset/113/twenty+newsgroups",
    },
}
NOISE_RATES = (0, 5, 10, 20)
NOISE_MODES = ("random", "class_specific")
SEEDS = (13, 37, 42, 73, 101)
CONFIDENCE_CANDIDATES = (
    0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40,
    0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90,
)
SAMPLE_SEED = 2025
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
CHECKPOINT_SCHEMA = 2
DEFAULT_CACHE = Path(
    os.environ.get("XDG_CACHE_HOME", str(Path.home() / ".cache"))
) / "dataset-quality-auditor" / "phase1"


def _download(url: str, destination: Path) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not destination.exists():
        temporary_path = destination.with_suffix(destination.suffix + ".download")
        print(f"Downloading {url}", flush=True)
        urlretrieve(url, temporary_path)
        temporary_path.replace(destination)
    return destination


def _frame(texts: list[str], labels: list[str], source_ids: list[str]) -> pd.DataFrame:
    data = pd.DataFrame({"text": texts, "label": labels, "source_row_id": source_ids})
    data = data.dropna(subset=["text", "label"])
    data["text"] = data["text"].astype(str).str.strip()
    data["label"] = data["label"].astype(str)
    data["source_row_id"] = data["source_row_id"].astype(str)
    data = data[data["text"] != ""].reset_index(drop=True)
    if data["label"].nunique() < 2:
        raise ValueError("A benchmark dataset must contain at least two classes")
    return data


def _load_airline_tweets(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Expected the public Airline Sentiment CSV at {path}")
    frame = pd.read_csv(path)
    return _frame(
        frame["text"].tolist(),
        frame["airline_sentiment"].tolist(),
        frame["tweet_id"].tolist(),
    )


def _load_imdb(cache_dir: Path) -> pd.DataFrame:
    archive_path = _download(
        "https://ai.stanford.edu/~amaas/data/sentiment/aclImdb_v1.tar.gz",
        cache_dir / "aclImdb_v1.tar.gz",
    )
    texts: list[str] = []
    labels: list[str] = []
    source_ids: list[str] = []
    with tarfile.open(archive_path, mode="r:gz") as archive:
        for member in archive:
            path = PurePosixPath(member.name)
            if not member.isfile() or len(path.parts) < 4:
                continue
            if path.parts[1] != "train" or path.parts[2] not in {"pos", "neg"}:
                continue
            content_file = archive.extractfile(member)
            if content_file is None:
                continue
            with content_file:
                texts.append(content_file.read().decode("utf-8", errors="replace"))
            labels.append(path.parts[2])
            source_ids.append(member.name)
    return _frame(texts, labels, source_ids)


def _load_sms_spam(cache_dir: Path) -> pd.DataFrame:
    archive_path = _download(
        "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip",
        cache_dir / "sms_spam_collection.zip",
    )
    with zipfile.ZipFile(archive_path) as archive:
        member_name = next(
            name for name in archive.namelist()
            if PurePosixPath(name).name == "SMSSpamCollection"
        )
        raw_lines = archive.read(member_name).decode("utf-8").splitlines()
    labels: list[str] = []
    texts: list[str] = []
    source_ids: list[str] = []
    for row_index, line in enumerate(raw_lines):
        label, text = line.split("\t", 1)
        labels.append(label)
        texts.append(text)
        source_ids.append(str(row_index))
    return _frame(texts, labels, source_ids)


def _load_twenty_newsgroups(cache_dir: Path) -> pd.DataFrame:
    archive_path = _download(
        "https://archive.ics.uci.edu/static/public/113/twenty+newsgroups.zip",
        cache_dir / "twenty_newsgroups.zip",
    )
    with zipfile.ZipFile(archive_path) as archive:
        member_name = next(
            name for name in archive.namelist()
            if PurePosixPath(name).name == "20_newsgroups.tar.gz"
        )
        nested_bytes = archive.read(member_name)

    texts: list[str] = []
    labels: list[str] = []
    source_ids: list[str] = []
    with tarfile.open(fileobj=io.BytesIO(nested_bytes), mode="r:gz") as archive:
        for member in archive:
            path = PurePosixPath(member.name)
            if not member.isfile() or len(path.parts) < 3:
                continue
            content_file = archive.extractfile(member)
            if content_file is None:
                continue
            with content_file:
                message = content_file.read().decode("latin-1", errors="replace").replace("\r\n", "\n")
            _, separator, body = message.partition("\n\n")
            texts.append(body if separator else message)
            labels.append(path.parts[-2])
            source_ids.append(member.name)
    return _frame(texts, labels, source_ids)


def load_datasets(cache_dir: Path, tweets_path: Path) -> dict[str, pd.DataFrame]:
    return {
        "airline_tweets": _load_airline_tweets(tweets_path),
        "imdb": _load_imdb(cache_dir),
        "sms_spam": _load_sms_spam(cache_dir),
        "twenty_newsgroups": _load_twenty_newsgroups(cache_dir),
    }


def select_stratified_sample(frame: pd.DataFrame, sample_size: int) -> pd.DataFrame:
    if len(frame) <= sample_size:
        return frame.reset_index(drop=True).copy()
    selected, _ = train_test_split(
        np.arange(len(frame)),
        train_size=sample_size,
        random_state=SAMPLE_SEED,
        stratify=frame["label"],
    )
    return frame.iloc[np.sort(selected)].reset_index(drop=True)


def _sample_fingerprint(frame: pd.DataFrame) -> str:
    hashed_rows = pd.util.hash_pandas_object(
        frame[["source_row_id", "text", "label"]],
        index=False,
    ).to_numpy(dtype=np.uint64)
    return hashlib.sha256(hashed_rows.tobytes()).hexdigest()


def _load_or_encode_embeddings(
    name: str,
    frame: pd.DataFrame,
    model,
    cache_dir: Path,
) -> np.ndarray:
    fingerprint = _sample_fingerprint(frame)
    cache_path = cache_dir / "embeddings" / f"{name}-{fingerprint}.npy"
    if cache_path.exists():
        try:
            embeddings = np.load(cache_path, mmap_mode=None)
        except (OSError, ValueError) as exc:
            print(f"Ignoring invalid embedding cache {cache_path}: {exc}", flush=True)
        else:
            if embeddings.shape[0] == len(frame):
                print(f"Loaded cached embeddings for {name}", flush=True)
                return embeddings

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Embedding {name}: {len(frame)} rows", flush=True)
    embeddings = model.encode(
        frame["text"].astype(str).tolist(),
        batch_size=32,
        convert_to_numpy=True,
        show_progress_bar=True,
    )
    if embeddings.shape[0] != len(frame):
        raise RuntimeError(f"Embedding count mismatch for {name}")

    temporary_path = cache_path.with_suffix(".npy.tmp")
    with temporary_path.open("wb") as cache_file:
        np.save(cache_file, embeddings)
    temporary_path.replace(cache_path)
    return embeddings


def _run_fingerprint(
    name: str,
    frame: pd.DataFrame,
    thresholds: tuple[float, ...],
    seed_values: tuple[int, ...],
) -> str:
    config = {
        "schema": CHECKPOINT_SCHEMA,
        "dataset": name,
        "sample": _sample_fingerprint(frame),
        "thresholds": thresholds,
        "seeds": seed_values,
        "rates": NOISE_RATES,
        "modes": NOISE_MODES,
        "model": EMBEDDING_MODEL,
        "classifier_c": text_service.LABEL_NOISE_C,
        "duplicate_group_threshold": text_service.EMBEDDING_DUPLICATE_SIMILARITY,
    }
    return hashlib.sha256(
        json.dumps(config, sort_keys=True).encode("utf-8")
    ).hexdigest()


def _checkpoint_path(output_dir: Path, run_fingerprint: str, scenario_id: str) -> Path:
    safe_name = scenario_id.replace("|", "_")
    return output_dir / "checkpoints" / run_fingerprint[:16] / f"{safe_name}.json"


def _read_scenario_checkpoint(
    path: Path,
    run_fingerprint: str,
    scenario_id: str,
) -> tuple[list[dict], list[dict]] | None:
    if not path.exists():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        print(f"Ignoring invalid checkpoint {path}: {exc}", flush=True)
        return None
    if (
        payload.get("schema") != CHECKPOINT_SCHEMA
        or payload.get("fingerprint") != run_fingerprint
        or payload.get("scenario_id") != scenario_id
        or not isinstance(payload.get("metrics"), list)
        or not isinstance(payload.get("flipped_rows"), list)
    ):
        return None
    return payload["metrics"], payload["flipped_rows"]


def _write_scenario_checkpoint(
    path: Path,
    run_fingerprint: str,
    scenario_id: str,
    metric_rows: list[dict],
    truth_rows: list[dict],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema": CHECKPOINT_SCHEMA,
        "fingerprint": run_fingerprint,
        "scenario_id": scenario_id,
        "metrics": metric_rows,
        "flipped_rows": truth_rows,
    }
    temporary_path = path.with_suffix(".json.tmp")
    temporary_path.write_text(
        json.dumps(payload, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )
    temporary_path.replace(path)


def inject_label_noise(
    labels: list[str] | np.ndarray,
    noise_percent: int,
    mode: str,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    if mode not in NOISE_MODES:
        raise ValueError(f"Unsupported noise mode: {mode}")
    if noise_percent not in NOISE_RATES:
        raise ValueError(f"Unsupported noise rate: {noise_percent}")

    original = np.asarray(labels, dtype=str)
    noisy = original.copy()
    n_flips = int(round(len(original) * noise_percent / 100))
    rng = np.random.default_rng(seed)
    flipped_rows = np.sort(rng.choice(len(original), size=n_flips, replace=False))
    classes = np.unique(original)
    if len(classes) < 2:
        raise ValueError("Label noise injection requires at least two classes")

    if mode == "random":
        for row in flipped_rows:
            alternatives = classes[classes != original[row]]
            noisy[row] = rng.choice(alternatives)
    elif len(flipped_rows):
        next_class = {
            label: classes[(position + 1) % len(classes)]
            for position, label in enumerate(classes)
        }
        noisy[flipped_rows] = [next_class[original[row]] for row in flipped_rows]
    return noisy, flipped_rows


def _metrics(predicted_rows: np.ndarray, true_rows: np.ndarray, row_count: int) -> dict:
    predicted = np.zeros(row_count, dtype=bool)
    truth = np.zeros(row_count, dtype=bool)
    predicted[predicted_rows] = True
    truth[true_rows] = True
    true_positive = int(np.count_nonzero(predicted & truth))
    false_positive = int(np.count_nonzero(predicted & ~truth))
    false_negative = int(np.count_nonzero(~predicted & truth))
    precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else None
    recall = true_positive / (true_positive + false_negative) if true_positive + false_negative else None
    f1_denominator = 2 * true_positive + false_positive + false_negative
    f1 = 2 * true_positive / f1_denominator if f1_denominator else None
    return {
        "true_positive": true_positive,
        "false_positive": false_positive,
        "false_negative": false_negative,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "flagged_share": float(predicted.mean()),
    }


def _auditor_flags(result: dict, labels: np.ndarray, cutoff: float) -> np.ndarray:
    kept_rows = np.flatnonzero(result["keep"])
    kept_labels = labels[result["keep"]]
    predicted_labels = result["class_names"][result["predicted"]]
    should_flag = (
        (result["p_given"] < cutoff)
        & (predicted_labels != kept_labels)
        & result["learnable"]
    )
    return kept_rows[np.flatnonzero(should_flag)]


def _cleanlab_flags(result: dict, labels: np.ndarray) -> np.ndarray:
    kept_rows = np.flatnonzero(result["keep"])
    kept_labels = labels[result["keep"]]
    class_to_index = {
        label: index for index, label in enumerate(result["class_names"])
    }
    label_ids = np.array(
        [class_to_index[label] for label in kept_labels],
        dtype=int,
    )
    ranked_local_rows = find_label_issues(
        labels=label_ids[result["keep"]],
        pred_probs=result["pred_probs"],
        return_indices_ranked_by="self_confidence",
        n_jobs=1,
    )
    return kept_rows[np.asarray(ranked_local_rows, dtype=int)]


def _evaluate_scenario(
    name: str,
    frame: pd.DataFrame,
    embeddings: np.ndarray,
    split: str,
    thresholds: tuple[float, ...],
    prediction_cache: dict[bytes, dict],
    duplicate_groups: np.ndarray,
    mode: str,
    rate: int,
    seed: int,
) -> tuple[list[dict], list[dict]]:
    labels = frame["label"].to_numpy(dtype=str)
    row_count = len(frame)
    metric_rows: list[dict] = []
    flipped_rows: list[dict] = []
    class_count = int(frame["label"].nunique())
    noisy_labels, flipped = inject_label_noise(labels, rate, mode, seed)
    scenario_id = f"{name}|{mode}|{rate}|{seed}"
    for row_index in flipped:
        flipped_rows.append(
            {
                "scenario_id": scenario_id,
                "dataset": name,
                "noise_mode": mode,
                "noise_percent": rate,
                "seed": seed,
                "sample_row_index": int(row_index),
                "source_row_id": frame.at[row_index, "source_row_id"],
                "original_label": labels[row_index],
                "flipped_label": noisy_labels[row_index],
            }
        )

    label_key = hashlib.sha256("\0".join(noisy_labels).encode("utf-8")).digest()
    if label_key not in prediction_cache:
        oof_result = text_service._out_of_fold_label_quality(
            embeddings,
            noisy_labels.tolist(),
            C=text_service.LABEL_NOISE_C,
            confidence=1.0,
            groups=duplicate_groups,
        )
        if oof_result is None:
            raise RuntimeError(f"Could not create OOF predictions for {name} ({scenario_id})")
        prediction_cache[label_key] = oof_result
    oof_result = prediction_cache[label_key]

    for cutoff in thresholds:
        flagged = _auditor_flags(oof_result, noisy_labels, cutoff)
        metric_rows.append(
            _metric_record(
                name, split, scenario_id, mode, rate, seed,
                "auditor", cutoff, flagged, flipped, row_count, class_count,
            )
        )

    cleanlab_flagged = _cleanlab_flags(oof_result, noisy_labels)
    metric_rows.append(
        _metric_record(
            name, split, scenario_id, mode, rate, seed,
            "cleanlab", None, cleanlab_flagged, flipped, row_count, class_count,
        )
    )
    return metric_rows, flipped_rows


def _metric_record(
    dataset: str,
    split: str,
    scenario_id: str,
    mode: str,
    rate: int,
    seed: int,
    method: str,
    cutoff: float | None,
    flagged_rows: np.ndarray,
    flipped_rows: np.ndarray,
    row_count: int,
    class_count: int,
) -> dict:
    return {
        "dataset": dataset,
        "split": split,
        "scenario_id": scenario_id,
        "noise_mode": mode,
        "noise_percent": rate,
        "seed": seed,
        "method": method,
        "confidence_threshold": cutoff,
        "row_count": row_count,
        "class_count": class_count,
        "injected_count": len(flipped_rows),
        "flagged_count": len(flagged_rows),
        **_metrics(flagged_rows, flipped_rows, row_count),
    }


def _attach_clean_baselines(metrics: pd.DataFrame) -> pd.DataFrame:
    clean = metrics[metrics["noise_percent"] == 0].drop_duplicates(
        subset=["dataset", "method", "confidence_threshold"]
    )
    def key(dataset: str, method: str, cutoff: float | None) -> tuple[str, str, float | None]:
        return (dataset, method, None if pd.isna(cutoff) else float(cutoff))

    baselines = {
        key(row.dataset, row.method, row.confidence_threshold): row.flagged_share
        for row in clean.itertuples()
    }
    result = metrics.copy()
    result["clean_flagged_share"] = [
        baselines[key(row.dataset, row.method, row.confidence_threshold)]
        for row in result.itertuples()
    ]
    return result


def _threshold_summary(metrics: pd.DataFrame) -> tuple[pd.DataFrame, float]:
    tuning = metrics[
        (metrics["split"] == "tune")
        & (metrics["noise_percent"] > 0)
        & (metrics["method"] == "auditor")
    ]
    summary = (
        tuning.groupby("confidence_threshold", as_index=False)
        .agg(
            mean_precision=("precision", "mean"),
            mean_recall=("recall", "mean"),
            mean_f1=("f1", "mean"),
        )
        .merge(
            metrics[
                (metrics["split"] == "tune")
                & (metrics["noise_percent"] == 0)
                & (metrics["method"] == "auditor")
            ][["dataset", "confidence_threshold", "flagged_share"]]
            .drop_duplicates()
            .groupby("confidence_threshold", as_index=False)
            .agg(mean_clean_flagged_share=("flagged_share", "mean")),
            on="confidence_threshold",
        )
    )
    ranked = summary.sort_values(
        ["mean_f1", "mean_clean_flagged_share", "confidence_threshold"],
        ascending=[False, True, True],
    )
    return summary, float(ranked.iloc[0]["confidence_threshold"])


def _heldout_summary(metrics: pd.DataFrame, tuned_threshold: float) -> pd.DataFrame:
    selected = metrics[
        (metrics["split"] == "held out")
        & (metrics["noise_percent"] > 0)
        & (
            (metrics["method"] == "cleanlab")
            | (
                (metrics["method"] == "auditor")
                & metrics["confidence_threshold"].isin(
                    {text_service.LABEL_NOISE_CONFIDENCE, tuned_threshold}
                )
            )
        )
    ]
    return (
        selected.groupby(
            [
                "dataset", "noise_mode", "noise_percent",
                "method", "confidence_threshold",
            ],
            dropna=False,
            as_index=False,
        )
        .agg(
            precision=("precision", "mean"),
            recall=("recall", "mean"),
            f1=("f1", "mean"),
            flagged_share=("flagged_share", "mean"),
            clean_flagged_share=("clean_flagged_share", "mean"),
        )
    )


def _per_dataset_summary(
    metrics: pd.DataFrame,
    tuned_threshold: float,
) -> pd.DataFrame:
    noisy = metrics[metrics["noise_percent"] > 0]
    rows: list[dict] = []
    for dataset, dataset_metrics in metrics.groupby("dataset"):
        auditor_noisy = noisy[
            (noisy["dataset"] == dataset) & (noisy["method"] == "auditor")
        ]
        per_cutoff = (
            auditor_noisy.groupby("confidence_threshold", as_index=False)
            .agg(
                f1=("f1", "mean"),
                clean_flagged_share=("clean_flagged_share", "mean"),
            )
            .sort_values(
                ["f1", "clean_flagged_share", "confidence_threshold"],
                ascending=[False, True, True],
            )
        )
        best_cutoff = float(per_cutoff.iloc[0]["confidence_threshold"])
        cutoff_selections = [
            ("production", text_service.LABEL_NOISE_CONFIDENCE),
            ("global_tuned", tuned_threshold),
            ("per_dataset_best", best_cutoff),
        ]
        for selection, cutoff in cutoff_selections:
            selected = auditor_noisy[
                auditor_noisy["confidence_threshold"] == cutoff
            ]
            rows.append(
                {
                    "dataset": dataset,
                    "split": dataset_metrics["split"].iloc[0],
                    "class_count": int(dataset_metrics["class_count"].iloc[0]),
                    "selection": selection,
                    "method": "auditor",
                    "confidence_threshold": cutoff,
                    "precision": selected["precision"].mean(),
                    "recall": selected["recall"].mean(),
                    "f1": selected["f1"].mean(),
                    "flagged_share": selected["flagged_share"].mean(),
                    "clean_flagged_share": selected["clean_flagged_share"].mean(),
                }
            )

        cleanlab = noisy[
            (noisy["dataset"] == dataset) & (noisy["method"] == "cleanlab")
        ]
        rows.append(
            {
                "dataset": dataset,
                "split": dataset_metrics["split"].iloc[0],
                "class_count": int(dataset_metrics["class_count"].iloc[0]),
                "selection": "cleanlab",
                "method": "cleanlab",
                "confidence_threshold": None,
                "precision": cleanlab["precision"].mean(),
                "recall": cleanlab["recall"].mean(),
                "f1": cleanlab["f1"].mean(),
                "flagged_share": cleanlab["flagged_share"].mean(),
                "clean_flagged_share": cleanlab["clean_flagged_share"].mean(),
            }
        )
    return pd.DataFrame(rows)


def _markdown_table(frame: pd.DataFrame, columns: list[str], formats: dict[str, str] | None = None) -> str:
    formats = formats or {}
    rendered = frame[columns].copy()
    for column, format_string in formats.items():
        rendered[column] = rendered[column].map(
            lambda value: "" if pd.isna(value) else format_string.format(value)
        )
    header = "| " + " | ".join(columns) + " |"
    separator = "|" + "|".join("---" for _ in columns) + "|"
    rows = [
        "| " + " | ".join(str(value) for value in row) + " |"
        for row in rendered.itertuples(index=False, name=None)
    ]
    return "\n".join([header, separator, *rows])


def write_report(
    output_dir: Path,
    metrics: pd.DataFrame,
    flipped_rows: pd.DataFrame,
    threshold_summary: pd.DataFrame,
    tuned_threshold: float,
    sample_sizes: dict[str, int],
    seed_values: tuple[int, ...],
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = output_dir / "benchmark_metrics.csv"
    truth_path = output_dir / "flipped_rows.csv"
    tuning_path = output_dir / "threshold_tuning.csv"
    report_path = output_dir / "benchmark_report.md"
    metrics.to_csv(metrics_path, index=False)
    flipped_rows.to_csv(truth_path, index=False)
    threshold_summary.to_csv(tuning_path, index=False)

    heldout = _heldout_summary(metrics, tuned_threshold)
    per_dataset = _per_dataset_summary(metrics, tuned_threshold)
    sources = pd.DataFrame(
        [
            {
                "Dataset": name,
                "Role": DATASETS[name]["role"],
                "Rows sampled": sample_sizes[name],
                "Source": DATASETS[name]["source"],
            }
            for name in DATASETS
        ]
    )
    report = f"""# Phase 1 label-noise benchmark

## Setup

- Embeddings: real `{text_service.get_embedding_model().__class__.__name__}` model `sentence-transformers/all-MiniLM-L6-v2` (384 dimensions), generated once per clean dataset sample and reused for all noise configurations.
- OOF classifier and folds: same logistic-regression implementation and `C={text_service.LABEL_NOISE_C}` as the auditor; 5-fold stratified OOF predictions with `random_state=42`.
- The auditor and Cleanlab are compared using the same five-fold OOF probabilities generated from the same embeddings; Cleanlab receives the same labels and probabilities. Cleanlab's `prune_by_noise_rate` filter ranks the proposed issues by self-confidence.
- Sample size: up to {max(sample_sizes.values()):,} rows per dataset using stratified sampling (`random_state={SAMPLE_SEED}`).
- Noise rates: 0%, 5%, 10%, and 20%. At nonzero rates, the exact rounded percentage of rows is flipped. Random noise chooses a different class uniformly; class-specific noise deterministically maps each sorted class to the next class. Seeds: {", ".join(map(str, seed_values))}.
- Threshold candidates: {", ".join(f"{threshold:.2f}" for threshold in sorted(metrics.loc[metrics["method"] == "auditor", "confidence_threshold"].unique()))}. Threshold tuning maximizes mean F1 over all nonzero noise rates, modes, and seeds on the two tuning datasets. Ties prefer a lower clean-data flag share and then the lower threshold. Mean precision excludes runs with no flagged rows, where precision is undefined.
- The production confidence threshold remains `{text_service.LABEL_NOISE_CONFIDENCE}`. The tuned threshold is an offline result only and has **not** been applied.

## Datasets

{_markdown_table(sources, ["Dataset", "Role", "Rows sampled", "Source"])}

## Threshold tuning data

{_markdown_table(threshold_summary.sort_values("confidence_threshold"), ["confidence_threshold", "mean_precision", "mean_recall", "mean_f1", "mean_clean_flagged_share"], {"confidence_threshold": "{:.2f}", "mean_precision": "{:.3f}", "mean_recall": "{:.3f}", "mean_f1": "{:.3f}", "mean_clean_flagged_share": "{:.3f}"})}

Best F1 threshold on tuning datasets: **{tuned_threshold:.2f}**. This is a benchmark finding, not a production threshold change.

## Per-dataset metrics and class-count check

Precision, recall, and F1 aggregate all nonzero rates, noise modes, and seeds for each dataset. Clean-data flag rate is measured on its unflipped scenarios. `per_dataset_best` is diagnostic, including for held-out datasets; it is not an unbiased held-out threshold selection.

{_markdown_table(per_dataset, ["dataset", "split", "class_count", "selection", "confidence_threshold", "precision", "recall", "f1", "flagged_share", "clean_flagged_share"], {"confidence_threshold": "{:.2f}", "precision": "{:.3f}", "recall": "{:.3f}", "f1": "{:.3f}", "flagged_share": "{:.3f}", "clean_flagged_share": "{:.3f}"})}

## Held-out evaluation

Rows aggregate all {len(seed_values)} seeds. Aggregate precision excludes runs with no flagged rows, where it is undefined. `clean flagged share` is the share flagged on the same held-out dataset before any labels were flipped. The metrics CSV also includes the 0%-noise scenarios: recall is undefined when there are no injected flips; precision is zero if any rows were flagged, otherwise undefined. F1 is zero when there are false positives but no true positives, and undefined when no rows are flagged.

{_markdown_table(heldout, ["dataset", "noise_mode", "noise_percent", "method", "confidence_threshold", "precision", "recall", "f1", "flagged_share", "clean_flagged_share"], {"confidence_threshold": "{:.2f}", "precision": "{:.3f}", "recall": "{:.3f}", "f1": "{:.3f}", "flagged_share": "{:.3f}", "clean_flagged_share": "{:.3f}"})}

## Reproducibility artifacts

- `{metrics_path.name}`: per-seed precision, recall, F1, flagged share, and clean-data flagged share for every method, threshold, dataset, mode, and rate.
- `{truth_path.name}`: every flipped sample index, stable source row ID, original label, and injected label. Text content is not copied into the truth file.
- `{tuning_path.name}`: aggregate threshold selection results.

Default auditor settings were not changed.
"""
    report_path.write_text(report, encoding="utf-8")
    print(f"Selected threshold (evaluation only): {tuned_threshold:.2f}")
    print(f"Metrics: {metrics_path}")
    print(f"Flipped-row truth: {truth_path}")
    print(f"Report: {report_path}")


def run_benchmark(
    sample_size: int = 500,
    cache_dir: Path = DEFAULT_CACHE,
    output_dir: Path = ROOT / "benchmarks" / "results",
    tweets_path: Path = ROOT / "datasets" / "Tweets.csv",
    seeds: tuple[int, ...] = SEEDS,
    resume: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, float]:
    datasets = load_datasets(cache_dir, tweets_path)
    model = text_service.get_embedding_model()
    all_metrics: list[dict] = []
    all_flipped_rows: list[dict] = []
    sample_sizes: dict[str, int] = {}

    for name, dataset in datasets.items():
        sample = select_stratified_sample(dataset, sample_size)
        sample_sizes[name] = len(sample)
        embeddings = _load_or_encode_embeddings(name, sample, model, output_dir)
        duplicate_groups = text_service.get_text_duplicate_group_ids(
            sample["text"].astype(str).tolist(),
            embeddings,
        )
        fingerprint = _run_fingerprint(
            name,
            sample,
            CONFIDENCE_CANDIDATES,
            seeds,
        )
        prediction_cache: dict[bytes, dict] = {}

        for mode in NOISE_MODES:
            for rate in NOISE_RATES:
                for seed in seeds:
                    scenario_id = f"{name}|{mode}|{rate}|{seed}"
                    checkpoint = _checkpoint_path(output_dir, fingerprint, scenario_id)
                    cached = (
                        _read_scenario_checkpoint(checkpoint, fingerprint, scenario_id)
                        if resume
                        else None
                    )
                    if cached is not None:
                        metric_rows, truth_rows = cached
                        print(f"Resumed {scenario_id}", flush=True)
                    else:
                        metric_rows, truth_rows = _evaluate_scenario(
                            name,
                            sample,
                            embeddings,
                            DATASETS[name]["role"],
                            CONFIDENCE_CANDIDATES,
                            prediction_cache,
                            duplicate_groups,
                            mode,
                            rate,
                            seed,
                        )
                        _write_scenario_checkpoint(
                            checkpoint,
                            fingerprint,
                            scenario_id,
                            metric_rows,
                            truth_rows,
                        )
                        print(f"Saved scenario {scenario_id}", flush=True)
                    all_metrics.extend(metric_rows)
                    all_flipped_rows.extend(truth_rows)

    metrics = _attach_clean_baselines(pd.DataFrame(all_metrics))
    threshold_summary, tuned_threshold = _threshold_summary(metrics)
    truth = pd.DataFrame(
        all_flipped_rows,
        columns=[
            "scenario_id", "dataset", "noise_mode", "noise_percent", "seed",
            "sample_row_index", "source_row_id", "original_label", "flipped_label",
        ],
    )
    write_report(
        output_dir,
        metrics,
        truth,
        threshold_summary,
        tuned_threshold,
        sample_sizes,
        seeds,
    )
    return metrics, truth, threshold_summary, tuned_threshold


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark label-noise flags against known injected flips.")
    parser.add_argument("--sample-size", type=int, default=500)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "benchmarks" / "results")
    parser.add_argument("--tweets-csv", type=Path, default=ROOT / "datasets" / "Tweets.csv")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()
    if args.sample_size < 20:
        parser.error("--sample-size must be at least 20")
    run_benchmark(
        sample_size=args.sample_size,
        cache_dir=args.cache_dir,
        output_dir=args.output_dir,
        tweets_path=args.tweets_csv,
        seeds=tuple(args.seeds),
        resume=not args.no_resume,
    )


if __name__ == "__main__":
    main()
