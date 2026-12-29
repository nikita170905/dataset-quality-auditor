from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from benchmark_label_noise import (
    CONFIDENCE_CANDIDATES,
    DATASETS,
    NOISE_MODES,
    NOISE_RATES,
    SEEDS,
    text_service,
)


def validate_result_frames(
    metrics: pd.DataFrame,
    truth: pd.DataFrame,
    expected_scenarios: set[str],
    sample_size: int,
    expected_thresholds: tuple[float, ...] | None = CONFIDENCE_CANDIDATES,
) -> dict:
    required_metric_columns = {
        "dataset", "scenario_id", "noise_mode", "noise_percent", "seed",
        "method", "confidence_threshold", "row_count", "injected_count",
        "flagged_count", "true_positive", "false_positive", "false_negative",
        "precision", "recall", "f1", "flagged_share", "clean_flagged_share",
    }
    required_truth_columns = {
        "scenario_id", "dataset", "noise_mode", "noise_percent", "seed",
        "sample_row_index", "source_row_id", "original_label", "flipped_label",
    }
    missing_metrics = required_metric_columns - set(metrics.columns)
    missing_truth = required_truth_columns - set(truth.columns)
    if missing_metrics:
        raise ValueError(f"Metrics file is missing columns: {sorted(missing_metrics)}")
    if missing_truth:
        raise ValueError(f"Flip-truth file is missing columns: {sorted(missing_truth)}")
    if metrics.empty:
        raise ValueError("Metrics file contains no scenario results")

    scenarios = set(metrics["scenario_id"].astype(str))
    if scenarios != expected_scenarios:
        missing = sorted(expected_scenarios - scenarios)
        unexpected = sorted(scenarios - expected_scenarios)
        raise ValueError(
            f"Scenario mismatch: {len(missing)} missing, {len(unexpected)} unexpected"
        )

    actual_thresholds = tuple(sorted(
        metrics.loc[metrics["method"] == "auditor", "confidence_threshold"]
        .dropna()
        .astype(float)
        .unique()
    ))
    if expected_thresholds is not None and actual_thresholds != tuple(sorted(expected_thresholds)):
        raise ValueError(
            f"Auditor thresholds {actual_thresholds} do not match "
            f"expected {tuple(sorted(expected_thresholds))}"
        )
    if text_service.LABEL_NOISE_CONFIDENCE not in actual_thresholds:
        raise ValueError("Production threshold is absent from benchmark metrics")

    rows_per_scenario = len(actual_thresholds) + 1
    counts_by_scenario = metrics.groupby("scenario_id").size()
    if not counts_by_scenario.eq(rows_per_scenario).all():
        raise ValueError("A scenario is missing one or more method/threshold rows")
    expected_methods = {"auditor", "cleanlab"}
    if set(metrics["method"].unique()) != expected_methods:
        raise ValueError(f"Unexpected benchmark methods: {set(metrics['method'].unique())}")
    if metrics.duplicated(
        ["scenario_id", "method", "confidence_threshold"]
    ).any():
        raise ValueError("Metrics contain duplicate scenario/method/threshold rows")

    sizes_by_dataset = metrics.groupby("dataset")["row_count"].unique()
    expected_datasets = {
        scenario_id.split("|", maxsplit=1)[0]
        for scenario_id in expected_scenarios
    }
    if set(sizes_by_dataset.index) != expected_datasets:
        raise ValueError("Metrics do not contain the expected four datasets")
    for dataset, sizes in sizes_by_dataset.items():
        if len(sizes) != 1 or int(sizes[0]) != sample_size:
            raise ValueError(
                f"{dataset} has inconsistent sample size(s): {sizes.tolist()}"
            )
    if metrics["clean_flagged_share"].isna().any():
        raise ValueError("At least one scenario has no clean-data baseline")

    noisy_metrics = metrics[metrics["noise_percent"] > 0]
    if noisy_metrics[["recall", "f1"]].isna().any().any():
        raise ValueError("Recall or F1 is missing for a nonzero-noise scenario")
    no_predictions = noisy_metrics["flagged_count"] == 0
    if noisy_metrics.loc[no_predictions, "precision"].notna().any():
        raise ValueError("Precision must be null when a scenario flags no rows")
    if noisy_metrics.loc[~no_predictions, "precision"].isna().any():
        raise ValueError("Precision is missing despite flagged rows")

    expected_flip_counts = {
        scenario_id: int(round(
            int(metrics.loc[metrics["scenario_id"] == scenario_id, "row_count"].iloc[0])
            * int(metrics.loc[metrics["scenario_id"] == scenario_id, "noise_percent"].iloc[0])
            / 100
        ))
        for scenario_id in expected_scenarios
    }
    if (truth["original_label"] == truth["flipped_label"]).any():
        raise ValueError("A recorded flipped row retained its original label")
    unknown_truth_scenarios = set(truth["scenario_id"].astype(str)) - expected_scenarios
    if unknown_truth_scenarios:
        raise ValueError("Flip-truth file references an unknown scenario")
    actual_flip_counts = truth.groupby("scenario_id").size().to_dict()
    for scenario_id, expected_count in expected_flip_counts.items():
        if int(actual_flip_counts.get(scenario_id, 0)) != expected_count:
            raise ValueError(
                f"{scenario_id} records {actual_flip_counts.get(scenario_id, 0)} "
                f"flips; expected {expected_count}"
            )

    dataset_classes = {}
    if "class_count" in metrics.columns:
        for dataset, class_counts in metrics.groupby("dataset")["class_count"].unique().items():
            if len(class_counts) != 1:
                raise ValueError(f"{dataset} reports inconsistent class counts")
            dataset_classes[dataset] = int(class_counts[0])

    default_metrics = metrics[
        (metrics["method"] == "auditor")
        & (metrics["confidence_threshold"] == text_service.LABEL_NOISE_CONFIDENCE)
        & (metrics["noise_percent"] == 0)
    ].drop_duplicates("scenario_id")
    clean_rates = default_metrics.groupby("dataset")["flagged_share"].mean().to_dict()
    cleanlab_rates = (
        metrics[(metrics["method"] == "cleanlab") & (metrics["noise_percent"] == 0)]
        .drop_duplicates("scenario_id")
        .groupby("dataset")["flagged_share"]
        .mean()
        .to_dict()
    )
    return {
        "scenario_count": len(expected_scenarios),
        "metric_rows": len(metrics),
        "flipped_rows": len(truth),
        "thresholds": actual_thresholds,
        "dataset_rows": {
            dataset: int(sizes[0]) for dataset, sizes in sizes_by_dataset.items()
        },
        "dataset_classes": dataset_classes,
        "clean_rates": clean_rates,
        "cleanlab_rates": cleanlab_rates,
    }


def validate_result_directory(
    results_dir: Path,
    sample_size: int,
    expected_thresholds: tuple[float, ...] | None = CONFIDENCE_CANDIDATES,
) -> dict:
    metrics = pd.read_csv(results_dir / "benchmark_metrics.csv")
    truth = pd.read_csv(results_dir / "flipped_rows.csv")
    expected_scenarios = {
        f"{dataset}|{mode}|{rate}|{seed}"
        for dataset in DATASETS
        for mode in NOISE_MODES
        for rate in NOISE_RATES
        for seed in SEEDS
    }
    return validate_result_frames(
        metrics,
        truth,
        expected_scenarios,
        sample_size,
        expected_thresholds,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Validate complete, reproducible label-noise benchmark outputs."
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "results",
    )
    parser.add_argument("--sample-size", type=int, required=True)
    parser.add_argument(
        "--allow-prior-thresholds",
        action="store_true",
        help="Accept any complete threshold grid containing production cutoff 0.25.",
    )
    args = parser.parse_args()
    if args.sample_size < 1:
        parser.error("--sample-size must be positive")

    result = validate_result_directory(
        args.results_dir,
        args.sample_size,
        None if args.allow_prior_thresholds else CONFIDENCE_CANDIDATES,
    )
    print(
        f"PASS: {result['scenario_count']} scenarios, "
        f"{result['metric_rows']:,} metric rows, "
        f"{result['flipped_rows']:,} flipped-row records."
    )
    print(
        "Thresholds: "
        + ", ".join(f"{threshold:.2f}" for threshold in result["thresholds"])
        + f" (highest tested: {max(result['thresholds']):.2f}; "
        f"production remains {text_service.LABEL_NOISE_CONFIDENCE:.2f})"
    )
    for dataset in sorted(result["dataset_rows"]):
        classes = result["dataset_classes"].get(dataset, "not recorded")
        print(
            f"{dataset}: {result['dataset_rows'][dataset]} rows, "
            f"{classes} classes, clean flagged share at 0.25="
            f"{result['clean_rates'][dataset]:.3f}, "
            f"Cleanlab clean flagged share={result['cleanlab_rates'][dataset]:.3f}"
        )


if __name__ == "__main__":
    main()
