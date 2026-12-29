import pandas as pd
import pytest

from validate_benchmark_results import validate_result_frames


def _result_frames():
    scenario_ids = {"toy|random|0|1", "toy|random|20|1"}
    rows = []
    for scenario_id, rate, injected in (
        ("toy|random|0|1", 0, 0),
        ("toy|random|20|1", 20, 4),
    ):
        for method, cutoff in (("auditor", 0.25), ("cleanlab", None)):
            rows.append(
                {
                    "dataset": "toy",
                    "scenario_id": scenario_id,
                    "noise_mode": "random",
                    "noise_percent": rate,
                    "seed": 1,
                    "method": method,
                    "confidence_threshold": cutoff,
                    "row_count": 20,
                    "class_count": 2,
                    "injected_count": injected,
                    "flagged_count": 0,
                    "true_positive": 0,
                    "false_positive": 0,
                    "false_negative": injected,
                    "precision": None,
                    "recall": None if rate == 0 else 0.0,
                    "f1": None if rate == 0 else 0.0,
                    "flagged_share": 0.0,
                    "clean_flagged_share": 0.0,
                }
            )
    truth = pd.DataFrame(
        [
            {
                "scenario_id": "toy|random|20|1",
                "dataset": "toy",
                "noise_mode": "random",
                "noise_percent": 20,
                "seed": 1,
                "sample_row_index": index,
                "source_row_id": str(index),
                "original_label": "negative",
                "flipped_label": "positive",
            }
            for index in range(4)
        ]
    )
    return pd.DataFrame(rows), truth, scenario_ids


def test_result_validator_accepts_undefined_precision_for_no_predictions():
    metrics, truth, scenarios = _result_frames()

    summary = validate_result_frames(
        metrics,
        truth,
        scenarios,
        sample_size=20,
        expected_thresholds=(0.25,),
    )

    assert summary["scenario_count"] == 2
    assert summary["metric_rows"] == 4
    assert summary["flipped_rows"] == 4
    assert summary["dataset_classes"] == {"toy": 2}


def test_result_validator_rejects_flip_records_that_did_not_change_labels():
    metrics, truth, scenarios = _result_frames()
    truth.loc[0, "flipped_label"] = "negative"

    with pytest.raises(ValueError, match="retained its original label"):
        validate_result_frames(
            metrics,
            truth,
            scenarios,
            sample_size=20,
            expected_thresholds=(0.25,),
        )
