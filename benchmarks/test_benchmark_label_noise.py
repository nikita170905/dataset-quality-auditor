import numpy as np

from benchmark_label_noise import (
    _metrics,
    _read_scenario_checkpoint,
    _write_scenario_checkpoint,
    inject_label_noise,
)


def test_random_flip_injection_is_deterministic_and_exact():
    labels = np.array(["a", "b", "c"] * 100)

    first, first_flips = inject_label_noise(labels, 20, "random", 17)
    second, second_flips = inject_label_noise(labels, 20, "random", 17)

    assert len(first_flips) == 60
    assert np.array_equal(first_flips, second_flips)
    assert np.array_equal(first, second)
    assert np.all(first[first_flips] != labels[first_flips])


def test_class_specific_flips_follow_deterministic_transition_map():
    labels = np.array(["a", "b", "c"] * 100)

    noisy, flipped = inject_label_noise(labels, 20, "class_specific", 42)

    assert len(flipped) == 60
    assert np.array_equal(noisy[flipped], np.array(["b" if label == "a" else "c" if label == "b" else "a" for label in labels[flipped]]))


def test_metrics_report_precision_recall_f1_and_flagged_share():
    scores = _metrics(np.array([0, 1, 2]), np.array([0, 2]), row_count=10)

    assert scores["precision"] == 2 / 3
    assert scores["recall"] == 1
    assert scores["f1"] == 0.8
    assert scores["flagged_share"] == 0.3


def test_f1_is_zero_when_no_rows_are_flagged_despite_known_noise():
    scores = _metrics(np.array([], dtype=int), np.array([3, 7]), row_count=10)

    assert scores["precision"] is None
    assert scores["recall"] == 0
    assert scores["f1"] == 0


def test_scenario_checkpoint_can_be_resumed_and_rejects_other_configs(tmp_path):
    checkpoint = tmp_path / "checkpoints" / "scenario.json"
    metric_rows = [{"scenario_id": "toy|random|5|13", "f1": 0.5}]
    truth_rows = [{"scenario_id": "toy|random|5|13", "sample_row_index": 2}]

    _write_scenario_checkpoint(
        checkpoint,
        "configuration-a",
        "toy|random|5|13",
        metric_rows,
        truth_rows,
    )

    assert _read_scenario_checkpoint(
        checkpoint,
        "configuration-a",
        "toy|random|5|13",
    ) == (metric_rows, truth_rows)
    assert _read_scenario_checkpoint(
        checkpoint,
        "configuration-b",
        "toy|random|5|13",
    ) is None
