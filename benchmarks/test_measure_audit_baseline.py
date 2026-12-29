import csv
import sys

import pytest

from measure_audit_baseline import (
    _incomplete_expected_checks,
    _write_repeatable_sample,
    main,
)


def test_repeatable_sample_has_stable_contents_and_text_duplicates(tmp_path):
    first = tmp_path / "first.csv"
    second = tmp_path / "second.csv"

    _write_repeatable_sample(first, 40)
    _write_repeatable_sample(second, 40)

    assert first.read_bytes() == second.read_bytes()
    with first.open(encoding="utf-8", newline="") as sample_file:
        rows = list(csv.DictReader(sample_file))
    assert len(rows) == 40
    assert len({row["text"] for row in rows}) == 32
    assert sum(row["split"] == "train" for row in rows) == 32
    assert sum(row["split"] == "test" for row in rows) == 8


def test_repeatable_sample_requires_thirty_rows(tmp_path):
    with pytest.raises(ValueError, match="at least 30"):
        _write_repeatable_sample(tmp_path / "too-small.csv", 29)


def test_baseline_requires_every_expected_check_to_complete():
    statuses = {
        "missing_values": "completed",
        "class_balance": "completed",
        "duplicates": "completed",
        "semantic_inconsistencies": "completed",
        "label_noise_issues": "skipped",
        "spurious_correlations": "completed",
        "semantic_consistency": "completed",
        "label_noise": "completed",
        "domain_relevance": "completed",
        "text_duplicate_analysis": "completed",
        "train_test_leakage": "completed",
    }

    assert _incomplete_expected_checks(statuses) == {"label_noise_issues": "skipped"}


def test_baseline_refuses_to_overwrite_reports(tmp_path, monkeypatch):
    report_path = tmp_path / "existing.json"
    report_path.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(
        sys,
        "argv",
        ["measure_audit_baseline.py", "--report", str(report_path)],
    )

    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        main()
