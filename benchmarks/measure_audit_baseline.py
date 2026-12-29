from __future__ import annotations

import argparse
import asyncio
import csv
import ctypes
import hashlib
import json
import os
import platform
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
BACKEND = ROOT / "backend"
sys.path.insert(0, str(BACKEND))
EXPECTED_AUDIT_CHECKS = (
    "missing_values",
    "class_balance",
    "duplicates",
    "semantic_inconsistencies",
    "label_noise_issues",
    "spurious_correlations",
    "semantic_consistency",
    "label_noise",
    "domain_relevance",
    "text_duplicate_analysis",
    "train_test_leakage",
)

# The baseline command should never start a model download implicitly.
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"


def _write_repeatable_sample(path: Path, rows: int) -> None:
    if rows < 30:
        raise ValueError("--rows must be at least 30 for a useful text-audit baseline")

    path.parent.mkdir(parents=True, exist_ok=True)
    unique_count = max(6, int(rows * 0.8))
    examples = {
        "billing": [
            "My latest invoice lists an unexpected processing fee that was not on the prior statement.",
            "The subscription renewal charged my card twice, and I need one payment reversed.",
            "A refund for the returned headphones has not reached my bank account.",
            "Could you send a tax breakdown for the annual plan purchase?",
            "Checkout rejects my replacement card after the old payment method expired.",
            "The monthly membership price changed after I upgraded the plan.",
            "Please correct the company name and tax address printed on my receipt.",
            "I was billed after cancelling before the renewal date.",
            "The accepted discount code did not reduce the final order total.",
            "I need to split a large invoice into installments before its due date.",
            "A foreign transaction charge appeared on my statement for a local purchase.",
            "The remaining gift voucher balance disappeared during checkout.",
            "My bank shows a pending charge and the store also captured the payment.",
            "An extra seat was added to our team plan and appeared on this month's bill.",
            "The payment page timed out but the transaction still posted to my account.",
            "Please explain the difference between the quoted price and invoice total.",
        ],
        "technical_support": [
            "The Android application closes whenever I attach a photo to a message.",
            "Our office router loses its wireless connection every few minutes after reboot.",
            "The desktop installer stops midway and displays an error on my computer.",
            "Bluetooth headphones cannot pair with the tablet after both devices reset.",
            "The mobile screen stays blank after installing the latest update.",
            "A file upload stalls at completion and never appears in the shared folder.",
            "Keyboard shortcuts stopped working in the browser editor after an update.",
            "The network printer is visible but every job remains queued.",
            "Signing in returns me to the login page instead of opening the dashboard.",
            "The microphone is silent in video calls although system settings enable it.",
            "My smartwatch will not sync step counts with the paired phone.",
            "The website freezes when I open a large project folder in the file browser.",
            "The application cannot find the camera even though another program can use it.",
            "A USB device disconnects whenever the laptop wakes from sleep.",
            "The password reset link opens a page that never finishes loading.",
            "Search results disappear when I change pages in the desktop client.",
        ],
    }
    with path.open("w", encoding="utf-8", newline="") as sample_file:
        writer = csv.writer(sample_file, lineterminator="\n")
        writer.writerow(["id", "text", "label", "split"])
        for row_index in range(rows):
            source_index = row_index % unique_count
            label = "billing" if source_index % 2 == 0 else "technical_support"
            template_index = (source_index // 2) % len(examples[label])
            writer.writerow(
                [
                    f"row-{row_index:05d}",
                    f"{examples[label][template_index]} Reference {source_index:05d}.",
                    label,
                    "train" if row_index < unique_count else "test",
                ]
            )


def _incomplete_expected_checks(check_status: dict[str, str]) -> dict[str, str]:
    return {
        check: check_status.get(check, "missing")
        for check in EXPECTED_AUDIT_CHECKS
        if check_status.get(check) != "completed"
    }


def _memory_snapshot() -> dict[str, float | None]:
    if sys.platform == "win32":
        from ctypes import wintypes

        class ProcessMemoryCounters(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        psapi.GetProcessMemoryInfo.argtypes = [
            wintypes.HANDLE,
            ctypes.POINTER(ProcessMemoryCounters),
            wintypes.DWORD,
        ]
        psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
        counters = ProcessMemoryCounters()
        counters.cb = ctypes.sizeof(counters)
        if not psapi.GetProcessMemoryInfo(
            kernel32.GetCurrentProcess(),
            ctypes.byref(counters),
            counters.cb,
        ):
            raise ctypes.WinError(ctypes.get_last_error())
        return {
            "peak_working_set_mb": counters.PeakWorkingSetSize / (1024 * 1024),
            "current_working_set_mb": counters.WorkingSetSize / (1024 * 1024),
        }

    import resource

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    peak_bytes = peak if sys.platform == "darwin" else peak * 1024
    return {
        "peak_working_set_mb": peak_bytes / (1024 * 1024),
        "current_working_set_mb": None,
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Measure a repeatable full-audit baseline and save JSON results."
    )
    parser.add_argument("--rows", type=int, default=256)
    parser.add_argument(
        "--sample-file",
        type=Path,
        default=Path(tempfile.gettempdir())
        / "dataset-quality-auditor"
        / "audit_baseline_sample.csv",
        help="CSV to audit; generated deterministically when this is omitted.",
    )
    parser.add_argument(
        "--use-existing-sample",
        action="store_true",
        help="Do not overwrite --sample-file; require it to exist.",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=ROOT / "benchmarks" / "audit_baseline_after.json",
    )
    parser.add_argument(
        "--full-report",
        type=Path,
        help="Optional path for the full serialized audit response.",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    report_path = args.report.resolve()
    full_report_path = args.full_report.resolve() if args.full_report else None
    requested_paths = [report_path]
    if full_report_path is not None:
        requested_paths.append(full_report_path)
    if len(set(requested_paths)) != len(requested_paths):
        raise ValueError("Summary and full report paths must be different")
    existing_paths = [path for path in requested_paths if path.exists()]
    if existing_paths:
        raise FileExistsError(
            "Refusing to overwrite report file(s): "
            + ", ".join(str(path) for path in existing_paths)
        )

    sample_path = args.sample_file.resolve()
    if args.use_existing_sample:
        if not sample_path.is_file():
            raise FileNotFoundError(f"Sample file does not exist: {sample_path}")
    else:
        _write_repeatable_sample(sample_path, args.rows)

    sample_bytes = sample_path.read_bytes()
    sample_hash = hashlib.sha256(sample_bytes).hexdigest()

    from fastapi import BackgroundTasks
    import pandas as pd

    from routers.full_audit import run_full_dataset_audit
    from schemas.tabular_schemas import FullAuditRequest
    from services.text_service import get_embedding_model
    from storage import store_file_bytes

    model_warmup_started = time.perf_counter()
    get_embedding_model()
    model_warmup_seconds = time.perf_counter() - model_warmup_started
    frame = pd.read_csv(sample_path)
    unique_text_count = int(frame["text"].nunique())
    file_id = store_file_bytes(sample_bytes)
    background_tasks = BackgroundTasks()
    request = FullAuditRequest(
        file_id=file_id,
        text_column="text",
        label_column="label",
        project_intent="Classify customer billing questions and technical support requests.",
        split_column="split",
    )

    memory_before = _memory_snapshot()
    audit_started = time.perf_counter()
    response = asyncio.run(run_full_dataset_audit(request, background_tasks))
    route_seconds = time.perf_counter() - audit_started

    background_started = time.perf_counter()
    asyncio.run(background_tasks())
    background_seconds = time.perf_counter() - background_started
    end_to_end_seconds = route_seconds + background_seconds
    memory_after = _memory_snapshot()

    peak_before = memory_before["peak_working_set_mb"]
    peak_after = memory_after["peak_working_set_mb"]
    incomplete_checks = _incomplete_expected_checks(response.check_status)
    report = {
        "measured_at_utc": datetime.now(timezone.utc).isoformat(),
        "measurement": (
            "Warm-model full-audit route call with an explicit train/test split "
            "and project intent, followed by queued background tasks; excludes "
            "process startup and HTTP transport."
        ),
        "platform": platform.platform(),
        "python_version": platform.python_version(),
        "embedding_model": "all-MiniLM-L6-v2",
        "model_warmup_seconds": round(model_warmup_seconds, 3),
        "sample_file": str(sample_path),
        "sample_sha256": sample_hash,
        "row_count": int(len(frame)),
        "training_row_count": int((frame["split"] == "train").sum()),
        "test_row_count": int((frame["split"] == "test").sum()),
        "unique_text_count": unique_text_count,
        "duplicate_text_rows": int(len(frame) - unique_text_count),
        "sample_file_bytes": len(sample_bytes),
        "audit_route_seconds": round(route_seconds, 3),
        "background_tasks_seconds": round(background_seconds, 3),
        "end_to_end_audit_seconds": round(end_to_end_seconds, 3),
        "baseline_current_working_set_mb": memory_before["current_working_set_mb"],
        "peak_working_set_mb": round(float(peak_after), 2),
        "peak_working_set_increase_during_audit_mb": round(
            max(0.0, float(peak_after) - float(peak_before)),
            2,
        ),
        "overall_score": response.overall_score,
        "grade": response.grade,
        "check_status": response.check_status,
        "check_reasons": response.check_reasons,
        "queued_background_task_count": len(background_tasks.tasks),
    }

    report_path.parent.mkdir(parents=True, exist_ok=True)
    with report_path.open("x", encoding="utf-8") as report_file:
        report_file.write(json.dumps(report, indent=2) + "\n")
    if full_report_path is not None:
        full_report_path.parent.mkdir(parents=True, exist_ok=True)
        with full_report_path.open("x", encoding="utf-8") as full_report_file:
            full_report_file.write(
                json.dumps(response.model_dump(mode="json"), indent=2) + "\n"
            )
    print(f"Sample CSV: {sample_path}")
    print(f"Sample SHA-256: {sample_hash}")
    print(
        "Rows (train/test) / unique texts: "
        f"{len(frame)} ({report['training_row_count']}/{report['test_row_count']}) / "
        f"{unique_text_count}"
    )
    print(f"Audit route: {route_seconds:.3f}s")
    print(f"Queued background tasks: {background_seconds:.3f}s")
    print(f"End-to-end audit: {end_to_end_seconds:.3f}s")
    print(f"Peak working set: {peak_after:.2f} MB")
    print(f"Report: {report_path}")
    if full_report_path is not None:
        print(f"Full audit report: {full_report_path}")
    print("Check status: " + json.dumps(response.check_status, sort_keys=True))
    if response.check_reasons:
        print("Check reasons: " + json.dumps(response.check_reasons, sort_keys=True))
    if incomplete_checks:
        raise RuntimeError(
            "Baseline sample has incomplete expected checks: "
            f"{incomplete_checks}. See {report_path} for per-check reasons."
        )


if __name__ == "__main__":
    main()
