from __future__ import annotations

import io
import json
import logging
import asyncio
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from typing import Optional

import pandas as pd
from fastapi import APIRouter, BackgroundTasks, HTTPException, status
from fastapi.responses import StreamingResponse

from schemas.tabular_schemas import (
    AugmentationStrategy,
    FullAuditRequest,
    HealthScoreReport,
    IssueItem,
)
from services.advisor import generate_augmentation_strategies, generate_issues
from services.confidence_service import build_check_confidence
from services.scorer import compute_health_score
from services.tabular_service import compute_tabular_audit
from services.text_service import (
    AuditEmbeddingCache,
    LabelNoiseCheckSkippedError,
    compute_label_noise_analysis,
    compute_domain_relevance,
    compute_semantic_consistency_score,
    detect_semantic_inconsistencies,
    detect_spurious_correlations,
    detect_text_duplicates,
    get_text_check_row_counts,
    resolve_train_test_frames,
)
from services.rag_service import ingest_dataset
from storage import audit_file_lease, get_file_bytes

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/audit", tags=["Full Audit"])

# Configure dedicated background thread worker pool for CPU-bound tasks
executor = ThreadPoolExecutor(max_workers=3)
AUTO_TEXT_COLUMN = "__auto_dataset_text"


def _resolve_analysis_text(
    df: pd.DataFrame,
    requested_text_column: str | None,
    label_column: str,
    exclude_column: str | None = None,
) -> tuple[pd.DataFrame, str]:
    """Use the inferred text column or serialize feature rows for any dataset type."""
    if requested_text_column and requested_text_column in df.columns:
        return df, requested_text_column

    feature_columns = [
        column for column in df.columns
        if column != label_column and column != exclude_column
    ]
    source_columns = feature_columns or list(df.columns)
    analysis_df = df.copy()
    analysis_df[AUTO_TEXT_COLUMN] = analysis_df[source_columns].apply(
        lambda row: " | ".join(
            f"{column}: {value}"
            for column, value in row.items()
            if pd.notna(value) and str(value).strip()
        ),
        axis=1,
    )
    return analysis_df, AUTO_TEXT_COLUMN


def _load_optional_test_frame(request: FullAuditRequest) -> pd.DataFrame | None:
    if request.test_file_id and request.split_column:
        raise ValueError("Provide either test_file_id or split_column, not both")
    if not request.test_file_id:
        return None
    test_bytes = get_file_bytes(request.test_file_id)
    if test_bytes is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Test file not found. Upload it first via POST /upload",
        )
    try:
        return pd.read_csv(io.BytesIO(test_bytes))
    except Exception as exc:
        logger.error(
            "Failed to parse test file bytes for file_id=%s: %s",
            request.test_file_id,
            exc,
            exc_info=True,
        )
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Test file could not be parsed as CSV: {exc}",
        ) from exc


_TEXT_CHECK_LABELS = {
    "semantic_inconsistencies": "semantic inconsistency check",
    "label_noise_analysis": "label noise analysis",
    "spurious_correlations": "spurious correlation check",
    "semantic_consistency_score": "semantic consistency score",
    "text_duplicate_analysis": "duplicate & leakage analysis",
}


async def run_text_audits_parallel(
    df: pd.DataFrame,
    text_col: str,
    label_col: str,
    test_df: pd.DataFrame | None = None,
    test_text_col: str | None = None,
    embedding_cache: AuditEmbeddingCache | None = None,
    on_check_complete=None,
) -> tuple[list, list, dict, float | None, float | None, dict[str, str], dict | None, dict[str, str]]:
    """Executes NLP and Cleanlab validation passes concurrently across separate worker threads.

    Args:
        df: The target pandas DataFrame.
        text_col: Name of the textual analysis column.
        label_col: Name of the assigned dataset category column.
        on_check_complete: Optional callback called with (check_name, status) as each check finishes.

    Returns the check results, nullable scores, and explicit status for each check.
    """
    loop = asyncio.get_running_loop()
    embedding_cache = embedding_cache or AuditEmbeddingCache()

    async def run(check_name, fn, failure_result, *args, **kwargs):
        try:
            task = partial(fn, *args, **kwargs)
            outcome = (await loop.run_in_executor(executor, task), "completed", None)
        except LabelNoiseCheckSkippedError as exc:
            logger.info("Parallel text check %s skipped: %s", fn.__name__, exc)
            outcome = (failure_result, "skipped", str(exc))
        except Exception as e:
            logger.error(f"Parallel streaming sub-task function {fn.__name__} failed: {e}", exc_info=True)
            outcome = (failure_result, "failed", None)
        if on_check_complete is not None:
            on_check_complete(check_name, outcome[1])
        return outcome

    results = await asyncio.gather(
        run(
            "semantic_inconsistencies",
            detect_semantic_inconsistencies,
            [],
            df,
            text_col,
            label_col,
            embedding_cache=embedding_cache,
        ),
        run(
            "label_noise_analysis",
            compute_label_noise_analysis,
            ([], None),
            df,
            text_col,
            label_col,
            embedding_cache=embedding_cache,
        ),
        run(
            "spurious_correlations",
            detect_spurious_correlations,
            {},
            df,
            text_col,
            label_col,
        ),
        run(
            "semantic_consistency_score",
            compute_semantic_consistency_score,
            None,
            df,
            text_col,
            label_col,
            embedding_cache=embedding_cache,
        ),
        run(
            "text_duplicate_analysis",
            detect_text_duplicates,
            None,
            df,
            text_col,
            test_df,
            test_text_col,
            embedding_cache=embedding_cache,
        ),
    )
    label_noise_status = results[1][1]
    check_status = {
        "semantic_inconsistencies": results[0][1],
        "label_noise_issues": label_noise_status,
        "spurious_correlations": results[2][1],
        "semantic_consistency_score": results[3][1],
        "label_noise_score": label_noise_status,
        "text_duplicate_analysis": results[4][1],
        "train_test_leakage": (
            results[4][1] if test_df is not None else "skipped"
        ),
    }
    check_reasons = {
        check: reason
        for check, reason in (
            ("label_noise_issues", results[1][2]),
            ("label_noise_score", results[1][2]),
        )
        if reason
    }
    return (
        results[0][0],
        results[1][0][0],
        results[2][0],
        results[3][0],
        results[1][0][1],
        check_status,
        results[4][0],
        check_reasons,
    )


@router.post("/full", response_model=HealthScoreReport)
@audit_file_lease(
    lambda arguments: (
        arguments["request"].file_id,
        arguments["request"].test_file_id,
    )
)
async def run_full_dataset_audit(
    request: FullAuditRequest,
    background_tasks: BackgroundTasks,
) -> HealthScoreReport:
    """Orchestrates a synchronous end-to-end dataset quality evaluation pass using non-blocking thread workers.

    Args:
        request: FullAuditRequest containing file_id, label_column, and optional text_column.

    Returns:
        HealthScoreReport with aggregated tabular, text, score, issues and strategies.
    """
    file_bytes = await asyncio.to_thread(get_file_bytes, request.file_id)
    if file_bytes is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="File not found. Upload via POST /upload",
        )

    try:
        df = await asyncio.to_thread(pd.read_csv, io.BytesIO(file_bytes))
    except Exception as exc:
        logger.error("Failed to parse stored CSV bytes for file_id=%s: %s", request.file_id, exc, exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Failed to parse CSV file: {exc}",
        )

    if request.label_column not in df.columns:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"label_column '{request.label_column}' not found.",
        )

    if request.test_text_column and not request.test_file_id:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="test_text_column requires test_file_id",
        )
    try:
        test_df = await asyncio.to_thread(_load_optional_test_frame, request)
        training_df, test_df = await asyncio.to_thread(
            resolve_train_test_frames,
            df,
            test_df,
            request.split_column,
            request.train_split_value,
            request.test_split_value,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        )
    if test_df is not None:
        if not request.text_column or request.text_column not in training_df.columns:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="text_column is required and must exist in the training data for leakage checks",
            )
        test_text_column = request.test_text_column or request.text_column
        if test_text_column not in test_df.columns:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Test text column '{test_text_column}' not found.",
            )

    try:
        tabular_result = await asyncio.to_thread(
            compute_tabular_audit,
            request.file_id,
            df,
            request.label_column,
            request.schema_rules,
        )
        if hasattr(tabular_result, "model_dump"):
            tabular_result = tabular_result.model_dump()
    except Exception as exc:
        logger.error("Tabular audit failed for file_id=%s: %s", request.file_id, exc, exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Tabular audit failed: {str(exc)}",
        )

    text_result: Optional[dict] = None
    check_reasons: dict[str, str] = {}
    domain_result: dict = {"domain_suitability_score": None, "domain_warning": None}
    domain_status = "skipped"
    embedding_cache = AuditEmbeddingCache()
    analysis_df, analysis_text_column = await asyncio.to_thread(
        _resolve_analysis_text,
        training_df,
        request.text_column,
        request.label_column,
        request.split_column,
    )
    if analysis_text_column:

        (
            semantic_inconsistencies,
            label_noise_issues,
            spurious_correlations,
            semantic_score,
            label_noise_score,
            check_status,
            duplicate_analysis,
            check_reasons,
        ) = await run_text_audits_parallel(
            analysis_df,
            analysis_text_column,
            request.label_column,
            test_df,
            request.test_text_column or request.text_column,
            embedding_cache,
        )

        # Domain-aware relevance: only when the user supplied a project intent.
        if request.project_intent:
            try:
                domain_result = await asyncio.to_thread(
                    compute_domain_relevance,
                    analysis_df,
                    analysis_text_column,
                    request.project_intent,
                    embedding_cache=embedding_cache,
                )
                domain_status = (
                    "completed" if domain_result["domain_suitability_score"] is not None else "failed"
                )
            except Exception as exc:
                logger.error("Domain relevance check failed for file_id=%s: %s", request.file_id, exc, exc_info=True)
                domain_status = "failed"

        check_row_counts = await asyncio.to_thread(
            _checked_text_row_counts,
            analysis_df,
            analysis_text_column,
            request.label_column,
            check_status,
            domain_status,
        )
        text_result = {
            "row_count": len(df),
            "training_row_count": len(training_df),
            "text_column": analysis_text_column,
            "text_is_synthetic": analysis_text_column == AUTO_TEXT_COLUMN,
            "label_column": request.label_column,
            "semantic_inconsistencies": semantic_inconsistencies,
            "label_noise_issues": label_noise_issues,
            "spurious_correlations": spurious_correlations,
            "semantic_consistency_score": semantic_score,
            "label_noise_score": label_noise_score,
            "label_noise_checked_rows": check_row_counts["label_noise_issues"],
            "check_row_counts": check_row_counts,
            "check_status": check_status,
            "check_reasons": check_reasons,
            "domain_check_status": domain_status,
            "domain_suitability_score": domain_result["domain_suitability_score"],
            "domain_warning": domain_result["domain_warning"],
            "duplicate_analysis": duplicate_analysis,
            "train_test_leakage": (
                duplicate_analysis.get("train_test_leakage")
                if duplicate_analysis is not None
                else None
            ),
        }
        background_tasks.add_task(
            ingest_dataset,
            analysis_df.copy(),
            request.file_id,
            analysis_text_column,
            request.label_column,
            embedding_cache,
        )

    score_data = compute_health_score(tabular_result, text_result)
    issues_list = generate_issues(tabular_result, text_result, score_data["score_breakdown"])
    strategies_list = generate_augmentation_strategies(tabular_result, text_result, issues_list)

    return HealthScoreReport(
        file_id=request.file_id,
        overall_score=score_data["overall_score"],
        score_breakdown=score_data["score_breakdown"],
        grade=score_data["grade"],
        issues=[IssueItem(**issue) for issue in issues_list],
        augmentation_strategies=[AugmentationStrategy(**strategy) for strategy in strategies_list],
        tabular_summary=tabular_result,
        text_summary=text_result,
        check_status=_build_full_check_status(text_result),
        check_reasons=(text_result or {}).get("check_reasons", {}),
        check_confidence=build_check_confidence(
            tabular_result,
            text_result,
            _build_full_check_status(text_result),
            class_count=int(training_df[request.label_column].nunique()),
            check_reasons=(text_result or {}).get("check_reasons", {}),
        ),
        domain_suitability_score=domain_result["domain_suitability_score"],
        domain_warning=domain_result["domain_warning"],
    )


def _build_full_check_status(text_result: dict | None) -> dict[str, str]:
    """Expose the outcome of every full-audit dimension in the report."""
    status_map = {
        "missing_values": "completed",
        "class_balance": "completed",
        "duplicates": "completed",
        "semantic_inconsistencies": "skipped",
        "label_noise_issues": "skipped",
        "spurious_correlations": "skipped",
        "semantic_consistency": "skipped",
        "label_noise": "skipped",
        "domain_relevance": "skipped",
        "text_duplicate_analysis": "skipped",
        "train_test_leakage": "skipped",
    }
    if text_result is None:
        return status_map

    text_status = text_result.get("check_status", {})
    status_map.update(
        {
            "semantic_inconsistencies": text_status.get("semantic_inconsistencies", "failed"),
            "label_noise_issues": text_status.get("label_noise_issues", "failed"),
            "spurious_correlations": text_status.get("spurious_correlations", "failed"),
            "semantic_consistency": text_status.get("semantic_consistency_score", "failed"),
            "label_noise": text_status.get("label_noise_score", "failed"),
            "domain_relevance": text_result.get("domain_check_status", "skipped"),
            "text_duplicate_analysis": text_status.get(
                "text_duplicate_analysis", "failed"
            ),
            "train_test_leakage": text_status.get("train_test_leakage", "skipped"),
        }
    )
    return status_map


def _checked_text_row_counts(
    df: pd.DataFrame,
    text_column: str,
    label_column: str,
    check_status: dict[str, str],
    domain_status: str,
) -> dict[str, int]:
    row_counts = get_text_check_row_counts(df, text_column, label_column)
    for check_name, status_value in check_status.items():
        if check_name in row_counts and status_value != "completed":
            row_counts[check_name] = 0
    if domain_status != "completed":
        row_counts["domain_relevance"] = 0
    return row_counts


@router.post("/full/stream")
@audit_file_lease(
    lambda arguments: (
        arguments["request"].file_id,
        arguments["request"].test_file_id,
    )
)
async def audit_full_streaming(
    request: FullAuditRequest,
    background_tasks: BackgroundTasks,
) -> StreamingResponse:
    """Orchestrates an end-to-end dataset quality evaluation pass by pushing

    real-time progress telemetry frames via Server-Sent Events (SSE).
    """
    async def event_stream():
        def send(stage: str, pct: int, message: str) -> str:
            payload = json.dumps({
                "stage": stage,
                "progress": pct,
                "message": message
            })
            return f"data: {payload}\n\n"

        yield send("upload", 5, "Loading dataset from session cache...")
        file_bytes = await asyncio.to_thread(get_file_bytes, request.file_id)
        if not file_bytes:
            yield send("error", 0, "File not found. Upload via POST /upload")
            return

        try:
            df = await asyncio.to_thread(pd.read_csv, io.BytesIO(file_bytes))
        except Exception as exc:
            yield send("error", 0, f"Failed to parse CSV file: {str(exc)}")
            return

        if request.label_column not in df.columns:
            yield send("error", 0, f"label_column '{request.label_column}' not found.")
            return

        if request.test_text_column and not request.test_file_id:
            yield send("error", 0, "test_text_column requires test_file_id")
            return
        try:
            test_df = await asyncio.to_thread(_load_optional_test_frame, request)
            training_df, test_df = await asyncio.to_thread(
                resolve_train_test_frames,
                df,
                test_df,
                request.split_column,
                request.train_split_value,
                request.test_split_value,
            )
        except HTTPException as exc:
            yield send("error", 0, str(exc.detail))
            return
        except ValueError as exc:
            yield send("error", 0, str(exc))
            return
        if test_df is not None:
            if not request.text_column or request.text_column not in training_df.columns:
                yield send(
                    "error",
                    0,
                    "text_column is required and must exist in the training data for leakage checks",
                )
                return
            test_text_column = request.test_text_column or request.text_column
            if test_text_column not in test_df.columns:
                yield send("error", 0, f"Test text column '{test_text_column}' not found.")
                return

        yield send("tabular", 15, "Running tabular audit, schema validation, outliers, and profile...")
        try:
            tabular_result = await asyncio.to_thread(
                compute_tabular_audit,
                request.file_id,
                df,
                request.label_column,
                request.schema_rules,
            )
            if hasattr(tabular_result, "model_dump"):
                tabular_result = tabular_result.model_dump()
        except Exception as exc:
            yield send("error", 0, f"Tabular audit failed: {str(exc)}")
            return

        yield send("tabular", 30, "Tabular audit complete. Starting 5 parallel text checks...")
        text_result = None
        check_reasons: dict[str, str] = {}
        domain_result: dict = {"domain_suitability_score": None, "domain_warning": None}
        domain_status = "skipped"
        embedding_cache = AuditEmbeddingCache()
        analysis_df, analysis_text_column = await asyncio.to_thread(
            _resolve_analysis_text,
            training_df,
            request.text_column,
            request.label_column,
            request.split_column,
        )
        if analysis_text_column:
            progress_queue: asyncio.Queue[tuple[str, str] | None] = asyncio.Queue()

            async def _run_parallel_with_progress():
                try:
                    return await run_text_audits_parallel(
                        analysis_df,
                        analysis_text_column,
                        request.label_column,
                        test_df,
                        request.test_text_column or request.text_column,
                        embedding_cache,
                        on_check_complete=lambda name, status_val: progress_queue.put_nowait(
                            (name, status_val)
                        ),
                    )
                finally:
                    progress_queue.put_nowait(None)

            parallel_task = asyncio.create_task(_run_parallel_with_progress())
            completed_checks = 0
            total_checks = len(_TEXT_CHECK_LABELS)
            while True:
                event = await progress_queue.get()
                if event is None:
                    break
                check_name, check_outcome = event
                completed_checks += 1
                pct = 30 + int((completed_checks / total_checks) * 50)
                label = _TEXT_CHECK_LABELS.get(check_name, check_name.replace("_", " "))
                verb = (
                    "Completed"
                    if check_outcome == "completed"
                    else "Skipped"
                    if check_outcome == "skipped"
                    else "Failed"
                )
                yield send(
                    "text",
                    pct,
                    f"{verb} {label} ({completed_checks}/{total_checks} text checks)...",
                )

            try:
                (
                    semantic,
                    noise,
                    spurious,
                    semantic_score,
                    label_noise_score,
                    check_status,
                    duplicate_analysis,
                    check_reasons,
                ) = await parallel_task
            except Exception as exc:
                logger.error(f"Parallel text streaming block encountered a fault: {exc}", exc_info=True)
                semantic, noise, spurious = [], [], {}
                semantic_score, label_noise_score = None, None
                duplicate_analysis = None
                check_reasons = {}
                check_status = {
                    "semantic_inconsistencies": "failed",
                    "label_noise_issues": "failed",
                    "spurious_correlations": "failed",
                    "semantic_consistency_score": "failed",
                    "label_noise_score": "failed",
                    "text_duplicate_analysis": "failed",
                    "train_test_leakage": (
                        "failed" if test_df is not None else "skipped"
                    ),
                }

            # Domain-aware relevance: only when the user supplied a project intent.
            if request.project_intent:
                yield send("domain", 85, "Checking domain suitability against project intent...")
                try:
                    domain_result = await asyncio.to_thread(
                        compute_domain_relevance,
                        analysis_df,
                        analysis_text_column,
                        request.project_intent,
                        embedding_cache=embedding_cache,
                    )
                    domain_status = (
                        "completed" if domain_result["domain_suitability_score"] is not None else "failed"
                    )
                except Exception as exc:
                    logger.error(f"Domain relevance check failed for file_id={request.file_id}: {exc}", exc_info=True)
                    domain_status = "failed"
                yield send("domain", 90, "Domain suitability check complete.")

            check_row_counts = await asyncio.to_thread(
                _checked_text_row_counts,
                analysis_df,
                analysis_text_column,
                request.label_column,
                check_status,
                domain_status,
            )
            text_result = {
                "row_count": len(df),
                "training_row_count": len(training_df),
                "text_column": analysis_text_column,
                "text_is_synthetic": analysis_text_column == AUTO_TEXT_COLUMN,
                "label_column": request.label_column,
                "semantic_inconsistencies": semantic,
                "label_noise_issues": noise,
                "spurious_correlations": spurious,
                "semantic_consistency_score": semantic_score,
                "label_noise_score": label_noise_score,
                "label_noise_checked_rows": check_row_counts["label_noise_issues"],
                "check_row_counts": check_row_counts,
                "check_status": check_status,
                "check_reasons": check_reasons,
                "domain_check_status": domain_status,
                "domain_suitability_score": domain_result["domain_suitability_score"],
                "domain_warning": domain_result["domain_warning"],
                "duplicate_analysis": duplicate_analysis,
                "train_test_leakage": (
                    duplicate_analysis.get("train_test_leakage")
                    if duplicate_analysis is not None
                    else None
                ),
            }
            background_tasks.add_task(
                ingest_dataset,
                analysis_df.copy(),
                request.file_id,
                analysis_text_column,
                request.label_column,
                embedding_cache,
            )

        yield send("scoring", 94, "Computing health score, issues, and remediation plan...")
        try:
            score_data = compute_health_score(tabular_result, text_result)
            issues = generate_issues(tabular_result, text_result, score_data["score_breakdown"])
            strategies = generate_augmentation_strategies(tabular_result, text_result, issues)

            # Package completely verified JSON-serializable diagnostic profile
            report = {
                **score_data,
                "file_id": request.file_id,
                "issues": issues,
                "augmentation_strategies": strategies,
                "tabular_summary": tabular_result,
                "text_summary": text_result,
                "check_status": _build_full_check_status(text_result),
                "check_reasons": check_reasons,
                "check_confidence": build_check_confidence(
                    tabular_result,
                    text_result,
                    _build_full_check_status(text_result),
                    class_count=int(training_df[request.label_column].nunique()),
                    check_reasons=check_reasons,
                ),
                "domain_suitability_score": domain_result["domain_suitability_score"],
                "domain_warning": domain_result["domain_warning"],
                "health_hints": []
            }
        except Exception as exc:
            logger.error(f"Scoring/Advisor compilation inside event stream failed: {exc}", exc_info=True)
            yield send("error", 0, f"Report aggregation layer failed: {str(exc)}")
            return

        yield send("complete", 100, json.dumps(report))
        return

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        background=background_tasks,
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no"
        }
    )