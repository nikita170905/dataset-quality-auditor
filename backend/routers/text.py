from __future__ import annotations

import asyncio
import io
import logging

import pandas as pd
from fastapi import APIRouter, HTTPException, status

from schemas.tabular_schemas import TextAuditRequest, TextAuditResponse
from services.confidence_service import build_check_confidence
from services.text_service import (
    AuditEmbeddingCache,
    LabelNoiseCheckSkippedError,
    compute_domain_relevance,
    detect_label_noise,
    detect_semantic_inconsistencies,
    detect_spurious_correlations,
    detect_text_duplicates,
    get_text_check_row_counts,
    resolve_train_test_frames,
)
from storage import audit_file_lease, get_file_bytes

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/audit", tags=["Text Audit"])


@router.post("/text", response_model=TextAuditResponse)
@audit_file_lease(
    lambda arguments: (
        arguments["request"].file_id,
        arguments["request"].test_file_id,
    )
)
async def audit_text(request: TextAuditRequest) -> TextAuditResponse:
    file_bytes = await asyncio.to_thread(get_file_bytes, request.file_id)
    if file_bytes is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="File not found. Upload the file first via POST /upload",
        )

    try:
        df = await asyncio.to_thread(pd.read_csv, io.BytesIO(file_bytes))
    except Exception as exc:
        logger.error("Failed to parse uploaded file bytes: %s", exc, exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Uploaded file could not be parsed as CSV: {exc}",
        )

    if request.text_column not in df.columns or request.label_column not in df.columns:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"[Target] column not found. Available dataset dimensions: {list(df.columns)}",
        )

    if request.test_file_id and request.split_column:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Provide either test_file_id or split_column, not both",
        )
    if request.test_text_column and not request.test_file_id:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="test_text_column requires test_file_id",
        )
    test_df = None
    if request.test_file_id:
        test_bytes = await asyncio.to_thread(get_file_bytes, request.test_file_id)
        if test_bytes is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Test file not found. Upload it first via POST /upload",
            )
        try:
            test_df = await asyncio.to_thread(pd.read_csv, io.BytesIO(test_bytes))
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
            )
    try:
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
        test_text_column = request.test_text_column or request.text_column
        if test_text_column not in test_df.columns:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Test text column '{test_text_column}' not found.",
            )

    semantic_inconsistencies: list[dict] = []
    embedding_cache = AuditEmbeddingCache()
    check_status: dict[str, str] = {}
    check_reasons: dict[str, str] = {}
    try:
        semantic_inconsistencies = await asyncio.to_thread(
            detect_semantic_inconsistencies,
            training_df,
            request.text_column,
            request.label_column,
            embedding_cache=embedding_cache,
        )
        check_status["semantic_inconsistencies"] = "completed"
    except Exception as exc:
        logger.error(
            "Semantic inconsistency detection failed for file_id=%s: %s",
            request.file_id,
            exc,
            exc_info=True,
        )
        semantic_inconsistencies = []
        check_status["semantic_inconsistencies"] = "failed"

    label_noise_issues: list[dict] = []
    try:
        label_noise_issues = await asyncio.to_thread(
            detect_label_noise,
            training_df,
            request.text_column,
            request.label_column,
            embedding_cache=embedding_cache,
        )
        check_status["label_noise_issues"] = "completed"
    except LabelNoiseCheckSkippedError as exc:
        logger.info(
            "Label noise detection skipped for file_id=%s: %s",
            request.file_id,
            exc,
        )
        check_status["label_noise_issues"] = "skipped"
        check_reasons["label_noise_issues"] = str(exc)
    except Exception as exc:
        logger.error(
            "Label noise detection failed for file_id=%s: %s",
            request.file_id,
            exc,
            exc_info=True,
        )
        label_noise_issues = []
        check_status["label_noise_issues"] = "failed"

    spurious_correlations: dict[str, list[dict]] = {}
    try:
        spurious_correlations = await asyncio.to_thread(
            detect_spurious_correlations,
            training_df,
            request.text_column,
            request.label_column,
        )
        check_status["spurious_correlations"] = "completed"
    except Exception as exc:
        logger.error(
            "Spurious correlation detection failed for file_id=%s: %s",
            request.file_id,
            exc,
            exc_info=True,
        )
        spurious_correlations = {}
        check_status["spurious_correlations"] = "failed"

    # Domain-aware relevance: only runs when the user supplied a project intent.
    domain_result: dict = {"domain_suitability_score": None, "domain_warning": None}
    check_status["domain_relevance"] = "skipped"
    if request.project_intent:
        try:
            domain_result = await asyncio.to_thread(
                compute_domain_relevance,
                training_df,
                request.text_column,
                request.project_intent,
                embedding_cache=embedding_cache,
            )
            check_status["domain_relevance"] = (
                "completed" if domain_result["domain_suitability_score"] is not None else "failed"
            )
        except Exception as exc:
            logger.error(
                "Domain relevance check failed for file_id=%s: %s",
                request.file_id,
                exc,
                exc_info=True,
            )
            check_status["domain_relevance"] = "failed"

    duplicate_analysis = None
    try:
        duplicate_analysis = await asyncio.to_thread(
            detect_text_duplicates,
            training_df,
            request.text_column,
            test_df,
            request.test_text_column,
            embedding_cache,
        )
        check_status["text_duplicate_analysis"] = "completed"
        check_status["train_test_leakage"] = (
            "completed" if test_df is not None else "skipped"
        )
    except Exception as exc:
        logger.error(
            "Text duplicate analysis failed for file_id=%s: %s",
            request.file_id,
            exc,
            exc_info=True,
        )
        check_status["text_duplicate_analysis"] = "failed"
        check_status["train_test_leakage"] = (
            "failed" if test_df is not None else "skipped"
        )

    check_row_counts = await asyncio.to_thread(
        get_text_check_row_counts,
        training_df,
        request.text_column,
        request.label_column,
    )
    for check_name, status_value in check_status.items():
        if check_name in check_row_counts and status_value != "completed":
            check_row_counts[check_name] = 0

    response = TextAuditResponse(
        file_id=request.file_id,
        text_column=request.text_column,
        label_column=request.label_column,
        row_count=len(df),
        training_row_count=len(training_df),
        semantic_inconsistencies=semantic_inconsistencies,
        label_noise_issues=label_noise_issues,
        spurious_correlations=spurious_correlations,
        inconsistency_count=len(semantic_inconsistencies),
        noise_issue_count=len(label_noise_issues),
        label_noise_checked_rows=check_row_counts["label_noise_issues"],
        check_row_counts={
            key: check_row_counts[key]
            for key in check_status
            if key in check_row_counts
        },
        check_status=check_status,
        check_reasons=check_reasons,
        check_confidence=build_check_confidence(
            None,
            {
                "row_count": len(training_df),
                "training_row_count": len(training_df),
                "check_row_counts": check_row_counts,
                "duplicate_analysis": duplicate_analysis,
            },
            check_status,
            class_count=int(training_df[request.label_column].nunique()),
            check_reasons=check_reasons,
        ),
        health_hints=[],
        domain_suitability_score=domain_result["domain_suitability_score"],
        domain_warning=domain_result["domain_warning"],
        duplicate_analysis=duplicate_analysis,
        train_test_leakage=(
            duplicate_analysis.get("train_test_leakage")
            if duplicate_analysis is not None
            else None
        ),
    )

    return response
