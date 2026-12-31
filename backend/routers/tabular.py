import asyncio
import io

import pandas as pd
from fastapi import APIRouter, File, HTTPException, UploadFile, status
from fastapi.responses import Response

from schemas.tabular_schemas import (
    AuditRequest,
    AuditResponse,
    FileUploadResponse,
    FixPreviewRequest,
    FixPreviewResponse,
)
from services.fix_preview_service import apply_fix_operations, preview_fixes
from services.schema_service import infer_schema
from services.tabular_service import compute_tabular_audit
from storage import (
    UploadSizeLimitExceeded,
    audit_file_lease,
    get_file_bytes,
    get_max_upload_size_bytes,
    store_file_bytes,
)

import logging

logger = logging.getLogger(__name__)

router = APIRouter()


@router.post("/upload", response_model=FileUploadResponse)
async def upload_csv(file: UploadFile = File(...)) -> FileUploadResponse:
    """Accepts a CSV upload and stores file bytes in memory keyed by a UUID."""
    if not file.filename.lower().endswith(".csv"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Only .csv files are accepted.",
        )

    maximum_bytes = get_max_upload_size_bytes()
    content_buffer = bytearray()
    while True:
        remaining = maximum_bytes - len(content_buffer)
        chunk = await file.read(min(64 * 1024, remaining + 1))
        if not chunk:
            break
        content_buffer.extend(chunk)
        if len(content_buffer) > maximum_bytes:
            raise HTTPException(
                status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                detail=f"Upload exceeds the configured {maximum_bytes}-byte limit.",
            )
    content = bytes(content_buffer)
    if not content:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file is empty.",
        )

    # ML-driven schema auto-detection: profile the first 1000 rows to guess
    # the text and label columns so the frontend can pre-select them. This is
    # best effort — an inference failure must never fail the upload itself.
    inferred_text_column = None
    inferred_label_column = None
    columns: list[str] = []
    try:
        def infer_upload_schema():
            df_head = pd.read_csv(io.BytesIO(content), nrows=1000)
            schema_guess = infer_schema(df_head)
            return [str(column) for column in df_head.columns], schema_guess

        columns, schema_guess = await asyncio.to_thread(infer_upload_schema)
        inferred_text_column = schema_guess["inferred_text_column"]
        inferred_label_column = schema_guess["inferred_label_column"]
    except Exception as exc:
        logger.warning("Schema auto-detection failed for upload: %s", exc)

    try:
        file_id = await asyncio.to_thread(store_file_bytes, content)
    except UploadSizeLimitExceeded as exc:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail=f"Upload exceeds the configured {exc.maximum_bytes}-byte limit.",
        ) from exc

    return FileUploadResponse(
        file_id=file_id,
        columns=columns,
        inferred_text_column=inferred_text_column,
        inferred_label_column=inferred_label_column,
    )


@router.post("/audit", response_model=AuditResponse)
@audit_file_lease(lambda arguments: (arguments["request"].file_id,))
async def audit_tabular(request: AuditRequest) -> AuditResponse:
    """Loads the stored CSV bytes by file_id, validates the label column, and returns audit metrics."""
    file_bytes = await asyncio.to_thread(get_file_bytes, request.file_id)
    if file_bytes is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="File not found.",
        )

    try:
        df = await asyncio.to_thread(pd.read_csv, io.BytesIO(file_bytes))
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Failed to parse CSV file: {exc}",
        )

    if request.label_column not in df.columns:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Label column '{request.label_column}' not found.",
        )

    audit_result = await asyncio.to_thread(
        compute_tabular_audit,
        request.file_id,
        df,
        request.label_column,
        request.schema_rules,
    )
    return AuditResponse(**audit_result)


def _load_dataframe_for_file(file_bytes: bytes | None) -> pd.DataFrame:
    if file_bytes is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="File not found.",
        )
    try:
        return pd.read_csv(io.BytesIO(file_bytes))
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Failed to parse CSV file: {exc}",
        ) from exc


@router.post("/audit/preview-fixes", response_model=FixPreviewResponse)
@audit_file_lease(lambda arguments: (arguments["request"].file_id,))
async def preview_dataset_fixes(request: FixPreviewRequest) -> FixPreviewResponse:
    """Preview read-only cleanup operations on a copy without modifying the uploaded file."""
    file_bytes = await asyncio.to_thread(get_file_bytes, request.file_id)
    df = await asyncio.to_thread(_load_dataframe_for_file, file_bytes)
    try:
        result = await asyncio.to_thread(
            preview_fixes,
            df,
            request.operations,
            request.label_column,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    return FixPreviewResponse(**result)


@router.post("/audit/preview-fixes/export")
@audit_file_lease(lambda arguments: (arguments["request"].file_id,))
async def export_cleaned_preview(request: FixPreviewRequest) -> Response:
    """Generate and download a separate cleaned CSV copy without mutating the original upload."""
    file_bytes = await asyncio.to_thread(get_file_bytes, request.file_id)
    df = await asyncio.to_thread(_load_dataframe_for_file, file_bytes)
    if request.label_column and request.label_column not in df.columns:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Label column '{request.label_column}' not found.",
        )
    try:
        cleaned, _ = await asyncio.to_thread(
            apply_fix_operations,
            df,
            request.operations,
            request.label_column,
        )
        csv_bytes = await asyncio.to_thread(
            lambda frame: frame.to_csv(index=False).encode("utf-8"),
            cleaned,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    return Response(
        content=csv_bytes,
        media_type="text/csv; charset=utf-8",
        headers={
            "Content-Disposition": 'attachment; filename="cleaned_preview.csv"',
        },
    )
