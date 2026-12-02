"""FastAPI route definitions for XRay Intelligence."""

from __future__ import annotations

import hashlib
import tempfile
from pathlib import Path

from fastapi import APIRouter, Depends, File, HTTPException, Query, UploadFile, status
from fastapi.concurrency import run_in_threadpool
from sqlalchemy.orm import Session

from backend.app.core.config import get_settings
from backend.app.core.exceptions import InvalidInputFileError, OutOfScopeImageError, ReportExtractionError
from backend.app.core.logging import get_app_logger
from backend.app.database.session import (
    check_db_health,
    get_db,
    list_analysis_records,
    save_report_record,
    save_xray_record,
)
from backend.app.schemas.history import HealthResponse, HistoryRecordItem, HistoryResponse
from backend.app.schemas.report import RadiologyReportAnalysisResponse
from backend.app.schemas.xray import XRayAnalysisResponse
from backend.app.services.imaging.inference import get_xray_model_service
from backend.app.services.imaging.pipeline import analyze_xray_bytes
from backend.app.services.report_analysis.pipeline import analyze_report_bytes


router = APIRouter(prefix="/api", tags=["XRay Intelligence"])
logger = get_app_logger("xray_intelligence.api")


async def _read_upload_bounded(upload: UploadFile, max_bytes: int) -> bytes:
    """Stream upload in chunks and enforce maximum upload size before buffering."""
    chunks: list[bytes] = []
    total = 0
    chunk_size = 1024 * 1024  # 1 MiB
    while True:
        chunk = await upload.read(chunk_size)
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            raise HTTPException(
                status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                detail=f"Uploaded file exceeds maximum allowed size ({max_bytes // (1024 * 1024)} MB).",
            )
        chunks.append(chunk)
    return b"".join(chunks)


@router.get("/health", response_model=HealthResponse)
async def health_check() -> HealthResponse:
    """Check API health, configured models, and PostgreSQL connectivity."""
    settings = get_settings()
    model_svc = get_xray_model_service()
    db_status = await run_in_threadpool(check_db_health)
    return HealthResponse(
        status="ok",
        app_name=settings.app_name,
        environment=settings.app_env,
        imaging_model=settings.xray_model_weights,
        imaging_device=str(model_svc.device),
        ocr_engine=settings.ocr_engine,
        database=db_status,
    )


@router.post("/analyze/xray", response_model=XRayAnalysisResponse)
async def analyze_xray_endpoint(
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
) -> XRayAnalysisResponse:
    """Analyze an adult frontal chest radiograph (.dcm, .png, .jpg/.jpeg)."""
    settings = get_settings()
    data = await _read_upload_bounded(file, settings.max_xray_upload_bytes)
    ext = Path(file.filename or "").suffix.lower() or ".bin"
    content_hash = hashlib.sha256(data).hexdigest()

    try:
        with tempfile.TemporaryDirectory(prefix="xray_img_") as tmpdir:
            temp_path = Path(tmpdir) / f"upload{ext}"
            temp_path.write_bytes(data)
            temp_bytes = temp_path.read_bytes()
            result = await run_in_threadpool(
                analyze_xray_bytes,
                temp_bytes,
                f"upload{ext}",
                None,
                settings.max_xray_upload_bytes,
            )
    except OutOfScopeImageError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail=str(exc)) from exc
    except InvalidInputFileError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    await run_in_threadpool(save_xray_record, db, result, content_hash)
    logger.info(
        "analysis_id=%s pipeline=%s format=%s status=%s time_ms=%.2f",
        result.analysis_id,
        result.pipeline,
        result.input_format,
        result.overall_status,
        result.processing_time_ms,
    )
    return result


@router.post("/analyze/report", response_model=RadiologyReportAnalysisResponse)
async def analyze_report_endpoint(
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
) -> RadiologyReportAnalysisResponse:
    """Extract and analyze a radiology report (.pdf, .png, .jpg/.jpeg)."""
    settings = get_settings()
    data = await _read_upload_bounded(file, settings.max_report_upload_bytes)
    ext = Path(file.filename or "").suffix.lower() or ".bin"
    content_hash = hashlib.sha256(data).hexdigest()

    try:
        with tempfile.TemporaryDirectory(prefix="xray_rep_") as tmpdir:
            temp_path = Path(tmpdir) / f"upload{ext}"
            temp_path.write_bytes(data)
            temp_bytes = temp_path.read_bytes()
            result = await run_in_threadpool(
                analyze_report_bytes,
                temp_bytes,
                f"upload{ext}",
                settings.max_report_upload_bytes,
                None,
            )
    except InvalidInputFileError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except ReportExtractionError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail=str(exc)) from exc

    await run_in_threadpool(save_report_record, db, result, content_hash)
    logger.info(
        "analysis_id=%s pipeline=%s format=%s status=%s time_ms=%.2f",
        result.analysis_id,
        result.pipeline,
        result.input_format,
        result.reliability_status,
        result.processing_time_ms,
    )
    return result


@router.get("/history", response_model=HistoryResponse)
async def get_analysis_history(
    limit: int = Query(default=25, ge=1, le=200),
    db: Session = Depends(get_db),
) -> HistoryResponse:
    """Return strictly de-identified historical analysis summaries."""
    db_status = await run_in_threadpool(check_db_health)
    if not db_status.get("connected"):
        return HistoryResponse(
            count=0,
            records=[],
            database_connected=False,
            note="PostgreSQL database is currently unreachable; history persistence is disabled.",
        )

    rows = await run_in_threadpool(list_analysis_records, db, limit)
    items = [
        HistoryRecordItem(
            id=row.id,
            created_at=row.created_at,
            pipeline=row.pipeline,
            input_format=row.input_format,
            content_sha256=row.content_sha256,
            overall_status=row.overall_status,
            model_or_method=row.model_or_method,
            processing_time_ms=row.processing_time_ms,
            summary_payload=row.summary_payload,
        )
        for row in rows
    ]
    return HistoryResponse(
        count=len(items),
        records=items,
        database_connected=True,
    )
