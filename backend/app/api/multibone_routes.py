"""FastAPI routes for MultiBone AI (anatomy classification, fracture detection, model registry, routing)."""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Literal, Optional

from fastapi import APIRouter, File, Form, HTTPException, UploadFile, status
from fastapi.concurrency import run_in_threadpool

from backend.app.api.routes import _read_upload_bounded
from backend.app.core.config import get_settings
from backend.app.core.exceptions import InvalidInputFileError, OutOfScopeImageError
from backend.app.core.logging import get_app_logger
from backend.app.schemas.multibone import (
    AnatomicalRegion,
    AnatomyClassificationResponse,
    ModelRegistryResponse,
    MultiBoneAnalysisResponse,
)
from backend.app.services.multibone.anatomy_classifier import classify_anatomy_bytes
from backend.app.services.multibone.registry import get_model_registry
from backend.app.services.multibone.router import analyze_fracture_bytes, route_and_analyze_xray


multibone_router = APIRouter(prefix="/api", tags=["MultiBone AI"])
logger = get_app_logger("xray_intelligence.multibone")


@multibone_router.get("/models", response_model=ModelRegistryResponse)
async def list_models() -> ModelRegistryResponse:
    """Return central model registry with live checkpoint availability and honest evaluation status."""
    models = await run_in_threadpool(get_model_registry)
    active_count = sum(1 for m in models if m.status in {"active_pretrained", "active_trained"})
    return ModelRegistryResponse(
        total_models=len(models),
        active_models=active_count,
        models=models,
    )


@multibone_router.post("/classify/anatomy", response_model=AnatomyClassificationResponse)
async def classify_anatomy_endpoint(
    file: UploadFile = File(...),
) -> AnatomyClassificationResponse:
    """Identify anatomical region via DICOM metadata and/or trained vision classifier."""
    settings = get_settings()
    data = await _read_upload_bounded(file, settings.max_xray_upload_bytes)
    ext = Path(file.filename or "").suffix.lower() or ".bin"
    try:
        with tempfile.TemporaryDirectory(prefix="mb_anat_") as tmpdir:
            tmp = Path(tmpdir) / f"upload{ext}"
            tmp.write_bytes(data)
            result = await run_in_threadpool(classify_anatomy_bytes, tmp.read_bytes(), f"upload{ext}")
    except InvalidInputFileError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    logger.info(
        "upload_id=%s endpoint=classify_anatomy region=%s method=%s manual_req=%s",
        result.upload_id,
        result.detected_region,
        result.classification_method,
        result.requires_manual_selection,
    )
    return result


@multibone_router.post("/analyze/fracture", response_model=MultiBoneAnalysisResponse)
async def analyze_fracture_endpoint(
    file: UploadFile = File(...),
    region: Optional[AnatomicalRegion] = Form(default=None),
    patient_age_group: Literal["adult", "pediatric"] = Form(default="adult"),
    score_threshold: float = Form(default=0.5),
) -> MultiBoneAnalysisResponse:
    """Run fracture localization model (FracAtlas or pediatric GRAZPEDWRI-DX)."""
    settings = get_settings()
    data = await _read_upload_bounded(file, settings.max_xray_upload_bytes)
    ext = Path(file.filename or "").suffix.lower() or ".bin"
    try:
        with tempfile.TemporaryDirectory(prefix="mb_frac_") as tmpdir:
            tmp = Path(tmpdir) / f"upload{ext}"
            tmp.write_bytes(data)
            result = await run_in_threadpool(
                analyze_fracture_bytes,
                tmp.read_bytes(),
                f"upload{ext}",
                region,
                patient_age_group,
                score_threshold,
            )
    except InvalidInputFileError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    logger.info(
        "upload_id=%s endpoint=analyze_fracture region=%s model=%s status=%s",
        result.upload_id,
        result.detected_region,
        result.selected_model_id,
        result.status,
    )
    return result


@multibone_router.post("/analyze/multibone", response_model=MultiBoneAnalysisResponse)
async def analyze_multibone_endpoint(
    file: UploadFile = File(...),
    manual_region: Optional[AnatomicalRegion] = Form(default=None),
    patient_age_group: Literal["adult", "pediatric"] = Form(default="adult"),
) -> MultiBoneAnalysisResponse:
    """Classify anatomy (or use manual region) and route to the single matching specialist model."""
    settings = get_settings()
    data = await _read_upload_bounded(file, settings.max_xray_upload_bytes)
    ext = Path(file.filename or "").suffix.lower() or ".bin"
    try:
        with tempfile.TemporaryDirectory(prefix="mb_route_") as tmpdir:
            tmp = Path(tmpdir) / f"upload{ext}"
            tmp.write_bytes(data)
            result = await run_in_threadpool(
                route_and_analyze_xray,
                tmp.read_bytes(),
                f"upload{ext}",
                manual_region,
                patient_age_group,
            )
    except OutOfScopeImageError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail=str(exc)) from exc
    except InvalidInputFileError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    logger.info(
        "upload_id=%s endpoint=analyze_multibone region=%s model=%s status=%s",
        result.upload_id,
        result.detected_region,
        result.selected_model_id,
        result.status,
    )
    return result
