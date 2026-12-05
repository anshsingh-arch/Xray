"""Central Model Router for MultiBone AI.

Routes each uploaded radiograph strictly to the specialist model matching its anatomical region
and patient population. Never runs all models or averages unrelated models.
"""

from __future__ import annotations

import time
import uuid
from pathlib import Path
from typing import Dict, Literal, Optional

from backend.app.core.config import PROJECT_ROOT, get_settings
from backend.app.schemas.multibone import (
    AnatomicalRegion,
    ModelRegistryEntry,
    MultiBoneAnalysisResponse,
)
from backend.app.services.imaging.pipeline import analyze_xray_bytes
from backend.app.services.multibone.anatomy_classifier import classify_anatomy_bytes
from backend.app.services.multibone.preprocessing import load_skeletal_radiograph
from backend.app.services.multibone.registry import get_model_registry
from backend.app.services.multibone.specialists import (
    ModelCheckpointUnavailableError,
    run_fracture_detector_inference,
    run_mura_inference,
)


UPPER_EXTREMITY_REGIONS = {"shoulder", "humerus", "elbow", "forearm", "wrist", "hand", "finger"}
LOWER_EXTREMITY_REGIONS = {"hip", "femur", "knee", "leg", "ankle", "foot"}
SPINE_REGIONS = {"spine", "cervical_spine", "thoracic_spine", "lumbar_spine", "sacrum"}
UNSUPPORTED_REGIONS = {"skull", "facial_bones", "unsupported"}


def _registry_map(checkpoints_root: Optional[Path] = None) -> Dict[str, ModelRegistryEntry]:
    return {m.model_id: m for m in get_model_registry(checkpoints_root)}


def route_and_analyze_xray(
    data: bytes,
    filename: str,
    manual_region: Optional[AnatomicalRegion] = None,
    patient_age_group: Literal["adult", "pediatric"] = "adult",
    checkpoints_root: Optional[Path] = None,
) -> MultiBoneAnalysisResponse:
    """Classify or accept manual anatomy region and route to the single matching specialist model."""
    start = time.perf_counter()
    upload_id = str(uuid.uuid4())
    settings = get_settings()
    base = Path(checkpoints_root or settings.model_cache_dir)
    if not base.is_absolute():
        base = (PROJECT_ROOT / base).resolve()

    models = _registry_map(base)

    # Step 1: Determine anatomical region
    if manual_region is not None and manual_region != "uncertain":
        detected_region: AnatomicalRegion = manual_region
        region_source: Literal["automatic_dicom", "automatic_vision", "manual_selection", "uncertain"] = (
            "manual_selection"
        )
        uncertainty_status = "manual_region_confirmed"
    else:
        anat = classify_anatomy_bytes(data=data, filename=filename, checkpoints_root=base)
        detected_region = anat.detected_region
        if anat.requires_manual_selection or detected_region == "uncertain":
            radiograph = load_skeletal_radiograph(data=data, filename=filename)
            return MultiBoneAnalysisResponse(
                upload_id=upload_id,
                detected_region="uncertain",
                region_source="uncertain",
                status="manual_region_required",
                image_quality_status=radiograph.quality.status,
                uncertainty_status="uncertain_manual_selection_required",
                processing_errors=anat.warnings,
                limitations=[
                    "Automatic anatomy classification was uncertain; select the anatomical region manually before routing."
                ],
                processing_time_ms=round((time.perf_counter() - start) * 1000.0, 2),
            )
        region_source = (
            "automatic_dicom" if anat.classification_method == "dicom_metadata" else "automatic_vision"
        )
        uncertainty_status = anat.uncertainty_status

    # Step 2: Route strictly by anatomical region & population
    if detected_region == "chest":
        entry = models["torchxrayvision_densenet121_chest"]
        chest_res = analyze_xray_bytes(data=data, filename=filename)
        raw_scores = {f.label: f.score for f in chest_res.findings}
        predicted_findings = [f.model_dump() for f in chest_res.findings]
        return MultiBoneAnalysisResponse(
            upload_id=chest_res.analysis_id,
            detected_region="chest",
            region_source=region_source,
            selected_model=entry.model_name,
            selected_model_id=entry.model_id,
            model_version=entry.model_version,
            supported_task=entry.supported_task,
            status="completed" if chest_res.overall_status == "completed" else "inconclusive_abstained",
            predicted_findings=predicted_findings,
            raw_model_scores=raw_scores,
            calibrated_probabilities=None,  # TorchXRayVision op_norm is uncalibrated
            detection_boxes=[],
            image_quality_status=chest_res.quality.status,
            uncertainty_status=uncertainty_status,
            processing_errors=chest_res.abstention_reasons,
            limitations=chest_res.limitations,
            processing_time_ms=round((time.perf_counter() - start) * 1000.0, 2),
        )

    radiograph = load_skeletal_radiograph(data=data, filename=filename)
    if not radiograph.quality.is_acceptable:
        return MultiBoneAnalysisResponse(
            upload_id=upload_id,
            detected_region=detected_region,
            region_source=region_source,
            status="inconclusive_abstained",
            image_quality_status="fail",
            uncertainty_status="abstained_low_image_quality",
            processing_errors=radiograph.quality.issues,
            limitations=["Image failed quality checks; specialist inference aborted."],
            processing_time_ms=round((time.perf_counter() - start) * 1000.0, 2),
        )

    # Pediatric wrist isolation -> Model C (GRAZPEDWRI-DX)
    if detected_region == "wrist" and patient_age_group == "pediatric":
        entry = models["grazpedwri_pediatric_wrist"]
        try:
            boxes, raw_scores, findings = run_fracture_detector_inference(
                radiograph, Path(entry.checkpoint_location), pediatric=True
            )
            return MultiBoneAnalysisResponse(
                upload_id=upload_id,
                detected_region="wrist",
                region_source=region_source,
                selected_model=entry.model_name,
                selected_model_id=entry.model_id,
                model_version=entry.model_version,
                supported_task=entry.supported_task,
                status="completed",
                predicted_findings=findings,
                raw_model_scores=raw_scores,
                calibrated_probabilities=None,
                detection_boxes=boxes,
                image_quality_status=radiograph.quality.status,
                uncertainty_status=uncertainty_status,
                limitations=entry.limitations,
                processing_time_ms=round((time.perf_counter() - start) * 1000.0, 2),
            )
        except ModelCheckpointUnavailableError as exc:
            return MultiBoneAnalysisResponse(
                upload_id=upload_id,
                detected_region="wrist",
                region_source=region_source,
                selected_model=entry.model_name,
                selected_model_id=entry.model_id,
                model_version=entry.model_version,
                supported_task=entry.supported_task,
                status="model_not_trained_yet",
                image_quality_status=radiograph.quality.status,
                uncertainty_status="checkpoint_unavailable",
                processing_errors=[str(exc)],
                limitations=entry.limitations,
                processing_time_ms=round((time.perf_counter() - start) * 1000.0, 2),
            )

    # Adult upper extremities -> Model A (MURA)
    if detected_region in UPPER_EXTREMITY_REGIONS:
        entry = models["mura_upper_extremity_abnormality"]
        try:
            raw_scores, findings = run_mura_inference(radiograph, Path(entry.checkpoint_location))
            return MultiBoneAnalysisResponse(
                upload_id=upload_id,
                detected_region=detected_region,
                region_source=region_source,
                selected_model=entry.model_name,
                selected_model_id=entry.model_id,
                model_version=entry.model_version,
                supported_task=entry.supported_task,
                status="completed",
                predicted_findings=findings,
                raw_model_scores=raw_scores,
                calibrated_probabilities=None,
                detection_boxes=[],
                image_quality_status=radiograph.quality.status,
                uncertainty_status=uncertainty_status,
                limitations=entry.limitations,
                processing_time_ms=round((time.perf_counter() - start) * 1000.0, 2),
            )
        except ModelCheckpointUnavailableError as exc:
            return MultiBoneAnalysisResponse(
                upload_id=upload_id,
                detected_region=detected_region,
                region_source=region_source,
                selected_model=entry.model_name,
                selected_model_id=entry.model_id,
                model_version=entry.model_version,
                supported_task=entry.supported_task,
                status="model_not_trained_yet",
                image_quality_status=radiograph.quality.status,
                uncertainty_status="checkpoint_unavailable",
                processing_errors=[str(exc)],
                limitations=entry.limitations,
                processing_time_ms=round((time.perf_counter() - start) * 1000.0, 2),
            )

    # Lower extremities -> Model D research status
    if detected_region in LOWER_EXTREMITY_REGIONS:
        entry = models["lower_extremity_research"]
        return MultiBoneAnalysisResponse(
            upload_id=upload_id,
            detected_region=detected_region,
            region_source=region_source,
            selected_model=entry.model_name,
            selected_model_id=entry.model_id,
            model_version=entry.model_version,
            supported_task=entry.supported_task,
            status="model_not_trained_yet",
            image_quality_status=radiograph.quality.status,
            uncertainty_status="checkpoint_unavailable",
            processing_errors=[
                f"Lower-extremity model for '{detected_region}' has not been trained/validated yet; awaiting authorized LERA/OAI dataset."
            ],
            limitations=entry.limitations,
            processing_time_ms=round((time.perf_counter() - start) * 1000.0, 2),
        )

    # Spine -> Model E1 research status
    if detected_region in SPINE_REGIONS:
        entry = models["vindr_spine_research"]
        return MultiBoneAnalysisResponse(
            upload_id=upload_id,
            detected_region=detected_region,
            region_source=region_source,
            selected_model=entry.model_name,
            selected_model_id=entry.model_id,
            model_version=entry.model_version,
            supported_task=entry.supported_task,
            status="model_not_trained_yet",
            image_quality_status=radiograph.quality.status,
            uncertainty_status="checkpoint_unavailable",
            processing_errors=[
                f"Spine model for '{detected_region}' has not been trained/validated yet; awaiting authorized PhysioNet VinDr-SpineXR dataset."
            ],
            limitations=entry.limitations,
            processing_time_ms=round((time.perf_counter() - start) * 1000.0, 2),
        )

    # Skull / Facial / Unsupported -> Explicit unsupported_region
    return MultiBoneAnalysisResponse(
        upload_id=upload_id,
        detected_region=detected_region if detected_region in UNSUPPORTED_REGIONS else "unsupported",
        region_source=region_source,
        selected_model=None,
        selected_model_id=None,
        status="unsupported_region",
        image_quality_status=radiograph.quality.status,
        uncertainty_status="unsupported_anatomy",
        processing_errors=[
            f"Anatomical region '{detected_region}' is not supported by any validated model in the registry."
        ],
        limitations=["Never route unsupported anatomical regions to unrelated models."],
        processing_time_ms=round((time.perf_counter() - start) * 1000.0, 2),
    )


def analyze_fracture_bytes(
    data: bytes,
    filename: str,
    region: Optional[AnatomicalRegion] = None,
    patient_age_group: Literal["adult", "pediatric"] = "adult",
    score_threshold: float = 0.5,
    checkpoints_root: Optional[Path] = None,
) -> MultiBoneAnalysisResponse:
    """Run dedicated fracture localization (FracAtlas or pediatric GRAZPEDWRI-DX)."""
    start = time.perf_counter()
    upload_id = str(uuid.uuid4())
    settings = get_settings()
    base = Path(checkpoints_root or settings.model_cache_dir)
    if not base.is_absolute():
        base = (PROJECT_ROOT / base).resolve()

    radiograph = load_skeletal_radiograph(data=data, filename=filename)
    if not radiograph.quality.is_acceptable:
        return MultiBoneAnalysisResponse(
            upload_id=upload_id,
            detected_region=region or "uncertain",
            region_source="manual_selection" if region else "uncertain",
            status="inconclusive_abstained",
            image_quality_status="fail",
            uncertainty_status="abstained_low_image_quality",
            processing_errors=radiograph.quality.issues,
            processing_time_ms=round((time.perf_counter() - start) * 1000.0, 2),
        )

    models = _registry_map(base)
    is_pediatric_wrist = patient_age_group == "pediatric" and region == "wrist"
    entry = models["grazpedwri_pediatric_wrist" if is_pediatric_wrist else "fracatlas_fracture_detector"]

    try:
        boxes, raw_scores, findings = run_fracture_detector_inference(
            radiograph,
            Path(entry.checkpoint_location),
            score_threshold=score_threshold,
            pediatric=is_pediatric_wrist,
        )
        return MultiBoneAnalysisResponse(
            upload_id=upload_id,
            detected_region=region or "uncertain",
            region_source="manual_selection" if region else "uncertain",
            selected_model=entry.model_name,
            selected_model_id=entry.model_id,
            model_version=entry.model_version,
            supported_task=entry.supported_task,
            status="completed",
            predicted_findings=findings,
            raw_model_scores=raw_scores,
            calibrated_probabilities=None,
            detection_boxes=boxes,
            image_quality_status=radiograph.quality.status,
            uncertainty_status="confident",
            limitations=entry.limitations,
            processing_time_ms=round((time.perf_counter() - start) * 1000.0, 2),
        )
    except ModelCheckpointUnavailableError as exc:
        return MultiBoneAnalysisResponse(
            upload_id=upload_id,
            detected_region=region or "uncertain",
            region_source="manual_selection" if region else "uncertain",
            selected_model=entry.model_name,
            selected_model_id=entry.model_id,
            model_version=entry.model_version,
            supported_task=entry.supported_task,
            status="model_not_trained_yet",
            image_quality_status=radiograph.quality.status,
            uncertainty_status="checkpoint_unavailable",
            processing_errors=[str(exc)],
            limitations=entry.limitations,
            processing_time_ms=round((time.perf_counter() - start) * 1000.0, 2),
        )
