"""End-to-end chest X-ray analysis pipeline combining validation, quality checks, and inference."""

from __future__ import annotations

import time
import uuid
from typing import List, Optional

from backend.app.core.config import get_settings
from backend.app.schemas.xray import PathologyFinding, XRayAnalysisResponse
from backend.app.services.imaging.inference import ChestXRayModelService, get_xray_model_service
from backend.app.services.imaging.loader import load_radiograph_bytes
from backend.app.services.imaging.quality import assess_image_quality


ELEVATED_THRESHOLD = 0.65
BORDERLINE_LOW_THRESHOLD = 0.45

STANDARD_LIMITATIONS = [
    "Scope is restricted to adult frontal chest radiographs (PA/AP); lateral views, pediatric studies, and other modalities/anatomies are not supported.",
    "Scores are uncalibrated TorchXRayVision op_norm outputs (0.50 corresponds to the checkpoint's operating threshold, not a calibrated clinical probability).",
    "Outputs do not distinguish disease severity, chronicity, or clinical context and must not be used as a confirmed diagnosis.",
    "Visual saliency/Grad-CAM maps (if added externally) are exploratory only and never serve as proof of a finding.",
]


def _classify_finding(label: str, score: float) -> PathologyFinding:
    if score >= ELEVATED_THRESHOLD:
        status = "elevated_signal"
        note = (
            f"Score ({score:.3f}) exceeds the model's elevated signal cutoff ({ELEVATED_THRESHOLD:.2f}); "
            "possible radiographic finding requiring qualified radiologist review."
        )
    elif score >= BORDERLINE_LOW_THRESHOLD:
        status = "borderline_uncertain"
        note = (
            f"Score ({score:.3f}) is near the model operating threshold (0.50); "
            "indeterminate/borderline signal."
        )
    else:
        status = "low_signal"
        note = f"Score ({score:.3f}) is below the model operating threshold."
    return PathologyFinding(
        label=label,
        score=score,
        status=status,
        interpretation_note=note,
    )


def analyze_xray_bytes(
    data: bytes,
    filename: str,
    model_service: Optional[ChestXRayModelService] = None,
    max_bytes: Optional[int] = None,
) -> XRayAnalysisResponse:
    """Run full chest X-ray validation, quality gating, and TorchXRayVision inference."""
    start = time.perf_counter()
    settings = get_settings()
    limit = max_bytes if max_bytes is not None else settings.max_xray_upload_bytes
    service = model_service or get_xray_model_service()

    loaded = load_radiograph_bytes(data=data, filename=filename, max_bytes=limit)
    quality = assess_image_quality(loaded.gray_0_255)

    abstention_reasons: List[str] = list(loaded.abstention_reasons)
    if not quality.is_acceptable:
        abstention_reasons.extend(quality.issues)

    if abstention_reasons:
        elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)
        return XRayAnalysisResponse(
            analysis_id=str(uuid.uuid4()),
            input_format=loaded.input_format,
            model_name=service.weights_name,
            model_checkpoint_cache=str(service.cache_dir),
            overall_status="inconclusive_abstained",
            abstention_reasons=abstention_reasons,
            quality=quality,
            dicom_metadata=loaded.dicom_metadata,
            findings=[],
            possible_findings=[],
            limitations=STANDARD_LIMITATIONS,
            processing_time_ms=elapsed_ms,
        )

    score_map, _ = service.predict(loaded.gray_0_255)
    findings = [
        _classify_finding(label, score)
        for label, score in sorted(score_map.items(), key=lambda item: item[1], reverse=True)
    ]
    possible_findings = [
        f"{f.label} (score={f.score:.3f}, {f.status})"
        for f in findings
        if f.status in {"elevated_signal", "borderline_uncertain"}
    ]

    overall_status = "completed"
    final_abstention_reasons: List[str] = []
    if quality.status == "warning" and not any(f.status == "elevated_signal" for f in findings):
        # Still provide scores transparently, while surfacing quality caveats
        pass

    elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)
    return XRayAnalysisResponse(
        analysis_id=str(uuid.uuid4()),
        input_format=loaded.input_format,
        model_name=service.weights_name,
        model_checkpoint_cache=str(service.cache_dir),
        overall_status=overall_status,
        abstention_reasons=final_abstention_reasons,
        quality=quality,
        dicom_metadata=loaded.dicom_metadata,
        findings=findings,
        possible_findings=possible_findings,
        limitations=STANDARD_LIMITATIONS,
        processing_time_ms=elapsed_ms,
    )
