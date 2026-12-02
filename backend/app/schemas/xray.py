"""Pydantic schemas for chest X-ray image analysis."""

from __future__ import annotations

from typing import List, Literal, Optional

from pydantic import BaseModel, Field


class ImageQualityReport(BaseModel):
    """Technical image quality diagnostics for frontal chest radiographs."""

    is_acceptable: bool
    status: Literal["pass", "warning", "fail"]
    width: int
    height: int
    aspect_ratio: float
    dynamic_range: float
    mean_intensity: float
    std_intensity: float
    clipped_low_ratio: float
    clipped_high_ratio: float
    sharpness_score: float
    issues: List[str] = Field(default_factory=list)
    warnings: List[str] = Field(default_factory=list)


class DicomMetadataSummary(BaseModel):
    """Strictly de-identified technical DICOM acquisition metadata (no PHI)."""

    modality: Optional[str] = None
    photometric_interpretation: Optional[str] = None
    view_position: Optional[str] = None
    body_part_examined: Optional[str] = None
    monochrome1_inverted: bool = False
    rescale_applied: bool = False
    window_applied: bool = False
    rows: Optional[int] = None
    columns: Optional[int] = None


class PathologyFinding(BaseModel):
    """Single TorchXRayVision pathology output score and qualitative band."""

    label: str
    score: float = Field(ge=0.0, le=1.0)
    status: Literal["elevated_signal", "borderline_uncertain", "low_signal"]
    interpretation_note: str


class XRayAnalysisResponse(BaseModel):
    """Structured response for chest X-ray image analysis."""

    analysis_id: str
    pipeline: Literal["xray_image"] = "xray_image"
    input_format: Literal["DICOM", "PNG", "JPEG"]
    model_name: str
    model_checkpoint_cache: str
    supported_scope: str = (
        "Adult frontal chest radiographs (PA/AP) only. "
        "Not validated for lateral views, pediatric studies, CT/MRI, or non-chest anatomy."
    )
    overall_status: Literal["completed", "inconclusive_abstained"]
    abstention_reasons: List[str] = Field(default_factory=list)
    quality: ImageQualityReport
    dicom_metadata: Optional[DicomMetadataSummary] = None
    findings: List[PathologyFinding] = Field(default_factory=list)
    possible_findings: List[str] = Field(default_factory=list)
    limitations: List[str] = Field(default_factory=list)
    disclaimer: str = (
        "RESEARCH & EDUCATIONAL PROTOTYPE ONLY. Model scores are uncalibrated neural network "
        "outputs, NOT clinically calibrated probabilities and NOT a confirmed diagnosis. "
        "Always consult a qualified radiologist."
    )
    processing_time_ms: float
