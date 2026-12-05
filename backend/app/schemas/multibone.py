"""Pydantic schemas for MultiBone AI multi-region anatomy classification, model registry, and routing."""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field


AnatomicalRegion = Literal[
    "chest",
    "shoulder",
    "humerus",
    "elbow",
    "forearm",
    "wrist",
    "hand",
    "finger",
    "hip",
    "femur",
    "knee",
    "leg",
    "ankle",
    "foot",
    "spine",
    "cervical_spine",
    "thoracic_spine",
    "lumbar_spine",
    "sacrum",
    "skull",
    "facial_bones",
    "unsupported",
    "uncertain",
]

ModelAvailabilityStatus = Literal[
    "active_pretrained",
    "active_trained",
    "awaiting_training_checkpoint",
    "research_not_trained",
    "unsupported_no_validated_dataset",
]


class ModelRegistryEntry(BaseModel):
    """Metadata describing a registered specialist model in the central registry."""

    model_id: str
    model_name: str
    model_version: str
    architecture: str
    training_dataset: str
    supported_anatomy: List[str]
    supported_task: str
    patient_population: Literal["adult", "pediatric", "general_research"]
    supported_input_formats: List[str]
    preprocessing_requirements: str
    checkpoint_location: str
    checkpoint_present: bool
    status: ModelAvailabilityStatus
    output_labels: List[str]
    evaluation_results: Optional[Dict[str, Any]] = None
    license_info: str
    limitations: List[str] = Field(default_factory=list)


class ModelRegistryResponse(BaseModel):
    """Response for GET /api/models."""

    total_models: int
    active_models: int
    models: List[ModelRegistryEntry]


class AnatomyClassificationResponse(BaseModel):
    """Response for POST /api/classify/anatomy."""

    upload_id: str
    detected_region: AnatomicalRegion
    confidence: Optional[float] = None
    classification_method: Literal[
        "dicom_metadata",
        "vision_model",
        "dicom_and_vision_consensus",
        "uncertain_manual_required",
    ]
    requires_manual_selection: bool
    uncertainty_status: Literal["confident", "uncertain_manual_selection_required"]
    candidate_regions: List[str] = Field(default_factory=list)
    dicom_hints: Dict[str, Optional[str]] = Field(default_factory=dict)
    warnings: List[str] = Field(default_factory=list)
    processing_time_ms: float


class FractureDetectionBox(BaseModel):
    """Bounding box localization output for suspected fractures."""

    x1: float
    y1: float
    x2: float
    y2: float
    score: float = Field(ge=0.0, le=1.0)
    label: str


class MultiBoneAnalysisResponse(BaseModel):
    """Unified structured response for multi-region routed X-ray and fracture endpoints."""

    upload_id: str
    detected_region: AnatomicalRegion
    region_source: Literal["automatic_dicom", "automatic_vision", "manual_selection", "uncertain"]
    selected_model: Optional[str] = None
    selected_model_id: Optional[str] = None
    model_version: Optional[str] = None
    supported_task: Optional[str] = None
    status: Literal[
        "completed",
        "inconclusive_abstained",
        "manual_region_required",
        "model_not_trained_yet",
        "unsupported_region",
    ]
    predicted_findings: List[Dict[str, Any]] = Field(default_factory=list)
    raw_model_scores: Dict[str, float] = Field(default_factory=dict)
    calibrated_probabilities: Optional[Dict[str, float]] = None
    detection_boxes: List[FractureDetectionBox] = Field(default_factory=list)
    image_quality_status: str
    uncertainty_status: str
    processing_errors: List[str] = Field(default_factory=list)
    human_review_status: Literal["required_radiologist_review"] = "required_radiologist_review"
    limitations: List[str] = Field(default_factory=list)
    disclaimer: str = (
        "RESEARCH & EDUCATIONAL PROTOTYPE ONLY. Never treat AI model outputs as a confirmed "
        "medical diagnosis. Radiologist evaluation and independent clinical validation are required."
    )
    processing_time_ms: float
