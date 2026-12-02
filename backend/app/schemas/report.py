"""Pydantic schemas for radiology report extraction and medical NLP analysis."""

from __future__ import annotations

from typing import List, Literal, Optional

from pydantic import BaseModel, Field


class OcrReliabilityMetrics(BaseModel):
    """Diagnostics for PDF text extraction or OCR quality."""

    ocr_used: bool
    reliable: bool
    page_count: int = 1
    mean_confidence: Optional[float] = None
    min_confidence: Optional[float] = None
    extracted_char_count: int = 0
    alphanumeric_ratio: float = 0.0
    warnings: List[str] = Field(default_factory=list)


class ReportSection(BaseModel):
    """Detected structural section of a radiology report."""

    name: str
    text: str


class ExtractedReportFinding(BaseModel):
    """Medical abnormality/concept extracted from a report with negation/uncertainty & verbatim source."""

    term: str
    matched_phrase: str
    status: Literal["present", "absent_negated", "uncertain"]
    polarity_cue: Optional[str] = None
    section: str
    source_sentence: str


class ExtractedRecommendation(BaseModel):
    """Follow-up recommendation explicitly found in the source radiology report."""

    recommendation_text: str
    section: str
    source_sentence: str


class RadiologyReportAnalysisResponse(BaseModel):
    """Structured response for radiology report extraction and NLP analysis."""

    analysis_id: str
    pipeline: Literal["radiology_report"] = "radiology_report"
    input_format: Literal["PDF_TEXT", "PDF_SCANNED", "IMAGE_REPORT"]
    extraction_method: Literal["pymupdf_digital_text", "rapidocr_scanned_pdf", "rapidocr_image"]
    reliability_status: Literal["reliable", "unreliable_ocr"]
    reliability_message: Optional[str] = None
    ocr_metrics: OcrReliabilityMetrics
    sections: List[ReportSection] = Field(default_factory=list)
    extracted_findings: List[ExtractedReportFinding] = Field(default_factory=list)
    recommendations: List[ExtractedRecommendation] = Field(default_factory=list)
    plain_language_summary: str
    extracted_text: str
    limitations: List[str] = Field(default_factory=list)
    disclaimer: str = (
        "RESEARCH & EDUCATIONAL PROTOTYPE ONLY. Plain-language summaries and extracted terms "
        "are automated parsing aids anchored to the source report text. They do not alter the "
        "radiologist's impression and must not be used for clinical decision-making."
    )
    processing_time_ms: float
