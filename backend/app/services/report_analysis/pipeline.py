"""End-to-end radiology report extraction and medical NLP pipeline."""

from __future__ import annotations

import time
import uuid
from typing import Optional

from backend.app.core.config import get_settings
from backend.app.schemas.report import RadiologyReportAnalysisResponse
from backend.app.services.report_analysis.extractor import ReportOcrEngine, extract_report_bytes
from backend.app.services.report_analysis.nlp import analyze_report_text


REPORT_LIMITATIONS = [
    "Extraction uses deterministic section rules and NegEx-style cue scoping; atypical phrasing or complex multi-sentence negation may require manual review.",
    "Extracted findings are strictly anchored to verbatim source sentences and do not modify or override the radiologist's impression.",
    "Plain-language explanations are template-grounded summaries for educational clarity, not medical advice.",
]


def analyze_report_bytes(
    data: bytes,
    filename: str,
    max_bytes: Optional[int] = None,
    ocr_engine: Optional[ReportOcrEngine] = None,
) -> RadiologyReportAnalysisResponse:
    """Extract text from PDF or image report, verify OCR reliability, and parse findings."""
    start = time.perf_counter()
    settings = get_settings()
    limit = max_bytes if max_bytes is not None else settings.max_report_upload_bytes

    extracted = extract_report_bytes(
        data=data,
        filename=filename,
        max_bytes=limit,
        ocr_engine=ocr_engine,
    )

    if not extracted.ocr_metrics.reliable:
        reasons = "; ".join(extracted.ocr_metrics.warnings) or "OCR quality fell below threshold."
        elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)
        return RadiologyReportAnalysisResponse(
            analysis_id=str(uuid.uuid4()),
            input_format=extracted.input_format,
            extraction_method=extracted.extraction_method,
            reliability_status="unreliable_ocr",
            reliability_message=(
                f"The uploaded document could not be interpreted reliably ({reasons}). "
                "Please upload a clearer scan, higher-resolution photo, or original digital PDF."
            ),
            ocr_metrics=extracted.ocr_metrics,
            sections=[],
            extracted_findings=[],
            recommendations=[],
            plain_language_summary=(
                "Document text could not be interpreted reliably via OCR, so no automated findings "
                "or recommendations were extracted."
            ),
            extracted_text=extracted.text,
            limitations=REPORT_LIMITATIONS,
            processing_time_ms=elapsed_ms,
        )

    sections, findings, recommendations, summary = analyze_report_text(extracted.text)
    elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)
    return RadiologyReportAnalysisResponse(
        analysis_id=str(uuid.uuid4()),
        input_format=extracted.input_format,
        extraction_method=extracted.extraction_method,
        reliability_status="reliable",
        reliability_message=None,
        ocr_metrics=extracted.ocr_metrics,
        sections=sections,
        extracted_findings=findings,
        recommendations=recommendations,
        plain_language_summary=summary,
        extracted_text=extracted.text,
        limitations=REPORT_LIMITATIONS,
        processing_time_ms=elapsed_ms,
    )
