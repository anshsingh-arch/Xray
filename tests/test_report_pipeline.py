"""Tests for radiology report PDF extraction, OCR reliability gating, and medical NLP."""

from __future__ import annotations

from io import BytesIO

import numpy as np
import pymupdf
import pytest
from PIL import Image, ImageDraw

from backend.app.core.exceptions import InvalidInputFileError
from backend.app.services.report_analysis.nlp import analyze_report_text
from backend.app.services.report_analysis.pipeline import analyze_report_bytes


SAMPLE_REPORT_TEXT = """CLINICAL HISTORY: 64-year-old with shortness of breath and cough.

TECHNIQUE: Portable AP chest radiograph.

FINDINGS:
Mild cardiomegaly is present.
There is a small left pleural effusion with adjacent left basilar atelectasis.
No pneumothorax or pulmonary edema is seen.
Cannot exclude early right lower lobe pneumonia.

IMPRESSION:
1. Mild cardiomegaly and small left pleural effusion.
2. No pneumothorax.
3. Recommend follow-up chest CT if symptoms persist and correlate clinically.
"""


def _make_digital_pdf(text: str) -> bytes:
    doc = pymupdf.open()
    page = doc.new_page(width=612, height=792)
    page.insert_textbox(pymupdf.Rect(50, 50, 560, 740), text, fontsize=11)
    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


def _render_text_to_png_bytes(text: str, width: int = 1200, height: int = 900) -> bytes:
    img = Image.new("RGB", (width, height), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)
    y = 40
    for line in text.splitlines():
        draw.text((40, y), line, fill=(0, 0, 0))
        y += 28
    buf = BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _make_scanned_pdf_from_png(png_bytes: bytes) -> bytes:
    doc = pymupdf.open()
    page = doc.new_page(width=612, height=792)
    page.insert_image(page.rect, stream=png_bytes)
    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


def test_digital_pdf_extraction_sections_negation_and_recommendations() -> None:
    pdf_bytes = _make_digital_pdf(SAMPLE_REPORT_TEXT)
    res = analyze_report_bytes(pdf_bytes, "chest_report.pdf")

    assert res.input_format == "PDF_TEXT"
    assert res.extraction_method == "pymupdf_digital_text"
    assert res.reliability_status == "reliable"

    section_names = [s.name for s in res.sections]
    assert "Clinical History" in section_names
    assert "Findings" in section_names
    assert "Impression" in section_names

    by_term = {(f.term, f.section): f for f in res.extracted_findings}
    assert by_term[("Cardiomegaly", "Findings")].status == "present"
    assert by_term[("Pleural effusion", "Findings")].status == "present"
    assert by_term[("Atelectasis", "Findings")].status == "present"
    assert by_term[("Pneumothorax", "Findings")].status == "absent_negated"
    assert by_term[("Pulmonary edema", "Findings")].status == "absent_negated"
    assert by_term[("Pneumonia", "Findings")].status == "uncertain"

    # Every extracted finding must preserve its exact verbatim source sentence
    for finding in res.extracted_findings:
        assert finding.source_sentence in res.extracted_text.replace("\r\n", "\n") or finding.source_sentence.rstrip(".") in res.extracted_text

    # Recommendation explicitly present in text must be highlighted
    assert len(res.recommendations) >= 1
    assert any("follow-up chest CT" in r.source_sentence for r in res.recommendations)


def test_nlp_contrastive_clause_negation() -> None:
    text = (
        "FINDINGS: No pleural effusion or pneumothorax, but moderate pulmonary edema is present. "
        "Consolidation is not identified. Possible small right pulmonary nodule."
    )
    _, findings, recommendations, _ = analyze_report_text(text)
    status_map = {f.term: f.status for f in findings}
    assert status_map["Pleural effusion"] == "absent_negated"
    assert status_map["Pneumothorax"] == "absent_negated"
    assert status_map["Pulmonary edema"] == "present"
    assert status_map["Consolidation"] == "absent_negated"
    assert status_map["Pulmonary nodule"] == "uncertain"
    assert recommendations == []


def test_real_ocr_on_report_image_and_scanned_pdf() -> None:
    # Render crisp multi-line text with larger font/scale by building on 800x500 then upscaling or drawing cleanly
    img = Image.new("RGB", (900, 500), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)
    lines = [
        "FINDINGS:",
        "Cardiomegaly is present.",
        "No pneumothorax or pleural effusion.",
        "IMPRESSION:",
        "Mild cardiomegaly without acute airspace disease.",
    ]
    y = 40
    for line in lines:
        draw.text((40, y), line, fill=(0, 0, 0))
        y += 45
    # Upscale 2x so bitmap PIL default font is cleanly legible to OCR
    img = img.resize((1800, 1000), resample=Image.Resampling.NEAREST)
    buf = BytesIO()
    img.save(buf, format="PNG")
    png_bytes = buf.getvalue()

    img_res = analyze_report_bytes(png_bytes, "photo_report.png")
    assert img_res.input_format == "IMAGE_REPORT"
    assert img_res.extraction_method == "rapidocr_image"
    assert img_res.reliability_status == "reliable"
    assert "cardiomegaly" in img_res.extracted_text.lower()

    scanned_pdf = _make_scanned_pdf_from_png(png_bytes)
    pdf_res = analyze_report_bytes(scanned_pdf, "scanned_report.pdf")
    assert pdf_res.input_format == "PDF_SCANNED"
    assert pdf_res.extraction_method == "rapidocr_scanned_pdf"
    assert pdf_res.reliability_status == "reliable"
    assert "cardiomegaly" in pdf_res.extracted_text.lower()


def test_unreliable_ocr_fails_safely_without_hallucinated_findings() -> None:
    # Blank white report image has zero text -> OCR must report unreliable_ocr
    blank = np.full((600, 800, 3), 255, dtype=np.uint8)
    buf = BytesIO()
    Image.fromarray(blank).save(buf, format="PNG")

    res = analyze_report_bytes(buf.getvalue(), "blank_scan.png")
    assert res.reliability_status == "unreliable_ocr"
    assert res.ocr_metrics.reliable is False
    assert res.extracted_findings == []
    assert res.recommendations == []
    assert "could not be interpreted reliably" in (res.reliability_message or "").lower()


def test_invalid_report_files_rejected() -> None:
    with pytest.raises(InvalidInputFileError):
        analyze_report_bytes(b"", "empty.pdf")

    with pytest.raises(InvalidInputFileError):
        analyze_report_bytes(b"not-a-pdf", "corrupt.pdf")

    with pytest.raises(InvalidInputFileError):
        analyze_report_bytes(b"hello", "notes.txt")
