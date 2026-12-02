"""PDF digital text extraction and RapidOCR (PaddleOCR PP-OCRv4) report reader."""

from __future__ import annotations

import threading
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import List, Literal, Optional, Sequence, Tuple

import cv2
import numpy as np
import pymupdf
from PIL import Image, ImageOps, UnidentifiedImageError
from rapidocr import RapidOCR

from backend.app.core.config import get_settings
from backend.app.core.exceptions import InvalidInputFileError, ReportExtractionError
from backend.app.schemas.report import OcrReliabilityMetrics


SUPPORTED_REPORT_EXTENSIONS = {".pdf", ".png", ".jpg", ".jpeg"}
DIGITAL_PDF_MIN_CHARS = 40
OCR_MIN_ALNUM_RATIO = 0.45


@dataclass
class ExtractedReportDocument:
    """Raw extracted text and extraction/OCR diagnostics."""

    text: str
    input_format: Literal["PDF_TEXT", "PDF_SCANNED", "IMAGE_REPORT"]
    extraction_method: Literal["pymupdf_digital_text", "rapidocr_scanned_pdf", "rapidocr_image"]
    ocr_metrics: OcrReliabilityMetrics


class ReportOcrEngine:
    """Thread-safe lazy singleton wrapper around RapidOCR."""

    def __init__(self) -> None:
        self._engine: Optional[RapidOCR] = None
        self._lock = threading.Lock()

    def get_engine(self) -> RapidOCR:
        if self._engine is None:
            with self._lock:
                if self._engine is None:
                    self._engine = RapidOCR()
        return self._engine

    def run_on_bgr(self, img_bgr: np.ndarray) -> Tuple[str, List[float]]:
        """Run OCR on a BGR numpy image and reconstruct reading-order lines."""
        engine = self.get_engine()
        # Upscale small/low-res report images to improve OCR accuracy
        h, w = img_bgr.shape[:2]
        if max(h, w) < 1000 and min(h, w) > 0:
            scale = min(2.0, 1200.0 / max(h, w))
            img_bgr = cv2.resize(
                img_bgr,
                (int(round(w * scale)), int(round(h * scale))),
                interpolation=cv2.INTER_CUBIC,
            )

        output = engine(img_bgr)
        if not output or not output.txts:
            return "", []

        txts: Sequence[str] = output.txts or ()
        scores: Sequence[float] = output.scores or ()
        boxes = output.boxes

        if boxes is None or len(boxes) != len(txts):
            lines = [str(t).strip() for t in txts if str(t).strip()]
            return "\n".join(lines), [float(s) for s in scores]

        # Group OCR boxes into visual lines by vertical center, sorted left-to-right
        items = []
        for box, txt, score in zip(boxes, txts, scores):
            clean = str(txt).strip()
            if not clean:
                continue
            pts = np.asarray(box, dtype=np.float32)
            y_min = float(np.min(pts[:, 1]))
            y_max = float(np.max(pts[:, 1]))
            x_min = float(np.min(pts[:, 0]))
            y_center = 0.5 * (y_min + y_max)
            height = max(y_max - y_min, 8.0)
            items.append((y_center, x_min, height, clean, float(score)))

        if not items:
            return "", []

        items.sort(key=lambda it: (it[0], it[1]))
        lines_grouped: List[List[Tuple[float, float, float, str, float]]] = []
        for item in items:
            if not lines_grouped:
                lines_grouped.append([item])
                continue
            last_line = lines_grouped[-1]
            avg_y = sum(x[0] for x in last_line) / len(last_line)
            avg_h = sum(x[2] for x in last_line) / len(last_line)
            if abs(item[0] - avg_y) <= 0.6 * avg_h:
                last_line.append(item)
            else:
                lines_grouped.append([item])

        reconstructed_lines: List[str] = []
        all_scores: List[float] = []
        for line_items in lines_grouped:
            line_items.sort(key=lambda it: it[1])
            reconstructed_lines.append(" ".join(it[3] for it in line_items))
            all_scores.extend(it[4] for it in line_items)

        return "\n".join(reconstructed_lines), all_scores


_ocr_singleton = ReportOcrEngine()


def _compute_alnum_ratio(text: str) -> float:
    non_ws = [ch for ch in text if not ch.isspace()]
    if not non_ws:
        return 0.0
    alnum = sum(1 for ch in non_ws if ch.isalnum())
    return round(alnum / len(non_ws), 4)


def _evaluate_ocr_reliability(
    text: str,
    scores: List[float],
    page_count: int,
) -> OcrReliabilityMetrics:
    settings = get_settings()
    clean_text = text.strip()
    char_count = len(clean_text)
    alnum_ratio = _compute_alnum_ratio(clean_text)
    mean_conf = round(sum(scores) / len(scores), 4) if scores else 0.0
    min_conf = round(min(scores), 4) if scores else 0.0

    warnings: List[str] = []
    if not scores or char_count == 0:
        warnings.append("OCR detected no readable text in the document.")
    if char_count < settings.ocr_min_char_count:
        warnings.append(
            f"Extracted OCR text is too short ({char_count} chars < {settings.ocr_min_char_count} minimum)."
        )
    if scores and mean_conf < settings.ocr_min_mean_confidence:
        warnings.append(
            f"Mean OCR confidence ({mean_conf:.2f}) is below reliability threshold ({settings.ocr_min_mean_confidence:.2f})."
        )
    if char_count > 0 and alnum_ratio < OCR_MIN_ALNUM_RATIO:
        warnings.append(
            f"Low alphanumeric text ratio ({alnum_ratio:.2f} < {OCR_MIN_ALNUM_RATIO:.2f}); OCR output may be noisy or garbled."
        )

    reliable = len(warnings) == 0
    return OcrReliabilityMetrics(
        ocr_used=True,
        reliable=reliable,
        page_count=page_count,
        mean_confidence=mean_conf if scores else None,
        min_confidence=min_conf if scores else None,
        extracted_char_count=char_count,
        alphanumeric_ratio=alnum_ratio,
        warnings=warnings,
    )


def _extract_pdf_bytes(data: bytes, ocr_engine: ReportOcrEngine) -> ExtractedReportDocument:
    try:
        doc = pymupdf.open(stream=data, filetype="pdf")
    except Exception as exc:
        raise InvalidInputFileError(f"Invalid or corrupted PDF file: {exc}") from exc

    try:
        page_count = len(doc)
        if page_count == 0:
            raise InvalidInputFileError("PDF document contains zero pages.")

        digital_pages: List[str] = []
        for page in doc:
            digital_pages.append(page.get_text("text").strip())

        combined_digital = "\n\n".join(p for p in digital_pages if p).strip()
        if len(combined_digital) >= DIGITAL_PDF_MIN_CHARS:
            alnum_ratio = _compute_alnum_ratio(combined_digital)
            metrics = OcrReliabilityMetrics(
                ocr_used=False,
                reliable=True,
                page_count=page_count,
                mean_confidence=None,
                min_confidence=None,
                extracted_char_count=len(combined_digital),
                alphanumeric_ratio=alnum_ratio,
                warnings=[],
            )
            return ExtractedReportDocument(
                text=combined_digital,
                input_format="PDF_TEXT",
                extraction_method="pymupdf_digital_text",
                ocr_metrics=metrics,
            )

        # Fallback to OCR for scanned PDFs
        ocr_page_texts: List[str] = []
        all_scores: List[float] = []
        for page in doc:
            pix = page.get_pixmap(dpi=220, alpha=False)
            rgb = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
            if pix.n >= 3:
                bgr = cv2.cvtColor(rgb[:, :, :3], cv2.COLOR_RGB2BGR)
            else:
                bgr = cv2.cvtColor(rgb, cv2.COLOR_GRAY2BGR)
            page_text, page_scores = ocr_engine.run_on_bgr(bgr)
            if page_text:
                ocr_page_texts.append(page_text)
            all_scores.extend(page_scores)

        combined_ocr = "\n\n".join(ocr_page_texts).strip()
        metrics = _evaluate_ocr_reliability(combined_ocr, all_scores, page_count=page_count)
        return ExtractedReportDocument(
            text=combined_ocr,
            input_format="PDF_SCANNED",
            extraction_method="rapidocr_scanned_pdf",
            ocr_metrics=metrics,
        )
    finally:
        doc.close()


def _extract_image_report_bytes(data: bytes, ocr_engine: ReportOcrEngine) -> ExtractedReportDocument:
    try:
        with Image.open(BytesIO(data)) as img:
            img.load()
            fmt = (img.format or "").upper()
            if fmt not in {"PNG", "JPEG", "JPG"}:
                raise InvalidInputFileError(
                    f"Unsupported report image format '{fmt or 'unknown'}'."
                )
            img = ImageOps.exif_transpose(img).convert("RGB")
            rgb = np.asarray(img, dtype=np.uint8)
    except InvalidInputFileError:
        raise
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise InvalidInputFileError(f"Invalid or corrupted report image: {exc}") from exc

    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    ocr_text, scores = ocr_engine.run_on_bgr(bgr)
    metrics = _evaluate_ocr_reliability(ocr_text, scores, page_count=1)
    return ExtractedReportDocument(
        text=ocr_text.strip(),
        input_format="IMAGE_REPORT",
        extraction_method="rapidocr_image",
        ocr_metrics=metrics,
    )


def extract_report_bytes(
    data: bytes,
    filename: str,
    max_bytes: int = 25 * 1024 * 1024,
    ocr_engine: Optional[ReportOcrEngine] = None,
) -> ExtractedReportDocument:
    """Validate and extract text from a digital PDF, scanned PDF, or report photo."""
    if not data:
        raise InvalidInputFileError("Uploaded report file is empty.")
    if len(data) > max_bytes:
        raise InvalidInputFileError(
            f"Uploaded report ({len(data)} bytes) exceeds maximum allowed limit ({max_bytes} bytes)."
        )

    ext = Path(filename or "").suffix.lower()
    if ext not in SUPPORTED_REPORT_EXTENSIONS:
        raise InvalidInputFileError(
            f"Unsupported report file extension '{ext or 'none'}'. Allowed: .pdf, .png, .jpg, .jpeg."
        )

    engine = ocr_engine or _ocr_singleton
    try:
        if ext == ".pdf":
            return _extract_pdf_bytes(data, engine)
        return _extract_image_report_bytes(data, engine)
    except (InvalidInputFileError, ReportExtractionError):
        raise
    except Exception as exc:
        raise ReportExtractionError(f"Report extraction failed: {exc}") from exc
