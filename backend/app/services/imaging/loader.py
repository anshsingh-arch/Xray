"""Image loading, validation, and DICOM normalization for chest radiographs."""

from __future__ import annotations

from dataclasses import dataclass, field
from io import BytesIO
from pathlib import Path
from typing import Literal, Optional

import numpy as np
import pydicom
from PIL import Image, ImageOps, UnidentifiedImageError
from pydicom.errors import InvalidDicomError
from pydicom.multival import MultiValue

from backend.app.core.exceptions import InvalidInputFileError, OutOfScopeImageError
from backend.app.schemas.xray import DicomMetadataSummary


SUPPORTED_XRAY_EXTENSIONS = {".dcm", ".png", ".jpg", ".jpeg"}
ALLOWED_DICOM_MODALITIES = {"DX", "CR", "RG", "XC"}
CHEST_BODY_PARTS = {"CHEST", "THORAX", "LUNG", "LUNGS", "PORT CHEST", "CHEST PA", "CHEST AP"}
LATERAL_VIEW_TOKENS = {"LAT", "LATERAL", "LL", "RL", "LEFT LATERAL", "RIGHT LATERAL"}


@dataclass
class LoadedRadiograph:
    """Normalized 2D grayscale chest radiograph ready for quality check & XRV preprocessing."""

    gray_0_255: np.ndarray
    input_format: Literal["DICOM", "PNG", "JPEG"]
    dicom_metadata: Optional[DicomMetadataSummary] = None
    scope_warnings: list[str] = field(default_factory=list)
    abstention_reasons: list[str] = field(default_factory=list)


def _first_numeric(val: object) -> Optional[float]:
    if val is None:
        return None
    if isinstance(val, (MultiValue, list, tuple)):
        if len(val) == 0:
            return None
        val = val[0]
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


def _clean_tag_str(val: object) -> Optional[str]:
    if val is None:
        return None
    s = str(val).strip()
    return s if s else None


def _scale_to_0_255(arr: np.ndarray, low: Optional[float] = None, high: Optional[float] = None) -> np.ndarray:
    """Linearly scale array into float32 [0.0, 255.0]."""
    arr_f = arr.astype(np.float32)
    lo = float(np.min(arr_f)) if low is None else float(low)
    hi = float(np.max(arr_f)) if high is None else float(high)
    if hi <= lo:
        return np.zeros_like(arr_f, dtype=np.float32)
    clipped = np.clip(arr_f, lo, hi)
    return ((clipped - lo) / (hi - lo)) * 255.0


def _load_dicom_bytes(data: bytes) -> LoadedRadiograph:
    try:
        ds = pydicom.dcmread(BytesIO(data), force=False)
    except InvalidDicomError as exc:
        raise InvalidInputFileError(f"Invalid DICOM file: {exc}") from exc
    except Exception as exc:
        raise InvalidInputFileError(f"Failed to parse DICOM file: {exc}") from exc

    if not hasattr(ds, "PixelData"):
        raise InvalidInputFileError("DICOM file contains no PixelData element.")

    modality = _clean_tag_str(getattr(ds, "Modality", None))
    if modality and modality.upper() not in ALLOWED_DICOM_MODALITIES:
        raise OutOfScopeImageError(
            f"Unsupported DICOM Modality '{modality}'. Only chest radiography (DX/CR) is supported."
        )

    body_part = _clean_tag_str(getattr(ds, "BodyPartExamined", None))
    view_pos = _clean_tag_str(getattr(ds, "ViewPosition", None))
    photometric = _clean_tag_str(getattr(ds, "PhotometricInterpretation", None))
    patient_age = _clean_tag_str(getattr(ds, "PatientAge", None))

    abstention_reasons: list[str] = []
    scope_warnings: list[str] = []

    if body_part and body_part.upper() not in CHEST_BODY_PARTS:
        raise OutOfScopeImageError(
            f"Unsupported DICOM BodyPartExamined '{body_part}'. Only adult chest radiographs are supported."
        )

    if view_pos and view_pos.upper() in LATERAL_VIEW_TOKENS:
        abstention_reasons.append(
            f"DICOM ViewPosition '{view_pos}' indicates a lateral projection; only frontal (PA/AP) radiographs are supported."
        )

    if patient_age:
        # Check DICOM AS format e.g. '008Y', '012M' for pediatric studies
        age_upper = patient_age.upper()
        try:
            if age_upper.endswith("Y") and int(age_upper[:-1]) < 18:
                abstention_reasons.append(
                    f"DICOM PatientAge '{patient_age}' indicates a pediatric subject (<18 years); model scope is adult frontal chest X-rays."
                )
            elif age_upper.endswith(("M", "W", "D")):
                abstention_reasons.append(
                    f"DICOM PatientAge '{patient_age}' indicates a pediatric subject; model scope is adult frontal chest X-rays."
                )
        except ValueError:
            pass

    try:
        pixel_array = ds.pixel_array
    except Exception as exc:
        raise InvalidInputFileError(f"Unable to decode DICOM pixel array: {exc}") from exc

    arr = np.asarray(pixel_array, dtype=np.float32)
    samples_per_pixel = int(getattr(ds, "SamplesPerPixel", 1) or 1)

    if arr.ndim == 3:
        if samples_per_pixel >= 3 and arr.shape[-1] >= 3:
            # Convert RGB/YBR to grayscale luminance
            arr = 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]
        elif arr.shape[0] == 1:
            arr = arr[0]
        else:
            raise InvalidInputFileError(
                f"Multi-frame DICOM volume (shape {arr.shape}) is not supported; provide a single-frame frontal radiograph."
            )
    elif arr.ndim != 2:
        raise InvalidInputFileError(f"Unsupported DICOM pixel array dimensions: {arr.shape}")

    rescale_slope = _first_numeric(getattr(ds, "RescaleSlope", None))
    rescale_intercept = _first_numeric(getattr(ds, "RescaleIntercept", None))
    rescale_applied = False
    if rescale_slope is not None or rescale_intercept is not None:
        slope = 1.0 if rescale_slope is None else rescale_slope
        intercept = 0.0 if rescale_intercept is None else rescale_intercept
        arr = arr * slope + intercept
        rescale_applied = True

    win_center = _first_numeric(getattr(ds, "WindowCenter", None))
    win_width = _first_numeric(getattr(ds, "WindowWidth", None))
    window_applied = False
    if win_center is not None and win_width is not None and win_width > 0:
        low = win_center - (win_width / 2.0)
        high = win_center + (win_width / 2.0)
        gray_0_255 = _scale_to_0_255(arr, low=low, high=high)
        window_applied = True
    else:
        gray_0_255 = _scale_to_0_255(arr)

    monochrome1_inverted = False
    if photometric and photometric.upper() == "MONOCHROME1":
        # MONOCHROME1: 0 = white (dense), max = black (air). Invert to MONOCHROME2 convention.
        gray_0_255 = 255.0 - gray_0_255
        monochrome1_inverted = True

    meta = DicomMetadataSummary(
        modality=modality,
        photometric_interpretation=photometric,
        view_position=view_pos,
        body_part_examined=body_part,
        monochrome1_inverted=monochrome1_inverted,
        rescale_applied=rescale_applied,
        window_applied=window_applied,
        rows=int(arr.shape[0]),
        columns=int(arr.shape[1]),
    )

    return LoadedRadiograph(
        gray_0_255=gray_0_255.astype(np.float32),
        input_format="DICOM",
        dicom_metadata=meta,
        scope_warnings=scope_warnings,
        abstention_reasons=abstention_reasons,
    )


def _load_raster_bytes(data: bytes, expected_format: Literal["PNG", "JPEG"]) -> LoadedRadiograph:
    try:
        with Image.open(BytesIO(data)) as img:
            img.load()
            actual_fmt = (img.format or "").upper()
            if actual_fmt not in {"PNG", "JPEG", "JPG"}:
                raise InvalidInputFileError(
                    f"Unsupported image format '{actual_fmt or 'unknown'}'. Expected PNG or JPEG."
                )
            if getattr(img, "is_animated", False):
                raise InvalidInputFileError("Animated multi-frame images are not supported.")
            img = ImageOps.exif_transpose(img)
            gray_img = img.convert("L")
            arr = np.asarray(gray_img, dtype=np.float32)
    except InvalidInputFileError:
        raise
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise InvalidInputFileError(f"Invalid or corrupted {expected_format} image: {exc}") from exc

    normalized_fmt: Literal["PNG", "JPEG"] = "PNG" if actual_fmt == "PNG" else "JPEG"
    return LoadedRadiograph(
        gray_0_255=arr,
        input_format=normalized_fmt,
        dicom_metadata=None,
    )


def load_radiograph_bytes(
    data: bytes,
    filename: str,
    max_bytes: int = 50 * 1024 * 1024,
) -> LoadedRadiograph:
    """Validate and load an uploaded chest X-ray (DICOM, PNG, or JPEG)."""
    if not data:
        raise InvalidInputFileError("Uploaded file is empty.")
    if len(data) > max_bytes:
        raise InvalidInputFileError(
            f"Uploaded file ({len(data)} bytes) exceeds maximum allowed limit ({max_bytes} bytes)."
        )

    ext = Path(filename or "").suffix.lower()
    if ext not in SUPPORTED_XRAY_EXTENSIONS:
        raise InvalidInputFileError(
            f"Unsupported file extension '{ext or 'none'}'. Allowed: .dcm, .png, .jpg, .jpeg."
        )

    if ext == ".dcm":
        return _load_dicom_bytes(data)
    if ext == ".png":
        return _load_raster_bytes(data, expected_format="PNG")
    return _load_raster_bytes(data, expected_format="JPEG")
