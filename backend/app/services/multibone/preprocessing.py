"""Task-specific skeletal radiograph loading and preprocessing (independent of chest XRV pipeline)."""

from __future__ import annotations

from dataclasses import dataclass, field
from io import BytesIO
from pathlib import Path
from typing import Dict, Literal, Optional

import numpy as np
import pydicom
import torch
from PIL import Image, ImageOps, UnidentifiedImageError
from pydicom.errors import InvalidDicomError
from pydicom.multival import MultiValue
import torchvision.transforms as T
import torchvision.transforms.functional as TF

from backend.app.core.exceptions import InvalidInputFileError
from backend.app.schemas.xray import ImageQualityReport
from backend.app.services.imaging.quality import assess_image_quality


SUPPORTED_MULTIBONE_EXTENSIONS = {".dcm", ".png", ".jpg", ".jpeg"}
ALLOWED_RADIOGRAPHY_MODALITIES = {"DX", "CR", "RG", "XC", "RF"}


@dataclass
class SkeletalRadiograph:
    """Original and normalized skeletal radiograph with non-PHI technical & study metadata."""

    original_rgb_u8: np.ndarray
    gray_0_255: np.ndarray
    input_format: Literal["DICOM", "PNG", "JPEG"]
    quality: ImageQualityReport
    dicom_hints: Dict[str, Optional[str]] = field(default_factory=dict)
    monochrome1_inverted: bool = False
    rescale_applied: bool = False
    window_applied: bool = False
    study_uid_hash: Optional[str] = None
    view_position: Optional[str] = None


def _first_float(val: object) -> Optional[float]:
    if val is None:
        return None
    if isinstance(val, (MultiValue, list, tuple)):
        if not val:
            return None
        val = val[0]
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


def _clean_str(val: object) -> Optional[str]:
    if val is None:
        return None
    s = str(val).strip()
    return s if s else None


def _scale_0_255(arr: np.ndarray, low: Optional[float] = None, high: Optional[float] = None) -> np.ndarray:
    arr_f = arr.astype(np.float32)
    lo = float(np.min(arr_f)) if low is None else float(low)
    hi = float(np.max(arr_f)) if high is None else float(high)
    if hi <= lo:
        return np.zeros_like(arr_f, dtype=np.float32)
    return ((np.clip(arr_f, lo, hi) - lo) / (hi - lo)) * 255.0


def load_skeletal_radiograph(
    data: bytes,
    filename: str,
    max_bytes: int = 50 * 1024 * 1024,
) -> SkeletalRadiograph:
    """Load any skeletal radiograph (.dcm, .png, .jpg/.jpeg) without enforcing chest-only scope."""
    if not data:
        raise InvalidInputFileError("Uploaded radiograph file is empty.")
    if len(data) > max_bytes:
        raise InvalidInputFileError(
            f"Uploaded file ({len(data)} bytes) exceeds max limit ({max_bytes} bytes)."
        )

    ext = Path(filename or "").suffix.lower()
    if ext not in SUPPORTED_MULTIBONE_EXTENSIONS:
        raise InvalidInputFileError(
            f"Unsupported extension '{ext or 'none'}'. Allowed: .dcm, .png, .jpg, .jpeg."
        )

    if ext == ".dcm":
        return _load_skeletal_dicom(data)
    return _load_skeletal_raster(data)


def _load_skeletal_dicom(data: bytes) -> SkeletalRadiograph:
    try:
        ds = pydicom.dcmread(BytesIO(data), force=False)
    except (InvalidDicomError, Exception) as exc:
        raise InvalidInputFileError(f"Invalid or unreadable DICOM file: {exc}") from exc

    if not hasattr(ds, "PixelData"):
        raise InvalidInputFileError("DICOM file has no PixelData.")

    modality = _clean_str(getattr(ds, "Modality", None))
    if modality and modality.upper() not in ALLOWED_RADIOGRAPHY_MODALITIES:
        raise InvalidInputFileError(
            f"Unsupported DICOM Modality '{modality}'. Only projection radiography (DX/CR/RG) is supported."
        )

    try:
        raw_pixels = np.asarray(ds.pixel_array, dtype=np.float32)
    except Exception as exc:
        raise InvalidInputFileError(f"Failed to decode DICOM pixel array: {exc}") from exc

    samples = int(getattr(ds, "SamplesPerPixel", 1) or 1)
    if raw_pixels.ndim == 3:
        if samples >= 3 and raw_pixels.shape[-1] >= 3:
            raw_pixels = (
                0.299 * raw_pixels[..., 0]
                + 0.587 * raw_pixels[..., 1]
                + 0.114 * raw_pixels[..., 2]
            )
        elif raw_pixels.shape[0] == 1:
            raw_pixels = raw_pixels[0]
        else:
            raise InvalidInputFileError(
                f"Multi-frame DICOM volume ({raw_pixels.shape}) is not supported."
            )
    elif raw_pixels.ndim != 2:
        raise InvalidInputFileError(f"Unsupported DICOM array dimensions: {raw_pixels.shape}")

    slope = _first_float(getattr(ds, "RescaleSlope", None))
    intercept = _first_float(getattr(ds, "RescaleIntercept", None))
    rescale_applied = False
    if slope is not None or intercept is not None:
        raw_pixels = raw_pixels * (1.0 if slope is None else slope) + (0.0 if intercept is None else intercept)
        rescale_applied = True

    wc = _first_float(getattr(ds, "WindowCenter", None))
    ww = _first_float(getattr(ds, "WindowWidth", None))
    window_applied = False
    if wc is not None and ww is not None and ww > 0:
        gray = _scale_0_255(raw_pixels, low=wc - ww / 2.0, high=wc + ww / 2.0)
        window_applied = True
    else:
        gray = _scale_0_255(raw_pixels)

    photometric = _clean_str(getattr(ds, "PhotometricInterpretation", None))
    mono1 = False
    if photometric and photometric.upper() == "MONOCHROME1":
        gray = 255.0 - gray
        mono1 = True

    gray_u8 = np.clip(gray, 0.0, 255.0).astype(np.uint8)
    rgb_u8 = np.stack([gray_u8, gray_u8, gray_u8], axis=-1)
    quality = assess_image_quality(gray)

    dicom_hints = {
        "modality": modality,
        "body_part_examined": _clean_str(getattr(ds, "BodyPartExamined", None)),
        "study_description": _clean_str(getattr(ds, "StudyDescription", None)),
        "series_description": _clean_str(getattr(ds, "SeriesDescription", None)),
        "view_position": _clean_str(getattr(ds, "ViewPosition", None)),
        "photometric_interpretation": photometric,
    }

    return SkeletalRadiograph(
        original_rgb_u8=rgb_u8,
        gray_0_255=gray.astype(np.float32),
        input_format="DICOM",
        quality=quality,
        dicom_hints=dicom_hints,
        monochrome1_inverted=mono1,
        rescale_applied=rescale_applied,
        window_applied=window_applied,
        view_position=dicom_hints["view_position"],
    )


def _load_skeletal_raster(data: bytes) -> SkeletalRadiograph:
    try:
        with Image.open(BytesIO(data)) as img:
            img.load()
            fmt = (img.format or "").upper()
            if fmt not in {"PNG", "JPEG", "JPG"}:
                raise InvalidInputFileError(f"Unsupported image format '{fmt or 'unknown'}'.")
            if getattr(img, "is_animated", False):
                raise InvalidInputFileError("Animated images are not supported.")
            img = ImageOps.exif_transpose(img)
            rgb_u8 = np.asarray(img.convert("RGB"), dtype=np.uint8)
            gray = np.asarray(img.convert("L"), dtype=np.float32)
    except InvalidInputFileError:
        raise
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise InvalidInputFileError(f"Invalid or corrupted image file: {exc}") from exc

    quality = assess_image_quality(gray)
    norm_fmt: Literal["PNG", "JPEG"] = "PNG" if fmt == "PNG" else "JPEG"
    return SkeletalRadiograph(
        original_rgb_u8=rgb_u8,
        gray_0_255=gray,
        input_format=norm_fmt,
        quality=quality,
    )


def preprocess_for_imagenet_classifier(rgb_u8: np.ndarray, image_size: int = 320) -> torch.Tensor:
    """Task-specific skeletal classifier tensor (RGB, resize, ImageNet mean/std)."""
    pil = Image.fromarray(rgb_u8)
    tf = T.Compose(
        [
            T.Resize((image_size, image_size)),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    return tf(pil).unsqueeze(0)


def preprocess_for_fracture_detector(rgb_u8: np.ndarray) -> torch.Tensor:
    """Task-specific Faster R-CNN input tensor ([0, 1] RGB, preserving native aspect ratio)."""
    pil = Image.fromarray(rgb_u8)
    return TF.to_tensor(pil)
