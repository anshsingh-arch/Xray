"""Image quality assessment for uploaded chest radiographs."""

from __future__ import annotations

import numpy as np

from backend.app.schemas.xray import ImageQualityReport


MIN_RECOMMENDED_DIM = 224
MIN_HARD_DIM = 128
MIN_ASPECT_RATIO = 0.5
MAX_ASPECT_RATIO = 2.0
MIN_DYNAMIC_RANGE = 20.0
MIN_STD_INTENSITY = 8.0
MAX_CLIPPED_RATIO = 0.45


def _estimate_sharpness(gray_0_255: np.ndarray) -> float:
    """Compute a simple 2D discrete Laplacian variance without external CV dependency."""
    arr = gray_0_255.astype(np.float32)
    if arr.shape[0] < 3 or arr.shape[1] < 3:
        return 0.0
    laplacian = (
        arr[:-2, 1:-1]
        + arr[2:, 1:-1]
        + arr[1:-1, :-2]
        + arr[1:-1, 2:]
        - 4.0 * arr[1:-1, 1:-1]
    )
    return float(np.var(laplacian))


def assess_image_quality(gray_0_255: np.ndarray) -> ImageQualityReport:
    """Evaluate spatial dimensions, contrast, clipping, and sharpness of a 2D grayscale radiograph."""
    if gray_0_255.ndim != 2:
        raise ValueError(f"Expected 2D grayscale array, got shape {gray_0_255.shape}")

    height, width = int(gray_0_255.shape[0]), int(gray_0_255.shape[1])
    aspect_ratio = round(width / max(height, 1), 4)

    arr = gray_0_255.astype(np.float32)
    min_val = float(np.min(arr))
    max_val = float(np.max(arr))
    dynamic_range = round(max_val - min_val, 3)
    mean_intensity = round(float(np.mean(arr)), 3)
    std_intensity = round(float(np.std(arr)), 3)

    total_pixels = float(arr.size)
    clipped_low_ratio = round(float(np.sum(arr <= 1.0)) / total_pixels, 4)
    clipped_high_ratio = round(float(np.sum(arr >= 254.0)) / total_pixels, 4)
    sharpness_score = round(_estimate_sharpness(arr), 3)

    issues: list[str] = []
    warnings: list[str] = []

    if min(height, width) < MIN_HARD_DIM:
        issues.append(
            f"Image resolution ({width}x{height}) is too low (< {MIN_HARD_DIM}px minimum)."
        )
    elif min(height, width) < MIN_RECOMMENDED_DIM:
        warnings.append(
            f"Image resolution ({width}x{height}) is below {MIN_RECOMMENDED_DIM}px; upscaling may degrade detail."
        )

    if aspect_ratio < MIN_ASPECT_RATIO or aspect_ratio > MAX_ASPECT_RATIO:
        issues.append(
            f"Aspect ratio ({aspect_ratio:.2f}) is outside expected frontal chest X-ray bounds ({MIN_ASPECT_RATIO}-{MAX_ASPECT_RATIO})."
        )

    if not np.isfinite(arr).all():
        issues.append("Image contains non-finite (NaN or Inf) pixel values.")

    if dynamic_range < MIN_DYNAMIC_RANGE or std_intensity < MIN_STD_INTENSITY:
        issues.append(
            f"Image has insufficient contrast/variance (dynamic range={dynamic_range:.1f}, std={std_intensity:.1f})."
        )

    if clipped_low_ratio > MAX_CLIPPED_RATIO:
        warnings.append(
            f"Large dark/underexposed region ({clipped_low_ratio * 100:.1f}% pixels near 0)."
        )
    if clipped_high_ratio > MAX_CLIPPED_RATIO:
        warnings.append(
            f"Large saturated/overexposed region ({clipped_high_ratio * 100:.1f}% pixels near 255)."
        )

    if clipped_low_ratio > 0.85 or clipped_high_ratio > 0.85:
        issues.append("Severe pixel saturation (>85% clipped pixels); radiograph cannot be reliably assessed.")

    if sharpness_score < 2.0 and not issues:
        warnings.append(
            f"Low edge sharpness (Laplacian variance={sharpness_score:.2f}); image may be severely blurred."
        )

    if issues:
        status = "fail"
        is_acceptable = False
    elif warnings:
        status = "warning"
        is_acceptable = True
    else:
        status = "pass"
        is_acceptable = True

    return ImageQualityReport(
        is_acceptable=is_acceptable,
        status=status,
        width=width,
        height=height,
        aspect_ratio=aspect_ratio,
        dynamic_range=dynamic_range,
        mean_intensity=mean_intensity,
        std_intensity=std_intensity,
        clipped_low_ratio=clipped_low_ratio,
        clipped_high_ratio=clipped_high_ratio,
        sharpness_score=sharpness_score,
        issues=issues,
        warnings=warnings,
    )
