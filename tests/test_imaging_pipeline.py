"""Unit and real-model integration tests for the chest X-ray imaging pipeline.

Note: Synthetic pixel arrays and synthetic DICOM files are used solely to verify
file decoding, DICOM normalization, quality gating, and model tensor execution.
They do not represent clinical cases or medical evidence.
"""

from __future__ import annotations

from io import BytesIO

import numpy as np
import pydicom
import pytest
from PIL import Image
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, SecondaryCaptureImageStorage, generate_uid

from backend.app.core.exceptions import InvalidInputFileError, OutOfScopeImageError
from backend.app.services.imaging.loader import load_radiograph_bytes
from backend.app.services.imaging.pipeline import analyze_xray_bytes


def _make_synthetic_chest_like_array(size: int = 256) -> np.ndarray:
    """Create a deterministic synthetic 2D uint8 array with lung-like contrast for pipeline testing."""
    yy, xx = np.mgrid[0:size, 0:size]
    cx, cy = size / 2.0, size / 2.0
    # Mediastinum bright column + two darker lung ovals + rib gradient
    base = np.full((size, size), 180.0, dtype=np.float32)
    left_lung = ((xx - cx * 0.65) ** 2) / (size * 0.16) ** 2 + ((yy - cy) ** 2) / (size * 0.28) ** 2 <= 1.0
    right_lung = ((xx - cx * 1.35) ** 2) / (size * 0.16) ** 2 + ((yy - cy) ** 2) / (size * 0.28) ** 2 <= 1.0
    base[left_lung | right_lung] = 55.0
    ribs = 12.0 * np.sin(yy / 8.0)
    arr = np.clip(base + ribs, 0, 255).astype(np.uint8)
    return arr


def _make_png_bytes(arr: np.ndarray) -> bytes:
    buf = BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


def _make_jpeg_bytes(arr: np.ndarray) -> bytes:
    buf = BytesIO()
    Image.fromarray(arr).convert("RGB").save(buf, format="JPEG", quality=95)
    return buf.getvalue()


def _make_dicom_bytes(
    arr: np.ndarray,
    *,
    modality: str = "DX",
    photometric: str = "MONOCHROME2",
    body_part: str = "CHEST",
    view_position: str = "PA",
    rescale_slope: float | None = None,
    rescale_intercept: float | None = None,
    window_center: float | None = None,
    window_width: float | None = None,
) -> bytes:
    file_meta = FileMetaDataset()
    file_meta.MediaStorageSOPClassUID = SecondaryCaptureImageStorage
    file_meta.MediaStorageSOPInstanceUID = generate_uid()
    file_meta.TransferSyntaxUID = ExplicitVRLittleEndian

    ds = FileDataset("synthetic.dcm", {}, file_meta=file_meta, preamble=b"\x00" * 128)
    ds.Modality = modality
    ds.BodyPartExamined = body_part
    ds.ViewPosition = view_position
    ds.PhotometricInterpretation = photometric
    ds.SamplesPerPixel = 1
    ds.Rows, ds.Columns = arr.shape
    ds.BitsAllocated = 16
    ds.BitsStored = 16
    ds.HighBit = 15
    ds.PixelRepresentation = 0
    if rescale_slope is not None:
        ds.RescaleSlope = rescale_slope
    if rescale_intercept is not None:
        ds.RescaleIntercept = rescale_intercept
    if window_center is not None:
        ds.WindowCenter = window_center
    if window_width is not None:
        ds.WindowWidth = window_width

    ds.PixelData = arr.astype(np.uint16).tobytes()
    buf = BytesIO()
    pydicom.dcmwrite(buf, ds, enforce_file_format=True)
    return buf.getvalue()


def test_png_and_jpeg_loading() -> None:
    arr = _make_synthetic_chest_like_array(256)
    png_loaded = load_radiograph_bytes(_make_png_bytes(arr), "chest_pa.png")
    assert png_loaded.input_format == "PNG"
    assert png_loaded.gray_0_255.shape == (256, 256)

    jpg_loaded = load_radiograph_bytes(_make_jpeg_bytes(arr), "chest_ap.jpg")
    assert jpg_loaded.input_format == "JPEG"
    assert jpg_loaded.gray_0_255.shape == (256, 256)


def test_dicom_monochrome1_inversion_and_rescale_windowing() -> None:
    # Build a synthetic array where center is high density (200) and border is air (20)
    raw = np.full((256, 256), 20, dtype=np.uint16)
    raw[64:192, 64:192] = 200

    # In MONOCHROME1, stored values are inverted (air=200, dense=20)
    raw_mono1 = np.full((256, 256), 200, dtype=np.uint16)
    raw_mono1[64:192, 64:192] = 20

    dcm_m2 = _make_dicom_bytes(
        raw,
        photometric="MONOCHROME2",
        rescale_slope=1.0,
        rescale_intercept=0.0,
        window_center=110.0,
        window_width=180.0,
    )
    dcm_m1 = _make_dicom_bytes(
        raw_mono1,
        photometric="MONOCHROME1",
        rescale_slope=1.0,
        rescale_intercept=0.0,
        window_center=110.0,
        window_width=180.0,
    )

    loaded_m2 = load_radiograph_bytes(dcm_m2, "mono2.dcm")
    loaded_m1 = load_radiograph_bytes(dcm_m1, "mono1.dcm")

    assert loaded_m2.dicom_metadata is not None
    assert loaded_m2.dicom_metadata.monochrome1_inverted is False
    assert loaded_m2.dicom_metadata.rescale_applied is True
    assert loaded_m2.dicom_metadata.window_applied is True

    assert loaded_m1.dicom_metadata is not None
    assert loaded_m1.dicom_metadata.monochrome1_inverted is True
    # After MONOCHROME1 inversion, dense center should be brighter than border air
    assert loaded_m1.gray_0_255[128, 128] > loaded_m1.gray_0_255[10, 10]
    assert np.allclose(loaded_m1.gray_0_255, loaded_m2.gray_0_255, atol=1e-3)


def test_invalid_images_and_out_of_scope_dicom_rejected() -> None:
    with pytest.raises(InvalidInputFileError):
        load_radiograph_bytes(b"", "empty.png")

    with pytest.raises(InvalidInputFileError):
        load_radiograph_bytes(b"not-a-valid-image", "corrupt.png")

    with pytest.raises(InvalidInputFileError):
        load_radiograph_bytes(b"1234", "report.pdf")

    arr = _make_synthetic_chest_like_array(256).astype(np.uint16)
    ct_dcm = _make_dicom_bytes(arr, modality="CT", body_part="CHEST")
    with pytest.raises(OutOfScopeImageError):
        load_radiograph_bytes(ct_dcm, "ct_slice.dcm")

    knee_dcm = _make_dicom_bytes(arr, modality="DX", body_part="KNEE")
    with pytest.raises(OutOfScopeImageError):
        load_radiograph_bytes(knee_dcm, "knee.dcm")


def test_quality_failure_and_lateral_view_abstain() -> None:
    # Flat low-contrast image must trigger inconclusive_abstained
    flat = np.full((256, 256), 120, dtype=np.uint8)
    result_flat = analyze_xray_bytes(_make_png_bytes(flat), "flat.png")
    assert result_flat.overall_status == "inconclusive_abstained"
    assert result_flat.quality.is_acceptable is False
    assert result_flat.findings == []

    # Low resolution (<128px) must abstain
    tiny = _make_synthetic_chest_like_array(64)
    result_tiny = analyze_xray_bytes(_make_png_bytes(tiny), "tiny.png")
    assert result_tiny.overall_status == "inconclusive_abstained"
    assert result_tiny.quality.is_acceptable is False

    # Lateral view DICOM must abstain cleanly
    arr = _make_synthetic_chest_like_array(256).astype(np.uint16)
    lat_dcm = _make_dicom_bytes(arr, view_position="LATERAL")
    result_lat = analyze_xray_bytes(lat_dcm, "lateral.dcm")
    assert result_lat.overall_status == "inconclusive_abstained"
    assert any("lateral" in r.lower() for r in result_lat.abstention_reasons)


def test_real_torchxrayvision_inference_png_and_dicom() -> None:
    """Run real pretrained densenet121-res224-all inference on valid PNG and DICOM inputs."""
    arr = _make_synthetic_chest_like_array(280)
    png_res = analyze_xray_bytes(_make_png_bytes(arr), "synthetic_frontal.png")

    assert png_res.overall_status == "completed"
    assert png_res.model_name == "densenet121-res224-all"
    assert len(png_res.findings) == 18
    labels = {f.label for f in png_res.findings}
    assert {"Cardiomegaly", "Effusion", "Consolidation", "Edema", "Atelectasis", "Pneumothorax"}.issubset(
        labels
    )
    for finding in png_res.findings:
        assert 0.0 <= finding.score <= 1.0

    dcm_bytes = _make_dicom_bytes(arr.astype(np.uint16), photometric="MONOCHROME2", view_position="PA")
    dcm_res = analyze_xray_bytes(dcm_bytes, "synthetic_frontal.dcm")
    assert dcm_res.overall_status == "completed"
    assert dcm_res.input_format == "DICOM"
    assert len(dcm_res.findings) == 18
