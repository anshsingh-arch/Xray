"""FastAPI endpoint integration tests (real model inference, report extraction, and DB history)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from backend.app.database.session import configure_database, init_db
from backend.app.main import create_app
from tests.test_imaging_pipeline import _make_dicom_bytes, _make_png_bytes, _make_synthetic_chest_like_array
from tests.test_report_pipeline import SAMPLE_REPORT_TEXT, _make_digital_pdf


def test_api_health_xray_report_and_history(tmp_path: Path) -> None:
    db_file = tmp_path / "test_history.db"
    configure_database(f"sqlite:///{db_file.as_posix()}")
    assert init_db() is True

    app = create_app()
    with TestClient(app) as client:
        # 1. Health check
        health = client.get("/api/health")
        assert health.status_code == 200
        h_json = health.json()
        assert h_json["status"] == "ok"
        assert h_json["imaging_model"] == "densenet121-res224-all"
        assert h_json["database"]["connected"] is True

        # 2. Chest X-ray analysis (real TorchXRayVision inference on PNG)
        arr = _make_synthetic_chest_like_array(256)
        png_bytes = _make_png_bytes(arr)
        xray_resp = client.post(
            "/api/analyze/xray",
            files={"file": ("patient_john_doe_chest.png", png_bytes, "image/png")},
        )
        assert xray_resp.status_code == 200
        xray_json = xray_resp.json()
        assert xray_json["pipeline"] == "xray_image"
        assert xray_json["overall_status"] == "completed"
        assert len(xray_json["findings"]) == 18

        # 3. Invalid X-ray rejection
        bad_xray = client.post(
            "/api/analyze/xray",
            files={"file": ("bad.png", b"not-an-image", "image/png")},
        )
        assert bad_xray.status_code == 400

        # 4. Out-of-scope CT DICOM rejection
        ct_dcm = _make_dicom_bytes(arr.astype(np.uint16), modality="CT", body_part="CHEST")
        ct_resp = client.post(
            "/api/analyze/xray",
            files={"file": ("ct_scan.dcm", ct_dcm, "application/dicom")},
        )
        assert ct_resp.status_code == 422

        # 5. Radiology report analysis (digital PDF)
        pdf_bytes = _make_digital_pdf(SAMPLE_REPORT_TEXT)
        rep_resp = client.post(
            "/api/analyze/report",
            files={"file": ("jane_smith_report.pdf", pdf_bytes, "application/pdf")},
        )
        assert rep_resp.status_code == 200
        rep_json = rep_resp.json()
        assert rep_json["pipeline"] == "radiology_report"
        assert rep_json["reliability_status"] == "reliable"
        assert len(rep_json["extracted_findings"]) > 0

        # 6. De-identified history must contain 2 records and ZERO filenames/raw report text
        hist = client.get("/api/history")
        assert hist.status_code == 200
        hist_json = hist.json()
        assert hist_json["database_connected"] is True
        assert hist_json["count"] == 2
        serialized = hist.text
        assert "patient_john_doe" not in serialized
        assert "jane_smith" not in serialized
        assert "64-year-old" not in serialized
