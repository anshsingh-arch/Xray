"""Automated tests for MultiBone AI anatomy classification, model registry, router, specialists, and APIs.

Note: Synthetic pixel arrays and temporary uncalibrated weights are used solely to verify
software loading, preprocessing, routing, and PyTorch forward-pass plumbing—never as medical evidence.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from fastapi.testclient import TestClient

from backend.app.main import create_app
from backend.app.services.multibone.anatomy_classifier import classify_anatomy_bytes
from backend.app.services.multibone.preprocessing import load_skeletal_radiograph
from backend.app.services.multibone.registry import get_model_registry
from backend.app.services.multibone.router import analyze_fracture_bytes, route_and_analyze_xray
from backend.app.services.multibone.specialists import run_mura_inference
from ml.multibone.fracatlas import compute_box_iou, evaluate_fracture_detections
from ml.multibone.mura import build_mura_model, evaluate_mura_study_predictions
from tests.test_imaging_pipeline import _make_dicom_bytes, _make_png_bytes, _make_synthetic_chest_like_array


def test_model_registry_reflects_active_chest_and_honest_untrained_status() -> None:
    models = {m.model_id: m for m in get_model_registry()}
    assert "torchxrayvision_densenet121_chest" in models
    assert models["torchxrayvision_densenet121_chest"].checkpoint_present is True
    assert models["torchxrayvision_densenet121_chest"].status == "active_pretrained"

    assert models["mura_upper_extremity_abnormality"].status == "awaiting_training_checkpoint"
    assert models["fracatlas_fracture_detector"].status == "awaiting_training_checkpoint"
    assert models["grazpedwri_pediatric_wrist"].patient_population == "pediatric"
    assert models["skull_facial_research"].status == "unsupported_no_validated_dataset"


def test_anatomy_classification_dicom_and_uncertain_png() -> None:
    arr = _make_synthetic_chest_like_array(256)

    wrist_dcm = _make_dicom_bytes(arr.astype(np.uint16), body_part="WRIST", view_position="PA")
    wrist_res = classify_anatomy_bytes(wrist_dcm, "wrist.dcm")
    assert wrist_res.detected_region == "wrist"
    assert wrist_res.classification_method == "dicom_metadata"
    assert wrist_res.requires_manual_selection is False

    png_res = classify_anatomy_bytes(_make_png_bytes(arr), "unknown_xray.png")
    assert png_res.detected_region == "uncertain"
    assert png_res.requires_manual_selection is True
    assert png_res.uncertainty_status == "uncertain_manual_selection_required"


def test_router_chest_real_inference_and_region_isolation() -> None:
    arr = _make_synthetic_chest_like_array(256)
    png = _make_png_bytes(arr)

    # 1. Uncertain PNG asks for manual region selection instead of guessing
    uncertain = route_and_analyze_xray(png, "mystery.png")
    assert uncertain.status == "manual_region_required"
    assert uncertain.selected_model is None

    # 2. Chest routes to existing TorchXRayVision DenseNet121 (real inference!)
    chest = route_and_analyze_xray(png, "frontal.png", manual_region="chest")
    assert chest.status == "completed"
    assert chest.selected_model_id == "torchxrayvision_densenet121_chest"
    assert len(chest.raw_model_scores) == 18
    assert chest.calibrated_probabilities is None

    # 3. Adult wrist routes to MURA; pediatric wrist routes to isolated GRAZPEDWRI-DX
    adult_wrist = route_and_analyze_xray(png, "wrist.png", manual_region="wrist", patient_age_group="adult")
    assert adult_wrist.selected_model_id == "mura_upper_extremity_abnormality"
    assert adult_wrist.status == "model_not_trained_yet"

    ped_wrist = route_and_analyze_xray(png, "ped_wrist.png", manual_region="wrist", patient_age_group="pediatric")
    assert ped_wrist.selected_model_id == "grazpedwri_pediatric_wrist"
    assert ped_wrist.status == "model_not_trained_yet"

    # 4. Skull returns unsupported_region (never routed to unrelated model)
    skull = route_and_analyze_xray(png, "skull.png", manual_region="skull")
    assert skull.status == "unsupported_region"
    assert skull.selected_model is None


def test_mura_specialist_inference_plumbing_and_study_metrics(tmp_path: Path) -> None:
    # Save a temporary DenseNet121 checkpoint (untrained random weights) solely to verify inference plumbing
    model = build_mura_model(backbone="densenet121", pretrained=False)
    ckpt_path = tmp_path / "mura_plumbing.pt"
    torch.save({"state_dict": model.state_dict(), "backbone": "densenet121", "image_size": 224}, ckpt_path)

    arr = _make_synthetic_chest_like_array(256)
    radiograph = load_skeletal_radiograph(_make_png_bytes(arr), "hand.png")
    raw_scores, findings = run_mura_inference(radiograph, ckpt_path)
    assert "abnormal" in raw_scores and "normal" in raw_scores
    assert 0.0 <= raw_scores["abnormal"] <= 1.0
    assert abs((raw_scores["abnormal"] + raw_scores["normal"]) - 1.0) < 1e-4
    assert len(findings) == 1

    # Verify multi-view study-level aggregation & per-region metrics
    metrics = evaluate_mura_study_predictions(
        study_ids=["s1", "s1", "s2", "s2", "s3", "s4"],
        regions=["wrist", "wrist", "wrist", "wrist", "elbow", "elbow"],
        y_true_views=np.array([1, 1, 0, 0, 1, 0]),
        y_prob_views=np.array([0.8, 0.9, 0.1, 0.2, 0.85, 0.15]),
    )
    assert metrics["overall"]["studies"] == 4
    assert metrics["overall"]["auroc"] == 1.0
    assert "wrist" in metrics["per_region"]
    assert "elbow" in metrics["per_region"]


def test_fracatlas_detection_metrics_iou_and_ap50() -> None:
    assert abs(compute_box_iou([0, 0, 10, 10], [0, 0, 10, 10]) - 1.0) < 1e-6
    assert compute_box_iou([0, 0, 10, 10], [20, 20, 30, 30]) == 0.0

    summary = evaluate_fracture_detections(
        gt_boxes_per_image=[[[10, 10, 50, 50]], []],
        pred_boxes_per_image=[[[12, 12, 50, 50]], []],
        pred_scores_per_image=[[0.92], []],
        iou_threshold=0.5,
        score_threshold=0.5,
    )
    assert summary.true_positives == 1
    assert summary.false_positives == 0
    assert summary.false_negatives == 0
    assert summary.ap_50 == 1.0
    assert summary.mean_iou_tp > 0.8


def test_multibone_api_endpoints() -> None:
    app = create_app()
    arr = _make_synthetic_chest_like_array(256)
    png = _make_png_bytes(arr)

    with TestClient(app) as client:
        models_resp = client.get("/api/models")
        assert models_resp.status_code == 200
        assert models_resp.json()["active_models"] >= 1

        anat_resp = client.post(
            "/api/classify/anatomy",
            files={"file": ("scan.png", png, "image/png")},
        )
        assert anat_resp.status_code == 200
        assert anat_resp.json()["requires_manual_selection"] is True

        frac_resp = client.post(
            "/api/analyze/fracture",
            files={"file": ("wrist.png", png, "image/png")},
            data={"region": "wrist", "patient_age_group": "adult"},
        )
        assert frac_resp.status_code == 200
        assert frac_resp.json()["status"] == "model_not_trained_yet"

        route_resp = client.post(
            "/api/analyze/multibone",
            files={"file": ("chest.png", png, "image/png")},
            data={"manual_region": "chest"},
        )
        assert route_resp.status_code == 200
        assert route_resp.json()["status"] == "completed"
        assert len(route_resp.json()["raw_model_scores"]) == 18

        bad_resp = client.post(
            "/api/classify/anatomy",
            files={"file": ("corrupt.png", b"broken", "image/png")},
        )
        assert bad_resp.status_code == 400
