"""Specialist PyTorch inference runners for MURA, FracAtlas, and GRAZPEDWRI-DX models.

All runners require genuine trained checkpoints on disk and NEVER fabricate outputs.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import torch

from backend.app.schemas.multibone import FractureDetectionBox
from backend.app.services.multibone.preprocessing import (
    SkeletalRadiograph,
    preprocess_for_fracture_detector,
    preprocess_for_imagenet_classifier,
)
from ml.multibone.fracatlas import build_fracture_detector
from ml.multibone.grazpedwri import GRAZPEDWRI_CLASSES, build_pediatric_wrist_detector
from ml.multibone.mura import build_mura_model


class ModelCheckpointUnavailableError(FileNotFoundError):
    """Raised when a specialist model checkpoint has not been trained/placed on disk yet."""


def run_mura_inference(
    radiograph: SkeletalRadiograph,
    checkpoint_path: Path,
) -> Tuple[Dict[str, float], List[Dict[str, object]]]:
    """Run real PyTorch MURA normal-vs-abnormal inference from a trained checkpoint."""
    if not checkpoint_path.is_file():
        raise ModelCheckpointUnavailableError(
            f"MURA checkpoint not found at {checkpoint_path}. Train on authorized MURA dataset first."
        )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    backbone = str(ckpt.get("backbone", "densenet121"))
    image_size = int(ckpt.get("image_size", 320))

    model = build_mura_model(backbone=backbone, pretrained=False)  # type: ignore[arg-type]
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    model.to(device)

    tensor = preprocess_for_imagenet_classifier(radiograph.original_rgb_u8, image_size=image_size).to(device)
    with torch.no_grad():
        logit = model(tensor).squeeze()
        abnormal_score = float(torch.sigmoid(logit).item())

    normal_score = round(1.0 - abnormal_score, 6)
    abnormal_score = round(abnormal_score, 6)
    raw_scores = {"abnormal": abnormal_score, "normal": normal_score}
    findings = [
        {
            "label": "abnormal" if abnormal_score >= 0.5 else "normal",
            "score": abnormal_score if abnormal_score >= 0.5 else normal_score,
            "note": (
                "MURA binary study abnormality score (abnormal does NOT specifically mean fracture; "
                "requires radiologist review)."
            ),
        }
    ]
    return raw_scores, findings


def run_fracture_detector_inference(
    radiograph: SkeletalRadiograph,
    checkpoint_path: Path,
    score_threshold: float = 0.5,
    pediatric: bool = False,
) -> Tuple[List[FractureDetectionBox], Dict[str, float], List[Dict[str, object]]]:
    """Run real Faster R-CNN fracture detection from FracAtlas or GRAZPEDWRI-DX checkpoint."""
    if not checkpoint_path.is_file():
        name = "GRAZPEDWRI-DX pediatric wrist" if pediatric else "FracAtlas fracture detector"
        raise ModelCheckpointUnavailableError(
            f"{name} checkpoint not found at {checkpoint_path}. Train model before running inference."
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    labels: List[str] = list(
        ckpt.get("labels", GRAZPEDWRI_CLASSES if pediatric else ["background", "suspected_fracture"])
    )

    if pediatric:
        model = build_pediatric_wrist_detector(pretrained=False)
    else:
        model = build_fracture_detector(num_classes=len(labels), pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    model.to(device)

    tensor = preprocess_for_fracture_detector(radiograph.original_rgb_u8).to(device)
    with torch.no_grad():
        outputs = model([tensor])[0]

    boxes_out: List[FractureDetectionBox] = []
    max_score_by_label: Dict[str, float] = {}
    for box, score_t, label_t in zip(outputs["boxes"], outputs["scores"], outputs["labels"]):
        score = float(score_t.item())
        if score < score_threshold:
            continue
        label_idx = int(label_t.item())
        label_name = labels[label_idx] if 0 <= label_idx < len(labels) else f"class_{label_idx}"
        coords = [round(float(v), 2) for v in box.cpu().tolist()]
        boxes_out.append(
            FractureDetectionBox(
                x1=coords[0],
                y1=coords[1],
                x2=coords[2],
                y2=coords[3],
                score=round(score, 5),
                label=label_name,
            )
        )
        max_score_by_label[label_name] = max(max_score_by_label.get(label_name, 0.0), round(score, 5))

    if not boxes_out:
        findings = [
            {
                "label": "no_suspected_fracture_detected",
                "score": 0.0,
                "note": f"No bounding boxes exceeded score threshold ({score_threshold:.2f}).",
            }
        ]
    else:
        findings = [
            {
                "label": b.label,
                "score": b.score,
                "bbox": [b.x1, b.y1, b.x2, b.y2],
                "note": "Suspected localized region; requires qualified radiologist confirmation.",
            }
            for b in boxes_out
        ]
    return boxes_out, max_score_by_label, findings
