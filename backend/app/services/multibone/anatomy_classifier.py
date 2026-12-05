"""Anatomical region classifier combining DICOM metadata inspection and optional trained vision model.

Never guesses randomly when DICOM metadata is missing/ambiguous and no trained vision checkpoint
exists: returns detected_region='uncertain' with requires_manual_selection=True.
"""

from __future__ import annotations

import re
import time
import uuid
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch

from backend.app.core.config import PROJECT_ROOT, get_settings
from backend.app.schemas.multibone import AnatomicalRegion, AnatomyClassificationResponse
from backend.app.services.multibone.preprocessing import (
    SkeletalRadiograph,
    load_skeletal_radiograph,
    preprocess_for_imagenet_classifier,
)
from ml.multibone.anatomy_classifier_train import build_anatomy_model


DICOM_REGION_PATTERNS: List[Tuple[AnatomicalRegion, re.Pattern[str]]] = [
    ("chest", re.compile(r"\b(?:chest|thorax|lung|lungs|cxr|pa\s+chest|ap\s+chest)\b", re.I)),
    ("shoulder", re.compile(r"\b(?:shoulder|clavicle|scapula|ac\s+joint|glenohumeral)\b", re.I)),
    ("humerus", re.compile(r"\b(?:humerus|upper\s+arm)\b", re.I)),
    ("elbow", re.compile(r"\b(?:elbow|olecranon)\b", re.I)),
    ("forearm", re.compile(r"\b(?:forearm|radius|ulna)\b", re.I)),
    ("wrist", re.compile(r"\b(?:wrist|carpal|scaphoid)\b", re.I)),
    ("hand", re.compile(r"\b(?:hand|metacarpal|palm)\b", re.I)),
    ("finger", re.compile(r"\b(?:finger|digit|phalanx|phalanges|thumb)\b", re.I)),
    ("hip", re.compile(r"\b(?:hip|pelvis|acetabul(?:um|ar)|sacroiliac)\b", re.I)),
    ("femur", re.compile(r"\b(?:femur|thigh|femoral)\b", re.I)),
    ("knee", re.compile(r"\b(?:knee|patella|tibial\s+plateau)\b", re.I)),
    ("leg", re.compile(r"\b(?:tibia|fibula|lower\s+leg|tibfib|shin)\b", re.I)),
    ("ankle", re.compile(r"\b(?:ankle|malleol(?:us|ar)|calcaneus)\b", re.I)),
    ("foot", re.compile(r"\b(?:foot|feet|metatarsal|toe|toes|tarsal)\b", re.I)),
    ("cervical_spine", re.compile(r"\b(?:c-?spine|cervical\s+spine|cervical)\b", re.I)),
    ("thoracic_spine", re.compile(r"\b(?:t-?spine|thoracic\s+spine)\b", re.I)),
    ("lumbar_spine", re.compile(r"\b(?:l-?spine|lumbar\s+spine|lumbosacral)\b", re.I)),
    ("sacrum", re.compile(r"\b(?:sacrum|coccyx|sacral)\b", re.I)),
    ("spine", re.compile(r"\b(?:spine|vertebral|spinal)\b", re.I)),
    ("skull", re.compile(r"\b(?:skull|cranium|cranial|calvarium)\b", re.I)),
    ("facial_bones", re.compile(r"\b(?:facial|mandible|orbit|nasal\s+bone|sinus|zygoma)\b", re.I)),
]

VISION_CONFIDENCE_THRESHOLD = 0.70


def _infer_region_from_dicom_hints(hints: Dict[str, Optional[str]]) -> Tuple[Optional[AnatomicalRegion], List[str]]:
    """Inspect non-PHI DICOM anatomical tags without trusting ambiguous or conflicting headers."""
    text_sources = [
        hints.get("body_part_examined") or "",
        hints.get("study_description") or "",
        hints.get("series_description") or "",
    ]
    combined = " | ".join(t for t in text_sources if t)
    if not combined.strip():
        return None, []

    matches: List[AnatomicalRegion] = []
    for region, pattern in DICOM_REGION_PATTERNS:
        if pattern.search(combined):
            if region not in matches:
                matches.append(region)

    if len(matches) == 1:
        return matches[0], [matches[0]]
    if len(matches) > 1:
        # Handle chest+thoracic or wrist+hand overlap cautiously by returning candidates as uncertain
        return None, list(matches)
    return None, []


def _predict_with_vision_checkpoint(
    radiograph: SkeletalRadiograph,
    checkpoint_path: Path,
) -> Optional[Tuple[AnatomicalRegion, float, List[str]]]:
    """Run trained PyTorch image-based anatomy classifier if checkpoint exists on disk."""
    if not checkpoint_path.is_file():
        return None
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    classes: List[str] = list(ckpt["classes"])
    image_size = int(ckpt.get("image_size", 224))
    model = build_anatomy_model(num_classes=len(classes), pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    model.to(device)

    tensor = preprocess_for_imagenet_classifier(radiograph.original_rgb_u8, image_size=image_size).to(device)
    with torch.no_grad():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1).squeeze(0).cpu().numpy()

    order = probs.argsort()[::-1]
    top_idx = int(order[0])
    top_prob = float(probs[top_idx])
    top_candidates = [classes[int(i)] for i in order[:3]]
    return classes[top_idx], round(top_prob, 5), top_candidates  # type: ignore[return-value]


def classify_anatomy_bytes(
    data: bytes,
    filename: str,
    checkpoints_root: Optional[Path] = None,
) -> AnatomyClassificationResponse:
    """Identify anatomical region using DICOM hints + optional trained vision classifier."""
    start = time.perf_counter()
    settings = get_settings()
    base = Path(checkpoints_root or settings.model_cache_dir)
    if not base.is_absolute():
        base = (PROJECT_ROOT / base).resolve()
    ckpt_path = base / "anatomy_classifier" / "best_model.pt"

    radiograph = load_skeletal_radiograph(data=data, filename=filename, max_bytes=settings.max_xray_upload_bytes)
    dicom_region, dicom_candidates = _infer_region_from_dicom_hints(radiograph.dicom_hints)
    vision_out = _predict_with_vision_checkpoint(radiograph, ckpt_path)

    warnings: List[str] = []
    if not radiograph.quality.is_acceptable:
        warnings.extend(radiograph.quality.issues)

    # Case 1: Both DICOM and trained vision model available
    if dicom_region is not None and vision_out is not None:
        v_region, v_conf, v_cands = vision_out
        if v_region == dicom_region and v_conf >= VISION_CONFIDENCE_THRESHOLD:
            return AnatomyClassificationResponse(
                upload_id=str(uuid.uuid4()),
                detected_region=dicom_region,
                confidence=v_conf,
                classification_method="dicom_and_vision_consensus",
                requires_manual_selection=False,
                uncertainty_status="confident",
                candidate_regions=v_cands,
                dicom_hints=radiograph.dicom_hints,
                warnings=warnings,
                processing_time_ms=round((time.perf_counter() - start) * 1000.0, 2),
            )
        warnings.append(
            f"DICOM metadata ('{dicom_region}') and vision model ('{v_region}', conf={v_conf:.2f}) disagree; manual confirmation required."
        )
        return AnatomyClassificationResponse(
            upload_id=str(uuid.uuid4()),
            detected_region="uncertain",
            confidence=v_conf,
            classification_method="uncertain_manual_required",
            requires_manual_selection=True,
            uncertainty_status="uncertain_manual_selection_required",
            candidate_regions=list(dict.fromkeys([dicom_region, *v_cands])),
            dicom_hints=radiograph.dicom_hints,
            warnings=warnings,
            processing_time_ms=round((time.perf_counter() - start) * 1000.0, 2),
        )

    # Case 2: Trained vision model only (e.g. PNG/JPEG or DICOM missing body part tag)
    if vision_out is not None:
        v_region, v_conf, v_cands = vision_out
        if v_conf >= VISION_CONFIDENCE_THRESHOLD:
            return AnatomyClassificationResponse(
                upload_id=str(uuid.uuid4()),
                detected_region=v_region,
                confidence=v_conf,
                classification_method="vision_model",
                requires_manual_selection=False,
                uncertainty_status="confident",
                candidate_regions=v_cands,
                dicom_hints=radiograph.dicom_hints,
                warnings=warnings,
                processing_time_ms=round((time.perf_counter() - start) * 1000.0, 2),
            )
        warnings.append(
            f"Vision anatomy classifier confidence ({v_conf:.2f}) is below threshold ({VISION_CONFIDENCE_THRESHOLD:.2f}); please select region manually."
        )
        return AnatomyClassificationResponse(
            upload_id=str(uuid.uuid4()),
            detected_region="uncertain",
            confidence=v_conf,
            classification_method="uncertain_manual_required",
            requires_manual_selection=True,
            uncertainty_status="uncertain_manual_selection_required",
            candidate_regions=v_cands,
            dicom_hints=radiograph.dicom_hints,
            warnings=warnings,
            processing_time_ms=round((time.perf_counter() - start) * 1000.0, 2),
        )

    # Case 3: Reliable unambiguous DICOM metadata (no vision checkpoint trained yet)
    if dicom_region is not None:
        warnings.append(
            "Classification derived from DICOM metadata only (image-based anatomy checkpoint not yet trained); verify region before interpretation."
        )
        return AnatomyClassificationResponse(
            upload_id=str(uuid.uuid4()),
            detected_region=dicom_region,
            confidence=None,
            classification_method="dicom_metadata",
            requires_manual_selection=False,
            uncertainty_status="confident",
            candidate_regions=[dicom_region],
            dicom_hints=radiograph.dicom_hints,
            warnings=warnings,
            processing_time_ms=round((time.perf_counter() - start) * 1000.0, 2),
        )

    # Case 4: Uncertain — request manual selection rather than guessing
    if len(dicom_candidates) > 1:
        warnings.append(
            f"Ambiguous DICOM anatomical headers matched multiple regions: {', '.join(dicom_candidates)}."
        )
    else:
        warnings.append(
            "No reliable DICOM anatomy metadata found and image-based anatomy classifier checkpoint is not trained yet. Please select the anatomical region manually."
        )
    return AnatomyClassificationResponse(
        upload_id=str(uuid.uuid4()),
        detected_region="uncertain",
        confidence=None,
        classification_method="uncertain_manual_required",
        requires_manual_selection=True,
        uncertainty_status="uncertain_manual_selection_required",
        candidate_regions=dicom_candidates,
        dicom_hints=radiograph.dicom_hints,
        warnings=warnings,
        processing_time_ms=round((time.perf_counter() - start) * 1000.0, 2),
    )
