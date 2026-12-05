"""Central Model Registry for MultiBone AI.

Accurately tracks active pretrained models vs models awaiting trained checkpoints
or authorized datasets. Never claims a region is validated unless a checkpoint exists.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from backend.app.core.config import PROJECT_ROOT, get_settings
from backend.app.schemas.multibone import ModelAvailabilityStatus, ModelRegistryEntry


def _load_eval_json(ckpt_path: Path) -> Optional[Dict[str, Any]]:
    eval_path = ckpt_path.parent / "evaluation_report.json"
    if eval_path.is_file():
        try:
            return json.loads(eval_path.read_text(encoding="utf-8"))
        except Exception:
            return None
    return None


def get_model_registry(checkpoints_root: Optional[Path] = None) -> List[ModelRegistryEntry]:
    """Build live model registry inspecting actual checkpoints on disk."""
    settings = get_settings()
    base = Path(checkpoints_root or settings.model_cache_dir)
    if not base.is_absolute():
        base = (PROJECT_ROOT / base).resolve()

    chest_ckpt = (
        base
        / "nih-pc-chex-mimic_ch-google-openi-kaggle-densenet121-d121-tw-lr001-rot45-tr15-sc15-seed0-best.pt"
    )
    chest_present = chest_ckpt.is_file()

    mura_ckpt = base / "mura" / "best_model.pt"
    mura_present = mura_ckpt.is_file()

    fracatlas_ckpt = base / "fracatlas" / "best_model.pt"
    fracatlas_present = fracatlas_ckpt.is_file()

    graz_ckpt = base / "grazpedwri" / "best_model.pt"
    graz_present = graz_ckpt.is_file()

    anatomy_ckpt = base / "anatomy_classifier" / "best_model.pt"
    anatomy_present = anatomy_ckpt.is_file()

    lower_ckpt = base / "lower_extremity" / "best_model.pt"
    lower_present = lower_ckpt.is_file()

    spine_ckpt = base / "spine" / "best_model.pt"
    spine_present = spine_ckpt.is_file()

    def _status(present: bool, default_missing: ModelAvailabilityStatus) -> ModelAvailabilityStatus:
        return "active_trained" if present else default_missing

    return [
        ModelRegistryEntry(
            model_id="torchxrayvision_densenet121_chest",
            model_name="TorchXRayVision DenseNet121 (densenet121-res224-all)",
            model_version="1.5.7-densenet121-res224-all",
            architecture="DenseNet-121 (1-channel 224x224)",
            training_dataset="Pooled NIH, PadChest, CheXpert, MIMIC-CXR, Google, OpenI, RSNA",
            supported_anatomy=["chest"],
            supported_task="Adult frontal chest radiograph (PA/AP) multi-label abnormality scoring",
            patient_population="adult",
            supported_input_formats=["DICOM", "PNG", "JPEG"],
            preprocessing_requirements="MONOCHROME1 inversion, XRV normalize [-1024, 1024], XRayCenterCrop, XRayResizer(224)",
            checkpoint_location=str(chest_ckpt),
            checkpoint_present=chest_present,
            status="active_pretrained" if chest_present else "awaiting_training_checkpoint",
            output_labels=[
                "Atelectasis",
                "Consolidation",
                "Infiltration",
                "Pneumothorax",
                "Edema",
                "Emphysema",
                "Fibrosis",
                "Effusion",
                "Pneumonia",
                "Pleural_Thickening",
                "Cardiomegaly",
                "Nodule",
                "Mass",
                "Hernia",
                "Lung Lesion",
                "Fracture",
                "Lung Opacity",
                "Enlarged Cardiomediastinum",
            ],
            evaluation_results={
                "local_clinical_validation": "Not yet run on local clinical dataset",
                "upstream_reference": "Cohen et al., TorchXRayVision (arXiv:2002.02497)",
                "calibration": "Uncalibrated op_norm scores centered at 0.50",
            },
            license_info="Apache-2.0 (TorchXRayVision library); upstream dataset licenses apply",
            limitations=[
                "Adult frontal PA/AP chest X-rays only.",
                "Scores are uncalibrated op_norm outputs, not clinical probabilities.",
            ],
        ),
        ModelRegistryEntry(
            model_id="multibone_anatomy_classifier",
            model_name="MultiBone Anatomical Region Classifier",
            model_version="0.1.0",
            architecture="DenseNet-121 multi-class + DICOM metadata fusion",
            training_dataset="Combined labeled multi-region radiograph manifest (MURA + Chest + FracAtlas + LERA/Spine)",
            supported_anatomy=[
                "chest",
                "shoulder",
                "humerus",
                "elbow",
                "forearm",
                "wrist",
                "hand",
                "finger",
                "hip",
                "femur",
                "knee",
                "leg",
                "ankle",
                "foot",
                "spine",
                "skull",
            ],
            supported_task="Anatomical region identification and uncertainty gating",
            patient_population="general_research",
            supported_input_formats=["DICOM", "PNG", "JPEG"],
            preprocessing_requirements="RGB 224x224 ImageNet normalization + DICOM BodyPartExamined/StudyDescription inspection",
            checkpoint_location=str(anatomy_ckpt),
            checkpoint_present=anatomy_present,
            status=_status(anatomy_present, "awaiting_training_checkpoint"),
            output_labels=[
                "chest",
                "shoulder",
                "humerus",
                "elbow",
                "forearm",
                "wrist",
                "hand",
                "finger",
                "hip",
                "femur",
                "knee",
                "leg",
                "ankle",
                "foot",
                "spine",
                "skull",
                "uncertain",
            ],
            evaluation_results=_load_eval_json(anatomy_ckpt),
            license_info="Project research code (Apache-2.0); depends on training dataset licenses",
            limitations=[
                "Without a trained image checkpoint, relies only on reliable DICOM metadata and requests manual region selection for PNG/JPEG.",
            ],
        ),
        ModelRegistryEntry(
            model_id="mura_upper_extremity_abnormality",
            model_name="Model A — MURA Upper-Extremity Abnormality Classifier",
            model_version="0.1.0",
            architecture="DenseNet-121 / EfficientNet-B0 binary study classifier",
            training_dataset="MURA (Stanford AIMI — ~40,561 images / ~14,863 studies)",
            supported_anatomy=[
                "shoulder",
                "humerus",
                "elbow",
                "forearm",
                "wrist",
                "hand",
                "finger",
            ],
            supported_task="Upper-extremity normal vs abnormal study classification (NOT fracture-specific)",
            patient_population="adult",
            supported_input_formats=["DICOM", "PNG", "JPEG"],
            preprocessing_requirements="RGB 320x320 ImageNet normalization (separate from chest XRV preprocessing)",
            checkpoint_location=str(mura_ckpt),
            checkpoint_present=mura_present,
            status=_status(mura_present, "awaiting_training_checkpoint"),
            output_labels=["normal", "abnormal"],
            evaluation_results=_load_eval_json(mura_ckpt),
            license_info="Stanford AIMI Research Use Agreement (non-commercial research only)",
            limitations=[
                "MURA labels studies as normal vs abnormal only; abnormal does NOT universally mean fracture.",
                "Awaiting user-approved MURA download and GPU training to populate checkpoint.",
            ],
        ),
        ModelRegistryEntry(
            model_id="fracatlas_fracture_detector",
            model_name="Model B — FracAtlas Fracture Detection & Localization",
            model_version="0.1.0",
            architecture="Faster R-CNN ResNet50-FPN-v2",
            training_dataset="FracAtlas (4,083 images, 717 fractured / 922 fracture boxes, CC BY 4.0)",
            supported_anatomy=["hand", "wrist", "leg", "hip", "shoulder"],
            supported_task="Suspected fracture bounding-box detection & localization",
            patient_population="general_research",
            supported_input_formats=["DICOM", "PNG", "JPEG"],
            preprocessing_requirements="Native-aspect RGB [0, 1] tensor for Faster R-CNN",
            checkpoint_location=str(fracatlas_ckpt),
            checkpoint_present=fracatlas_present,
            status=_status(fracatlas_present, "awaiting_training_checkpoint"),
            output_labels=["suspected_fracture"],
            evaluation_results=_load_eval_json(fracatlas_ckpt),
            license_info="CC BY 4.0 (FracAtlas dataset)",
            limitations=[
                "FracAtlas strips patient IDs; apply perceptual deduplication before clinical claims.",
                "Awaiting user-approved FracAtlas download and training to populate checkpoint.",
            ],
        ),
        ModelRegistryEntry(
            model_id="grazpedwri_pediatric_wrist",
            model_name="Model C — GRAZPEDWRI-DX Pediatric Wrist Trauma Detector",
            model_version="0.1.0",
            architecture="Faster R-CNN ResNet50-FPN-v2 (9 pediatric wrist classes)",
            training_dataset="GRAZPEDWRI-DX (20,327 images / 6,091 pediatric patients, CC BY 4.0)",
            supported_anatomy=["wrist"],
            supported_task="Pediatric wrist trauma detection & localization (isolated from adult wrist)",
            patient_population="pediatric",
            supported_input_formats=["DICOM", "PNG", "JPEG"],
            preprocessing_requirements="Native-aspect RGB [0, 1] tensor; strict pediatric routing only",
            checkpoint_location=str(graz_ckpt),
            checkpoint_present=graz_present,
            status=_status(graz_present, "awaiting_training_checkpoint"),
            output_labels=[
                "boneanomaly",
                "bonelesion",
                "foreignbody",
                "fracture",
                "metal",
                "periostealreaction",
                "pronatorsign",
                "softtissue",
                "text",
            ],
            evaluation_results=_load_eval_json(graz_ckpt),
            license_info="CC BY 4.0 (DOI: 10.1038/s41597-022-01328-3)",
            limitations=[
                "Strictly for pediatric wrist radiographs; never merge with adult wrist models.",
                "Awaiting user-approved GRAZPEDWRI-DX download (~10-12 GB) and GPU training.",
            ],
        ),
        ModelRegistryEntry(
            model_id="lower_extremity_research",
            model_name="Model D — Lower-Extremity Research Module (Hip, Knee, Ankle, Foot)",
            model_version="0.1.0-research",
            architecture="Planned DenseNet121 / EfficientNet per region",
            training_dataset="LERA (Stanford AIMI, 182 patients) & OAI (Knee KL grading)",
            supported_anatomy=["hip", "femur", "knee", "leg", "ankle", "foot"],
            supported_task="Lower-extremity abnormality & knee osteoarthritis research",
            patient_population="adult",
            supported_input_formats=["DICOM", "PNG", "JPEG"],
            preprocessing_requirements="Task-specific RGB normalization",
            checkpoint_location=str(lower_ckpt),
            checkpoint_present=lower_present,
            status=_status(lower_present, "research_not_trained"),
            output_labels=[],
            evaluation_results=_load_eval_json(lower_ckpt),
            license_info="Stanford Research Use Agreement (LERA) / NIH NDA DUA (OAI)",
            limitations=[
                "Not ready for inference: awaiting authorized dataset download, training, and independent validation.",
            ],
        ),
        ModelRegistryEntry(
            model_id="vindr_spine_research",
            model_name="Model E1 — Spine Radiograph Research Module",
            model_version="0.1.0-research",
            architecture="Planned Faster R-CNN / multi-label spine detector",
            training_dataset="VinDr-SpineXR (PhysioNet, 10,466 DICOMs / 5,000 studies)",
            supported_anatomy=["spine", "cervical_spine", "thoracic_spine", "lumbar_spine", "sacrum"],
            supported_task="Spinal lesion detection and localization",
            patient_population="adult",
            supported_input_formats=["DICOM", "PNG", "JPEG"],
            preprocessing_requirements="DICOM bone-window normalization",
            checkpoint_location=str(spine_ckpt),
            checkpoint_present=spine_present,
            status=_status(spine_present, "research_not_trained"),
            output_labels=[],
            evaluation_results=_load_eval_json(spine_ckpt),
            license_info="PhysioNet Restricted Health Data License 1.5.0 (non-commercial DUA)",
            limitations=[
                "Not ready for inference: awaiting PhysioNet DUA approval, dataset download, and training.",
            ],
        ),
        ModelRegistryEntry(
            model_id="skull_facial_research",
            model_name="Model E2 — Skull & Facial Bones Research Module",
            model_version="0.1.0-research",
            architecture="Unassigned (awaiting validated dataset)",
            training_dataset="None standardized (head CT is clinical standard for skull trauma)",
            supported_anatomy=["skull", "facial_bones"],
            supported_task="Unsupported — no radiologist-validated plain skull X-ray benchmark",
            patient_population="general_research",
            supported_input_formats=["DICOM", "PNG", "JPEG"],
            preprocessing_requirements="Not defined",
            checkpoint_location="none",
            checkpoint_present=False,
            status="unsupported_no_validated_dataset",
            output_labels=[],
            evaluation_results=None,
            license_info="N/A",
            limitations=[
                "Skull & facial plain radiographs are not supported; do not route to unrelated models.",
            ],
        ),
    ]
