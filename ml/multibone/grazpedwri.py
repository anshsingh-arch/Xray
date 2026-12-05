"""Phase 4: GRAZPEDWRI-DX separate pediatric wrist trauma dataset loader and detector module.

Pediatric wrist radiographs exhibit open growth plates (physes) and distinct fracture patterns
and MUST remain isolated from adult wrist models.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd

from ml.multibone.fracatlas import build_fracture_detector
from ml.preprocessing.splits_and_transforms import PatientSplitResult, patient_level_split


GRAZPEDWRI_CLASSES: List[str] = [
    "background",
    "boneanomaly",
    "bonelesion",
    "foreignbody",
    "fracture",
    "metal",
    "periostealreaction",
    "pronatorsign",
    "softtissue",
    "text",
]


def load_grazpedwri_manifest(dataset_csv: Path, images_dir: Path) -> pd.DataFrame:
    """Load official GRAZPEDWRI-DX dataset.csv preserving patient_id and age metadata."""
    if not dataset_csv.exists():
        raise FileNotFoundError(
            f"GRAZPEDWRI-DX dataset.csv not found at {dataset_csv}. "
            "Download from Figshare (DOI: 10.6084/m9.figshare.14825193) with user approval."
        )
    df = pd.read_csv(dataset_csv)
    required = {"filestem", "patient_id"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"GRAZPEDWRI-DX CSV missing required columns: {sorted(missing)}")

    out = df.copy()
    out["patient_id"] = out["patient_id"].astype(str)
    out["image_path"] = out["filestem"].astype(str).apply(
        lambda stem: str((images_dir / f"{stem}.png").resolve())
    )
    return out.reset_index(drop=True)


def split_grazpedwri_patient_level(
    manifest_df: pd.DataFrame,
    val_fraction: float = 0.15,
    test_fraction: float = 0.15,
    random_state: int = 42,
) -> PatientSplitResult:
    """Enforce zero pediatric patient overlap across train, val, and test splits."""
    return patient_level_split(
        manifest_df,
        val_fraction=val_fraction,
        test_fraction=test_fraction,
        random_state=random_state,
    )


def build_pediatric_wrist_detector(pretrained: bool = True):
    """Build dedicated multi-class Faster R-CNN for GRAZPEDWRI-DX pediatric wrist trauma."""
    return build_fracture_detector(num_classes=len(GRAZPEDWRI_CLASSES), pretrained=pretrained)


def pediatric_wrist_model_spec() -> Dict[str, object]:
    """Return structured metadata for the isolated pediatric wrist model."""
    return {
        "model_id": "grazpedwri_pediatric_wrist",
        "dataset": "GRAZPEDWRI-DX (CC BY 4.0, DOI: 10.1038/s41597-022-01328-3)",
        "patient_population": "Pediatric only (isolated from adult models)",
        "classes": GRAZPEDWRI_CLASSES[1:],
        "default_checkpoint": "ml/checkpoints/grazpedwri/best_model.pt",
    }
