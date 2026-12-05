"""Phases 6 & 7: Research dataset loaders and specifications for lower-extremity, spine, and skull models.

These modules remain in research status until authorized datasets are obtained, trained,
and independently validated. Never claim clinical readiness prior to validation.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import pandas as pd


LERA_REGIONS: List[str] = ["hip", "knee", "ankle", "foot"]

VINDR_SPINEXR_FINDINGS: List[str] = [
    "Disc space narrowing",
    "Foraminal stenosis",
    "Osteophytes",
    "Spondylolysthesis",
    "Surgical implant",
    "Vertebral collapse",
    "Other lesions",
]


def load_lera_manifest(labels_csv: Path, images_root: Path) -> pd.DataFrame:
    """Load Stanford LERA lower-extremity manifest (requires Stanford Research Use Agreement)."""
    if not labels_csv.exists():
        raise FileNotFoundError(
            f"LERA manifest not found at {labels_csv}. Obtain Stanford AIMI authorization first."
        )
    df = pd.read_csv(labels_csv)
    required = {"patient_id", "region", "label", "rel_path"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"LERA manifest missing columns: {sorted(missing)}")
    out = df.copy()
    out["image_path"] = out["rel_path"].astype(str).apply(lambda p: str((images_root / p).resolve()))
    return out.reset_index(drop=True)


def load_vindr_spinexr_manifest(annotations_csv: Path, images_root: Path) -> pd.DataFrame:
    """Load PhysioNet VinDr-SpineXR annotations (requires PhysioNet Restricted Health Data License)."""
    if not annotations_csv.exists():
        raise FileNotFoundError(
            f"VinDr-SpineXR annotations not found at {annotations_csv}. "
            "Authorized PhysioNet DUA is required before downloading."
        )
    df = pd.read_csv(annotations_csv)
    if "image_id" not in df.columns or "study_id" not in df.columns:
        raise ValueError("VinDr-SpineXR CSV must include 'image_id' and 'study_id'.")
    out = df.copy()
    out["patient_id"] = out["study_id"].astype(str)
    out["image_path"] = out["image_id"].astype(str).apply(
        lambda iid: str((images_root / f"{iid}.dicom").resolve())
    )
    return out.reset_index(drop=True)


def get_research_module_specs() -> Dict[str, Dict[str, object]]:
    """Return honest research readiness specifications for Phases 6 & 7."""
    return {
        "lower_extremity_lera": {
            "regions": LERA_REGIONS,
            "dataset": "LERA (Stanford AIMI, 182 patients, ~1,299-2,000 images)",
            "status": "research_not_trained",
            "blocker": "Awaiting Stanford AIMI DUA & user-approved dataset download + training.",
        },
        "knee_oai_kl": {
            "regions": ["knee"],
            "dataset": "Osteoarthritis Initiative (OAI) / KL grading subset",
            "status": "research_not_trained",
            "blocker": "Awaiting NIH NDA DUA or user-approved CC-BY derived subset download + training.",
        },
        "spine_vindr_spinexr": {
            "regions": ["cervical_spine", "thoracic_spine", "lumbar_spine", "spine"],
            "dataset": "VinDr-SpineXR (PhysioNet, 10,466 DICOMs / 5,000 studies)",
            "status": "research_not_trained",
            "blocker": "Awaiting PhysioNet DUA & user-approved dataset download + training.",
        },
        "skull_facial": {
            "regions": ["skull", "facial_bones"],
            "dataset": "None standardized (CT is clinical standard for cranial trauma)",
            "status": "unsupported_no_validated_dataset",
            "blocker": "No large radiologist-validated public plain skull X-ray fracture benchmark available.",
        },
    }
