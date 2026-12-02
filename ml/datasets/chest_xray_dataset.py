"""Dataset loader and validator for authorized chest X-ray datasets (CheXpert, VinDr-CXR, MIMIC-CXR)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Literal, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
import torchvision.transforms as transforms
import torchxrayvision as xrv


DatasetKind = Literal["chexpert", "vindr_cxr", "mimic_cxr"]

CANONICAL_CHEXPERT_LABELS: List[str] = [
    "Atelectasis",
    "Cardiomegaly",
    "Consolidation",
    "Edema",
    "Effusion",
    "Enlarged Cardiomediastinum",
    "Fracture",
    "Lung Lesion",
    "Lung Opacity",
    "Pleural Other",
    "Pneumonia",
    "Pneumothorax",
    "Support Devices",
]


@dataclass
class DatasetValidationReport:
    """Summary of manifest integrity and patient/image checks."""

    total_rows: int
    valid_rows: int
    unique_patients: int
    missing_files: int
    invalid_label_rows: int
    non_frontal_filtered: int
    label_positive_counts: Dict[str, int]
    label_uncertain_counts: Dict[str, int]
    warnings: List[str]


def normalize_chexpert_manifest(
    csv_path: Path,
    images_root: Path,
    frontal_only: bool = True,
) -> pd.DataFrame:
    """Load CheXpert / CheXpert Plus CSV into a standardized manifest with patient_id and image_path."""
    if not csv_path.exists():
        raise FileNotFoundError(
            f"CheXpert manifest not found at {csv_path}. Obtain authorized access before training."
        )
    df = pd.read_csv(csv_path)
    if "Path" not in df.columns:
        raise ValueError("CheXpert CSV must contain a 'Path' column.")

    out = df.copy()
    if "Pleural Effusion" in out.columns and "Effusion" not in out.columns:
        out["Effusion"] = out["Pleural Effusion"]

    if "patient_id" not in out.columns:
        # Standard CheXpert path format: .../patient12345/study1/view1_frontal.jpg
        out["patient_id"] = out["Path"].astype(str).str.extract(r"(patient\d+)", expand=False).fillna(
            out["Path"].astype(str)
        )

    if frontal_only and "Frontal/Lateral" in out.columns:
        out = out[out["Frontal/Lateral"].astype(str).str.lower() == "frontal"].copy()

    out["image_path"] = out["Path"].astype(str).apply(lambda p: str((images_root / p).resolve()))
    return out.reset_index(drop=True)


def normalize_mimic_manifest(
    labels_csv: Path,
    metadata_csv: Path,
    images_root: Path,
    frontal_only: bool = True,
) -> pd.DataFrame:
    """Load authorized MIMIC-CXR CheXpert-labeled CSV merged with cxr-record-list/metadata."""
    if not labels_csv.exists() or not metadata_csv.exists():
        raise FileNotFoundError(
            "MIMIC-CXR CSV files not found. Authorized PhysioNet MIMIC-CXR access is required."
        )
    labels = pd.read_csv(labels_csv)
    meta = pd.read_csv(metadata_csv)
    merged = meta.merge(labels, on=["subject_id", "study_id"], how="inner")
    if "Pleural Effusion" in merged.columns and "Effusion" not in merged.columns:
        merged["Effusion"] = merged["Pleural Effusion"]
    if frontal_only and "ViewPosition" in merged.columns:
        merged = merged[merged["ViewPosition"].isin(["PA", "AP"])].copy()

    merged["patient_id"] = merged["subject_id"].astype(str)
    if "path" in merged.columns:
        merged["image_path"] = merged["path"].astype(str).apply(lambda p: str((images_root / p).resolve()))
    elif "dicom_id" in merged.columns:
        merged["image_path"] = merged.apply(
            lambda r: str(
                (
                    images_root
                    / f"p{str(r['subject_id'])[:2]}"
                    / f"p{r['subject_id']}"
                    / f"s{r['study_id']}"
                    / f"{r['dicom_id']}.jpg"
                ).resolve()
            ),
            axis=1,
        )
    else:
        raise ValueError("MIMIC-CXR metadata CSV must contain 'path' or 'dicom_id'.")
    return merged.reset_index(drop=True)


def normalize_vindr_manifest(csv_path: Path, images_root: Path) -> pd.DataFrame:
    """Load VinDr-CXR image-level labels CSV into standardized manifest."""
    if not csv_path.exists():
        raise FileNotFoundError(f"VinDr-CXR manifest not found at {csv_path}.")
    df = pd.read_csv(csv_path)
    if "image_id" not in df.columns:
        raise ValueError("VinDr-CXR CSV must contain 'image_id'.")
    out = df.copy()
    if "patient_id" not in out.columns:
        out["patient_id"] = out["image_id"].astype(str)
    out["image_path"] = out["image_id"].astype(str).apply(
        lambda iid: str((images_root / f"{iid}.png").resolve())
        if (images_root / f"{iid}.png").exists()
        else str((images_root / f"{iid}.dicom").resolve())
    )
    return out.reset_index(drop=True)


def validate_dataset_manifest(
    df: pd.DataFrame,
    label_columns: Sequence[str],
    verify_files_exist: bool = True,
) -> Tuple[pd.DataFrame, DatasetValidationReport]:
    """Validate required manifest columns, existing files, and multi-label values."""
    for req in ("patient_id", "image_path"):
        if req not in df.columns:
            raise ValueError(f"Manifest missing required column '{req}'.")
    missing_cols = [c for c in label_columns if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Manifest missing label columns: {missing_cols}")

    total_rows = len(df)
    warnings: List[str] = []
    valid_mask = pd.Series(True, index=df.index)

    missing_files = 0
    if verify_files_exist:
        exists_mask = df["image_path"].apply(lambda p: Path(str(p)).is_file())
        missing_files = int((~exists_mask).sum())
        valid_mask &= exists_mask
        if missing_files > 0:
            warnings.append(f"{missing_files} manifest rows reference missing image files.")

    # Coerce label values; allow {0, 1, -1} (and NaN treated as missing -1)
    cleaned = df.copy()
    invalid_label_rows = 0
    for col in label_columns:
        cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce").fillna(-1.0)
        bad = ~cleaned[col].isin([-1.0, 0.0, 1.0])
        if bad.any():
            invalid_label_rows += int(bad.sum())
            valid_mask &= ~bad

    if invalid_label_rows > 0:
        warnings.append(f"{invalid_label_rows} label entries outside {{-1, 0, 1}} were filtered.")

    filtered = cleaned[valid_mask].reset_index(drop=True)
    pos_counts = {col: int((filtered[col] == 1.0).sum()) for col in label_columns}
    unc_counts = {col: int((filtered[col] == -1.0).sum()) for col in label_columns}

    report = DatasetValidationReport(
        total_rows=total_rows,
        valid_rows=len(filtered),
        unique_patients=int(filtered["patient_id"].nunique()),
        missing_files=missing_files,
        invalid_label_rows=invalid_label_rows,
        non_frontal_filtered=0,
        label_positive_counts=pos_counts,
        label_uncertain_counts=unc_counts,
        warnings=warnings,
    )
    return filtered, report


class ChestXRayManifestDataset(Dataset):
    """PyTorch Dataset reading chest radiographs using TorchXRayVision preprocessing."""

    def __init__(
        self,
        df: pd.DataFrame,
        label_columns: Sequence[str],
        transform: Optional[transforms.Compose] = None,
        uncertain_policy: Literal["ignore", "zeros", "ones"] = "ignore",
    ) -> None:
        self.df = df.reset_index(drop=True)
        self.label_columns = list(label_columns)
        self.uncertain_policy = uncertain_policy
        self.transform = transform or transforms.Compose(
            [
                xrv.datasets.XRayCenterCrop(),
                xrv.datasets.XRayResizer(224),
            ]
        )

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        row = self.df.iloc[idx]
        img_path = Path(str(row["image_path"]))
        with Image.open(img_path) as img:
            gray = np.asarray(img.convert("L"), dtype=np.float32)

        norm = xrv.datasets.normalize(gray, maxval=255.0, reshape=True)
        transformed = self.transform(norm)
        image_tensor = torch.from_numpy(transformed).to(torch.float32)

        raw_targets = np.array([float(row[c]) for c in self.label_columns], dtype=np.float32)
        if self.uncertain_policy == "ignore":
            mask = (raw_targets >= 0.0).astype(np.float32)
            targets = np.where(raw_targets >= 0.0, raw_targets, 0.0).astype(np.float32)
        elif self.uncertain_policy == "zeros":
            mask = np.ones_like(raw_targets, dtype=np.float32)
            targets = np.where(raw_targets == 1.0, 1.0, 0.0).astype(np.float32)
        else:
            mask = np.ones_like(raw_targets, dtype=np.float32)
            targets = np.where(raw_targets == 0.0, 0.0, 1.0).astype(np.float32)

        return image_tensor, torch.from_numpy(targets), torch.from_numpy(mask)
