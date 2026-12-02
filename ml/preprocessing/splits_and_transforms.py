"""Patient-level dataset splitting, class imbalance weights, and TorchXRayVision transforms."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torchvision.transforms as transforms
import torchxrayvision as xrv
from sklearn.model_selection import GroupShuffleSplit


@dataclass
class PatientSplitResult:
    """DataFrames and integrity assertions for patient-disjoint splits."""

    train_df: pd.DataFrame
    val_df: pd.DataFrame
    test_df: pd.DataFrame


def patient_level_split(
    df: pd.DataFrame,
    val_fraction: float = 0.15,
    test_fraction: float = 0.15,
    random_state: int = 42,
) -> PatientSplitResult:
    """Split manifest strictly by patient_id so no patient appears across train/val/test."""
    if "patient_id" not in df.columns:
        raise ValueError("DataFrame must include 'patient_id' for patient-level splitting.")
    if val_fraction + test_fraction >= 0.9 or val_fraction <= 0 or test_fraction <= 0:
        raise ValueError("val_fraction and test_fraction must be positive and sum to < 0.9.")
    if df["patient_id"].nunique() < 3:
        raise ValueError("At least 3 unique patients are required for train/val/test splitting.")

    gss_test = GroupShuffleSplit(n_splits=1, test_size=test_fraction, random_state=random_state)
    train_val_idx, test_idx = next(gss_test.split(df, groups=df["patient_id"]))
    train_val_df = df.iloc[train_val_idx].reset_index(drop=True)
    test_df = df.iloc[test_idx].reset_index(drop=True)

    adjusted_val = val_fraction / (1.0 - test_fraction)
    gss_val = GroupShuffleSplit(n_splits=1, test_size=adjusted_val, random_state=random_state + 1)
    train_idx, val_idx = next(gss_val.split(train_val_df, groups=train_val_df["patient_id"]))
    train_df = train_val_df.iloc[train_idx].reset_index(drop=True)
    val_df = train_val_df.iloc[val_idx].reset_index(drop=True)

    # Enforce strict zero patient overlap invariant
    train_p = set(train_df["patient_id"])
    val_p = set(val_df["patient_id"])
    test_p = set(test_df["patient_id"])
    assert train_p.isdisjoint(val_p), "Patient leakage detected between train and val splits."
    assert train_p.isdisjoint(test_p), "Patient leakage detected between train and test splits."
    assert val_p.isdisjoint(test_p), "Patient leakage detected between val and test splits."

    return PatientSplitResult(train_df=train_df, val_df=val_df, test_df=test_df)


def compute_pos_weights(
    df: pd.DataFrame,
    label_columns: Sequence[str],
    max_weight: float = 20.0,
) -> torch.Tensor:
    """Compute per-class positive weights (neg_count / pos_count) ignoring uncertain (-1) entries."""
    weights = []
    for col in label_columns:
        vals = df[col].to_numpy(dtype=np.float32)
        pos = float(np.sum(vals == 1.0))
        neg = float(np.sum(vals == 0.0))
        if pos <= 0.0 or neg <= 0.0:
            weights.append(1.0)
        else:
            weights.append(float(min(neg / pos, max_weight)))
    return torch.tensor(weights, dtype=torch.float32)


def build_xrv_transforms(image_size: int = 224) -> Dict[str, transforms.Compose]:
    """Return TorchXRayVision-compatible center-crop and resize pipelines."""
    eval_tf = transforms.Compose(
        [
            xrv.datasets.XRayCenterCrop(),
            xrv.datasets.XRayResizer(image_size),
        ]
    )
    train_tf = transforms.Compose(
        [
            xrv.datasets.XRayCenterCrop(),
            xrv.datasets.XRayResizer(image_size),
        ]
    )
    return {"train": train_tf, "eval": eval_tf}
