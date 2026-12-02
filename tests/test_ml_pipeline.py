"""Tests for dataset validation, patient-level splitting, and evaluation metrics."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ml.datasets.chest_xray_dataset import validate_dataset_manifest
from ml.evaluation.metrics import evaluate_multilabel_predictions
from ml.preprocessing.splits_and_transforms import compute_pos_weights, patient_level_split


def test_patient_level_split_zero_leakage() -> None:
    rows = []
    for p in range(20):
        for study in range(3):
            rows.append(
                {
                    "patient_id": f"patient_{p:03d}",
                    "image_path": f"/nonexistent/p{p}_s{study}.png",
                    "Cardiomegaly": float(p % 2),
                    "Effusion": float((p + study) % 2 if study != 2 else -1),
                }
            )
    df = pd.DataFrame(rows)
    clean, report = validate_dataset_manifest(
        df, ["Cardiomegaly", "Effusion"], verify_files_exist=False
    )
    assert report.unique_patients == 20
    assert report.valid_rows == 60

    splits = patient_level_split(clean, val_fraction=0.2, test_fraction=0.2, random_state=7)
    assert set(splits.train_df["patient_id"]).isdisjoint(set(splits.val_df["patient_id"]))
    assert set(splits.train_df["patient_id"]).isdisjoint(set(splits.test_df["patient_id"]))
    assert set(splits.val_df["patient_id"]).isdisjoint(set(splits.test_df["patient_id"]))

    weights = compute_pos_weights(splits.train_df, ["Cardiomegaly", "Effusion"])
    assert weights.shape == (2,)
    assert (weights > 0).all()


def test_multilabel_evaluation_metrics_and_calibration() -> None:
    y_true = np.array(
        [
            [1, 0],
            [1, 0],
            [0, 1],
            [0, 1],
            [1, 1],
            [0, 0],
        ],
        dtype=np.float32,
    )
    y_prob = np.array(
        [
            [0.9, 0.1],
            [0.8, 0.2],
            [0.2, 0.85],
            [0.1, 0.9],
            [0.7, 0.75],
            [0.15, 0.2],
        ],
        dtype=np.float32,
    )
    summary = evaluate_multilabel_predictions(y_true, y_prob, ["Cardiomegaly", "Effusion"])
    assert summary.macro_auroc == 1.0
    assert summary.macro_auprc == 1.0
    assert summary.macro_f1 == 1.0
    assert summary.macro_brier is not None and summary.macro_brier < 0.05
    assert summary.macro_ece is not None and summary.macro_ece < 0.25
    assert summary.per_label["Cardiomegaly"].specificity == 1.0
    assert summary.per_label["Cardiomegaly"].sensitivity == 1.0
