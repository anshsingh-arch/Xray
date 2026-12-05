"""Phase 2: MURA upper-extremity abnormality dataset loader, trainer, and study-level evaluator.

Important: MURA labels studies as binary normal (0) vs abnormal (1). Abnormal does NOT
universally mean fracture; never interpret MURA abnormality output as a fracture diagnosis.
"""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Literal, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader, Dataset
import torchvision.models as tv_models
import torchvision.transforms as T

from ml.evaluation.metrics import expected_calibration_error
from ml.preprocessing.splits_and_transforms import patient_level_split


MURA_BODY_PARTS = (
    "XR_ELBOW",
    "XR_FINGER",
    "XR_FOREARM",
    "XR_HAND",
    "XR_HUMERUS",
    "XR_SHOULDER",
    "XR_WRIST",
)

MURA_REGION_MAP: Dict[str, str] = {
    "XR_ELBOW": "elbow",
    "XR_FINGER": "finger",
    "XR_FOREARM": "forearm",
    "XR_HAND": "hand",
    "XR_HUMERUS": "humerus",
    "XR_SHOULDER": "shoulder",
    "XR_WRIST": "wrist",
}

_MURA_PATH_RE = re.compile(
    r"(XR_[A-Z]+)/(patient\d+)/(study\d+_(positive|negative))",
    re.IGNORECASE,
)


@dataclass
class MuraRegionMetrics:
    region: str
    studies: int
    auroc: Optional[float]
    auprc: Optional[float]
    sensitivity: Optional[float]
    specificity: Optional[float]
    precision: Optional[float]
    f1: Optional[float]
    cohen_kappa: Optional[float]
    brier_score: Optional[float]
    ece: Optional[float]
    confusion_matrix: List[List[int]]


def parse_mura_image_paths_csv(csv_path: Path, dataset_root: Path) -> pd.DataFrame:
    """Parse official MURA train_image_paths.csv / valid_image_paths.csv into a study manifest."""
    if not csv_path.exists():
        raise FileNotFoundError(
            f"MURA CSV not found at {csv_path}. Request access via Stanford AIMI before training."
        )
    raw = pd.read_csv(csv_path, header=None, names=["rel_path"])
    rows: List[Dict[str, object]] = []
    for rel in raw["rel_path"].astype(str):
        norm_rel = rel.replace("\\", "/").strip()
        match = _MURA_PATH_RE.search(norm_rel)
        if not match:
            continue
        xr_part = match.group(1).upper()
        patient_id = match.group(2)
        study_dir = match.group(3)
        polarity = match.group(4).lower()
        label = 1 if polarity == "positive" else 0
        region = MURA_REGION_MAP.get(xr_part, "unknown")
        rows.append(
            {
                "rel_path": norm_rel,
                "image_path": str((dataset_root / norm_rel).resolve()),
                "patient_id": patient_id,
                "study_id": f"{xr_part}/{patient_id}/{study_dir}",
                "region": region,
                "label": label,
            }
        )
    if not rows:
        raise ValueError(f"No valid MURA study paths parsed from {csv_path}.")
    return pd.DataFrame(rows)


def build_mura_transforms(image_size: int = 320, is_train: bool = False) -> T.Compose:
    """Task-specific skeletal preprocessing (ImageNet stats, NOT chest XRV [-1024, 1024])."""
    ops: List[object] = [T.Resize((image_size, image_size))]
    if is_train:
        ops.extend(
            [
                T.RandomHorizontalFlip(p=0.5),
                T.RandomRotation(degrees=15),
            ]
        )
    ops.extend(
        [
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    return T.Compose(ops)


class MuraDataset(Dataset):
    """PyTorch Dataset for MURA upper-extremity radiographs."""

    def __init__(self, df: pd.DataFrame, transform: Optional[T.Compose] = None) -> None:
        self.df = df.reset_index(drop=True)
        self.transform = transform or build_mura_transforms(320, is_train=False)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, str, str]:
        row = self.df.iloc[idx]
        with Image.open(row["image_path"]) as img:
            rgb = img.convert("RGB")
        tensor = self.transform(rgb)
        label = torch.tensor(float(row["label"]), dtype=torch.float32)
        return tensor, label, str(row["study_id"]), str(row["region"])


def build_mura_model(
    backbone: Literal["densenet121", "efficientnet_b0"] = "densenet121",
    pretrained: bool = True,
) -> nn.Module:
    """Create binary normal-vs-abnormal upper-extremity classifier."""
    if backbone == "densenet121":
        weights = tv_models.DenseNet121_Weights.DEFAULT if pretrained else None
        model = tv_models.densenet121(weights=weights)
        model.classifier = nn.Linear(model.classifier.in_features, 1)
        return model
    if backbone == "efficientnet_b0":
        weights = tv_models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        model = tv_models.efficientnet_b0(weights=weights)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, 1)
        return model
    raise ValueError(f"Unsupported MURA backbone: {backbone}")


def evaluate_mura_study_predictions(
    study_ids: Sequence[str],
    regions: Sequence[str],
    y_true_views: np.ndarray,
    y_prob_views: np.ndarray,
    threshold: float = 0.5,
) -> Dict[str, object]:
    """Aggregate view-level probabilities to study-level (mean per study) and compute metrics."""
    df = pd.DataFrame(
        {
            "study_id": list(study_ids),
            "region": list(regions),
            "y_true": y_true_views.astype(int),
            "y_prob": y_prob_views.astype(float),
        }
    )
    grouped = (
        df.groupby(["study_id", "region"], as_index=False)
        .agg({"y_true": "first", "y_prob": "mean"})
    )

    def _compute(sub: pd.DataFrame, region_name: str) -> MuraRegionMetrics:
        yt = sub["y_true"].to_numpy(dtype=int)
        yp = sub["y_prob"].to_numpy(dtype=float)
        pred = (yp >= threshold).astype(int)
        cm = confusion_matrix(yt, pred, labels=[0, 1])
        tn, fp, fn, tp = cm.ravel()
        has_both = len(np.unique(yt)) == 2
        return MuraRegionMetrics(
            region=region_name,
            studies=len(sub),
            auroc=round(float(roc_auc_score(yt, yp)), 5) if has_both else None,
            auprc=round(float(average_precision_score(yt, yp)), 5) if has_both else None,
            sensitivity=round(float(recall_score(yt, pred, zero_division=0)), 5),
            specificity=round(float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0, 5),
            precision=round(float(precision_score(yt, pred, zero_division=0)), 5),
            f1=round(float(f1_score(yt, pred, zero_division=0)), 5),
            cohen_kappa=round(float(cohen_kappa_score(yt, pred)), 5) if has_both else None,
            brier_score=round(float(brier_score_loss(yt, yp)), 5),
            ece=round(float(expected_calibration_error(yt.astype(float), yp)), 5),
            confusion_matrix=cm.tolist(),
        )

    overall = _compute(grouped, "all_upper_extremities")
    per_region = {
        reg: asdict(_compute(sub, str(reg)))
        for reg, sub in grouped.groupby("region")
    }
    return {
        "overall": asdict(overall),
        "per_region": per_region,
        "threshold": threshold,
        "aggregation": "study_level_mean_across_views",
    }


def train_mura(
    train_csv: Path,
    dataset_root: Path,
    output_dir: Path,
    backbone: Literal["densenet121", "efficientnet_b0"] = "densenet121",
    epochs: int = 5,
    batch_size: int = 16,
    lr: float = 1e-4,
    seed: int = 42,
) -> Dict[str, object]:
    """Train MURA upper-extremity model with strict patient-level splitting."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    manifest = parse_mura_image_paths_csv(train_csv, dataset_root)
    splits = patient_level_split(manifest, val_fraction=0.15, test_fraction=0.15, random_state=seed)

    train_ds = MuraDataset(splits.train_df, transform=build_mura_transforms(320, is_train=True))
    val_ds = MuraDataset(splits.val_df, transform=build_mura_transforms(320, is_train=False))
    test_ds = MuraDataset(splits.test_df, transform=build_mura_transforms(320, is_train=False))

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    pos = float((splits.train_df["label"] == 1).sum())
    neg = float((splits.train_df["label"] == 0).sum())
    pos_weight = torch.tensor([neg / max(pos, 1.0)], dtype=torch.float32, device=device)

    model = build_mura_model(backbone=backbone, pretrained=True).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    output_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt = output_dir / "best_model.pt"
    log_path = output_dir / "training_log.jsonl"
    best_val_auroc = -1.0

    def _eval(loader: DataLoader) -> Dict[str, object]:
        model.eval()
        s_ids, regs, yts, yps = [], [], [], []
        with torch.no_grad():
            for imgs, labels, study_ids, regions in loader:
                logits = model(imgs.to(device)).squeeze(1)
                probs = torch.sigmoid(logits).cpu().numpy()
                s_ids.extend(study_ids)
                regs.extend(regions)
                yts.append(labels.numpy())
                yps.append(probs)
        return evaluate_mura_study_predictions(
            s_ids, regs, np.concatenate(yts), np.concatenate(yps)
        )

    with log_path.open("w", encoding="utf-8") as log_f:
        for epoch in range(1, epochs + 1):
            model.train()
            total_loss = 0.0
            steps = 0
            for imgs, labels, _, _ in train_loader:
                optimizer.zero_grad()
                logits = model(imgs.to(device)).squeeze(1)
                loss = criterion(logits, labels.to(device))
                loss.backward()
                optimizer.step()
                total_loss += float(loss.item())
                steps += 1
            val_metrics = _eval(val_loader)
            val_auroc = val_metrics["overall"]["auroc"] or -total_loss
            if val_auroc > best_val_auroc:
                best_val_auroc = float(val_auroc)
                torch.save(
                    {
                        "state_dict": model.state_dict(),
                        "backbone": backbone,
                        "image_size": 320,
                        "supported_regions": list(MURA_REGION_MAP.values()),
                        "labels": ["normal", "abnormal"],
                        "epoch": epoch,
                        "val_metrics": val_metrics,
                    },
                    best_ckpt,
                )
            log_f.write(
                json.dumps(
                    {
                        "epoch": epoch,
                        "train_loss": round(total_loss / max(steps, 1), 6),
                        "val_overall": val_metrics["overall"],
                    }
                )
                + "\n"
            )

    ckpt = torch.load(best_ckpt, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["state_dict"])
    test_metrics = _eval(test_loader)
    report = {
        "model_architecture": backbone,
        "dataset": "MURA (Stanford)",
        "splits": {
            "train_images": len(splits.train_df),
            "val_images": len(splits.val_df),
            "test_images": len(splits.test_df),
        },
        "internal_test_evaluation": test_metrics,
        "external_validation": "Not yet performed",
        "checkpoint": str(best_ckpt),
    }
    (output_dir / "evaluation_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Train MURA upper-extremity abnormality model.")
    parser.add_argument("--train-csv", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("ml/checkpoints/mura"))
    parser.add_argument("--backbone", choices=["densenet121", "efficientnet_b0"], default="densenet121")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    args = parser.parse_args()
    print(
        json.dumps(
            train_mura(
                train_csv=args.train_csv,
                dataset_root=args.dataset_root,
                output_dir=args.output_dir,
                backbone=args.backbone,
                epochs=args.epochs,
                batch_size=args.batch_size,
                lr=args.lr,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
