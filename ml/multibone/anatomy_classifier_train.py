"""Phase 5: Multi-class anatomical region classifier training & evaluation pipeline."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from torch.utils.data import DataLoader, Dataset
import torchvision.models as tv_models
import torchvision.transforms as T

from ml.preprocessing.splits_and_transforms import patient_level_split


ANATOMY_CLASSES: List[str] = [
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
]


def build_anatomy_model(num_classes: int = len(ANATOMY_CLASSES), pretrained: bool = True) -> nn.Module:
    """Create DenseNet121 backbone for anatomical region classification."""
    weights = tv_models.DenseNet121_Weights.DEFAULT if pretrained else None
    model = tv_models.densenet121(weights=weights)
    model.classifier = nn.Linear(model.classifier.in_features, num_classes)
    return model


def build_anatomy_transforms(image_size: int = 224, is_train: bool = False) -> T.Compose:
    ops: List[object] = [T.Resize((image_size, image_size))]
    if is_train:
        ops.extend([T.RandomHorizontalFlip(p=0.5), T.RandomRotation(degrees=10)])
    ops.extend(
        [
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    return T.Compose(ops)


class AnatomyManifestDataset(Dataset):
    """Dataset of radiographs labeled with canonical anatomical region classes."""

    def __init__(self, df: pd.DataFrame, class_names: Sequence[str], transform: T.Compose) -> None:
        self.df = df.reset_index(drop=True)
        self.class_to_idx = {c: i for i, c in enumerate(class_names)}
        self.transform = transform

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        row = self.df.iloc[idx]
        with Image.open(row["image_path"]) as img:
            rgb = img.convert("RGB")
        return self.transform(rgb), torch.tensor(self.class_to_idx[str(row["region"])], dtype=torch.long)


def evaluate_anatomy_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: Sequence[str],
) -> Dict[str, object]:
    """Compute macro F1, confusion matrix, and per-region classification metrics."""
    labels_idx = list(range(len(class_names)))
    cm = confusion_matrix(y_true, y_pred, labels=labels_idx)
    macro_f1 = float(f1_score(y_true, y_pred, labels=labels_idx, average="macro", zero_division=0))
    report = classification_report(
        y_true,
        y_pred,
        labels=labels_idx,
        target_names=list(class_names),
        output_dict=True,
        zero_division=0,
    )
    return {
        "macro_f1": round(macro_f1, 5),
        "confusion_matrix": cm.tolist(),
        "per_region": report,
    }


def train_anatomy_classifier(
    manifest_csv: Path,
    output_dir: Path = Path("ml/checkpoints/anatomy_classifier"),
    epochs: int = 5,
    batch_size: int = 16,
    lr: float = 1e-4,
    seed: int = 42,
) -> Dict[str, object]:
    """Train and evaluate anatomical region classifier using patient-level splits."""
    if not manifest_csv.exists():
        raise FileNotFoundError(f"Anatomy manifest CSV not found: {manifest_csv}")
    df = pd.read_csv(manifest_csv)
    for col in ("patient_id", "image_path", "region"):
        if col not in df.columns:
            raise ValueError(f"Anatomy manifest missing column '{col}'.")

    present_classes = sorted(c for c in df["region"].unique() if c in ANATOMY_CLASSES)
    if len(present_classes) < 2:
        raise ValueError("At least 2 canonical anatomy classes are required to train.")

    df = df[df["region"].isin(present_classes)].reset_index(drop=True)
    splits = patient_level_split(df, random_state=seed)

    train_ds = AnatomyManifestDataset(splits.train_df, present_classes, build_anatomy_transforms(224, True))
    val_ds = AnatomyManifestDataset(splits.val_df, present_classes, build_anatomy_transforms(224, False))
    test_ds = AnatomyManifestDataset(splits.test_df, present_classes, build_anatomy_transforms(224, False))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_anatomy_model(len(present_classes), pretrained=True).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    output_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt = output_dir / "best_model.pt"
    best_f1 = -1.0

    def _eval(loader: DataLoader) -> Dict[str, object]:
        model.eval()
        ys, ps = [], []
        with torch.no_grad():
            for imgs, labels in loader:
                logits = model(imgs.to(device))
                preds = torch.argmax(logits, dim=1).cpu().numpy()
                ys.append(labels.numpy())
                ps.append(preds)
        return evaluate_anatomy_predictions(np.concatenate(ys), np.concatenate(ps), present_classes)

    for epoch in range(1, epochs + 1):
        model.train()
        for imgs, labels in train_loader:
            optimizer.zero_grad()
            loss = criterion(model(imgs.to(device)), labels.to(device))
            loss.backward()
            optimizer.step()
        val_eval = _eval(val_loader)
        if float(val_eval["macro_f1"]) >= best_f1:
            best_f1 = float(val_eval["macro_f1"])
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "classes": present_classes,
                    "image_size": 224,
                    "epoch": epoch,
                    "val_macro_f1": best_f1,
                },
                best_ckpt,
            )

    ckpt = torch.load(best_ckpt, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["state_dict"])
    test_eval = _eval(test_loader)
    summary = {
        "classes": present_classes,
        "checkpoint": str(best_ckpt),
        "internal_test_evaluation": test_eval,
    }
    (output_dir / "evaluation_report.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
