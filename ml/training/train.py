"""Multi-label fine-tuning and evaluation CLI for authorized chest X-ray datasets."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import torchxrayvision as xrv

from ml.datasets.chest_xray_dataset import (
    CANONICAL_CHEXPERT_LABELS,
    ChestXRayManifestDataset,
    normalize_chexpert_manifest,
    normalize_mimic_manifest,
    normalize_vindr_manifest,
    validate_dataset_manifest,
)
from ml.evaluation.metrics import EvaluationSummary, evaluate_multilabel_predictions
from ml.preprocessing.splits_and_transforms import (
    build_xrv_transforms,
    compute_pos_weights,
    patient_level_split,
)


def masked_bce_with_logits(
    logits: torch.Tensor,
    targets: torch.Tensor,
    mask: torch.Tensor,
    pos_weight: torch.Tensor,
) -> torch.Tensor:
    """Compute class-imbalance-weighted BCEWithLogitsLoss masked over valid labels."""
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight, reduction="none")
    per_elem = loss_fn(logits, targets) * mask
    denom = torch.clamp(mask.sum(), min=1.0)
    return per_elem.sum() / denom


def build_finetune_model(num_classes: int, base_weights: str = "densenet121-res224-all") -> nn.Module:
    """Initialize TorchXRayVision DenseNet121 backbone with a fresh multi-label head."""
    model = xrv.models.DenseNet(weights=base_weights)
    # Disable op_threshs norm during supervised logit training and replace classifier head
    model.op_threshs = None
    in_features = model.classifier.in_features
    model.classifier = nn.Linear(in_features, num_classes)
    return model


@torch.no_grad()
def evaluate_loader(
    model: nn.Module,
    loader: DataLoader,
    label_names: List[str],
    device: torch.device,
) -> EvaluationSummary:
    model.eval()
    all_probs: List[np.ndarray] = []
    all_targets: List[np.ndarray] = []
    all_masks: List[np.ndarray] = []

    for images, targets, masks in loader:
        images = images.to(device)
        features = model.features2(images)
        logits = model.classifier(features)
        probs = torch.sigmoid(logits).cpu().numpy()
        all_probs.append(probs)
        all_targets.append(targets.numpy())
        all_masks.append(masks.numpy())

    return evaluate_multilabel_predictions(
        y_true=np.concatenate(all_targets, axis=0),
        y_prob=np.concatenate(all_probs, axis=0),
        label_names=label_names,
        mask=np.concatenate(all_masks, axis=0),
    )


def train_and_evaluate(
    dataset_kind: str,
    manifest_csv: Path,
    images_root: Path,
    output_dir: Path,
    metadata_csv: Path | None = None,
    epochs: int = 5,
    batch_size: int = 16,
    lr: float = 1e-4,
    seed: int = 42,
) -> Dict[str, object]:
    """Run patient-level split, multi-label training, checkpointing, and test evaluation."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if dataset_kind == "chexpert":
        raw_df = normalize_chexpert_manifest(manifest_csv, images_root)
    elif dataset_kind == "vindr_cxr":
        raw_df = normalize_vindr_manifest(manifest_csv, images_root)
    elif dataset_kind == "mimic_cxr":
        if metadata_csv is None:
            raise ValueError("--metadata-csv is required for mimic_cxr.")
        raw_df = normalize_mimic_manifest(manifest_csv, metadata_csv, images_root)
    else:
        raise ValueError(f"Unsupported dataset kind: {dataset_kind}")

    label_cols = [c for c in CANONICAL_CHEXPERT_LABELS if c in raw_df.columns]
    if not label_cols:
        raise ValueError("No canonical chest X-ray label columns found in dataset manifest.")

    clean_df, val_report = validate_dataset_manifest(raw_df, label_cols, verify_files_exist=True)
    splits = patient_level_split(clean_df, random_state=seed)
    tfs = build_xrv_transforms(224)

    train_ds = ChestXRayManifestDataset(splits.train_df, label_cols, transform=tfs["train"])
    val_ds = ChestXRayManifestDataset(splits.val_df, label_cols, transform=tfs["eval"])
    test_ds = ChestXRayManifestDataset(splits.test_df, label_cols, transform=tfs["eval"])

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    model = build_finetune_model(len(label_cols)).to(device)
    pos_weight = compute_pos_weights(splits.train_df, label_cols).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    output_dir.mkdir(parents=True, exist_ok=True)
    log_path = output_dir / "training_log.jsonl"
    best_ckpt = output_dir / "best_model.pt"
    best_val_auroc = -1.0

    with log_path.open("w", encoding="utf-8") as log_file:
        for epoch in range(1, epochs + 1):
            model.train()
            running_loss = 0.0
            steps = 0
            for images, targets, masks in train_loader:
                images = images.to(device)
                targets = targets.to(device)
                masks = masks.to(device)

                optimizer.zero_grad()
                features = model.features2(images)
                logits = model.classifier(features)
                loss = masked_bce_with_logits(logits, targets, masks, pos_weight)
                loss.backward()
                optimizer.step()

                running_loss += float(loss.item())
                steps += 1

            avg_loss = running_loss / max(steps, 1)
            val_eval = evaluate_loader(model, val_loader, label_cols, device)
            val_score = val_eval.macro_auroc if val_eval.macro_auroc is not None else -avg_loss
            if val_score > best_val_auroc:
                best_val_auroc = val_score
                torch.save(
                    {
                        "state_dict": model.state_dict(),
                        "label_columns": label_cols,
                        "epoch": epoch,
                        "val_macro_auroc": val_eval.macro_auroc,
                    },
                    best_ckpt,
                )

            entry = {
                "epoch": epoch,
                "train_loss": round(avg_loss, 6),
                "val_macro_auroc": val_eval.macro_auroc,
                "val_macro_auprc": val_eval.macro_auprc,
                "val_macro_brier": val_eval.macro_brier,
                "val_macro_ece": val_eval.macro_ece,
            }
            log_file.write(json.dumps(entry) + "\n")

    ckpt = torch.load(best_ckpt, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["state_dict"])
    test_eval = evaluate_loader(model, test_loader, label_cols, device)

    summary = {
        "dataset_validation": asdict(val_report),
        "splits": {
            "train_rows": len(splits.train_df),
            "val_rows": len(splits.val_df),
            "test_rows": len(splits.test_df),
        },
        "test_evaluation": asdict(test_eval),
        "best_checkpoint": str(best_ckpt),
        "training_log": str(log_path),
    }
    (output_dir / "evaluation_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate multi-label chest X-ray model.")
    parser.add_argument("--dataset", choices=["chexpert", "vindr_cxr", "mimic_cxr"], required=True)
    parser.add_argument("--manifest-csv", type=Path, required=True)
    parser.add_argument("--metadata-csv", type=Path, default=None)
    parser.add_argument("--images-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("ml/checkpoints/custom_run"))
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    args = parser.parse_args()

    result = train_and_evaluate(
        dataset_kind=args.dataset,
        manifest_csv=args.manifest_csv,
        metadata_csv=args.metadata_csv,
        images_root=args.images_root,
        output_dir=args.output_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
