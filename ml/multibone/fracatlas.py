"""Phase 3: FracAtlas fracture detection and localization (Faster R-CNN + mAP/IoU evaluator)."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
import torchvision.models.detection as tv_det
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
import torchvision.transforms.functional as TF


@dataclass
class DetectionEvalSummary:
    """Localization evaluation metrics for fracture bounding-box detection."""

    iou_threshold: float
    score_threshold: float
    total_gt_boxes: int
    total_pred_boxes: int
    true_positives: int
    false_positives: int
    false_negatives: int
    precision: float
    recall: float
    f1: float
    mean_iou_tp: float
    ap_50: float


def compute_box_iou(box_a: Sequence[float], box_b: Sequence[float]) -> float:
    """Compute Intersection over Union between two [x1, y1, x2, y2] boxes."""
    x1 = max(float(box_a[0]), float(box_b[0]))
    y1 = max(float(box_a[1]), float(box_b[1]))
    x2 = min(float(box_a[2]), float(box_b[2]))
    y2 = min(float(box_a[3]), float(box_b[3]))
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, float(box_a[2]) - float(box_a[0])) * max(0.0, float(box_a[3]) - float(box_a[1]))
    area_b = max(0.0, float(box_b[2]) - float(box_b[0])) * max(0.0, float(box_b[3]) - float(box_b[1]))
    union = area_a + area_b - inter
    return float(inter / union) if union > 0.0 else 0.0


def evaluate_fracture_detections(
    gt_boxes_per_image: Sequence[Sequence[Sequence[float]]],
    pred_boxes_per_image: Sequence[Sequence[Sequence[float]]],
    pred_scores_per_image: Sequence[Sequence[float]],
    iou_threshold: float = 0.5,
    score_threshold: float = 0.5,
) -> DetectionEvalSummary:
    """Evaluate fracture localization using IoU matching, precision/recall/F1, and AP@IoU."""
    all_preds: List[Tuple[float, int, Sequence[float]]] = []
    total_gt = sum(len(b) for b in gt_boxes_per_image)

    for img_idx, (p_boxes, p_scores) in enumerate(zip(pred_boxes_per_image, pred_scores_per_image)):
        for box, score in zip(p_boxes, p_scores):
            all_preds.append((float(score), img_idx, box))

    # Sort descending by confidence score for AP curve
    all_preds.sort(key=lambda item: item[0], reverse=True)
    matched_gt = [set() for _ in range(len(gt_boxes_per_image))]

    tp_flags: List[int] = []
    fp_flags: List[int] = []
    tp_ious_at_thresh: List[float] = []
    tp_at_thresh = 0
    fp_at_thresh = 0

    for score, img_idx, p_box in all_preds:
        gt_list = gt_boxes_per_image[img_idx]
        best_iou = 0.0
        best_gt_idx = -1
        for gt_idx, g_box in enumerate(gt_list):
            if gt_idx in matched_gt[img_idx]:
                continue
            iou = compute_box_iou(p_box, g_box)
            if iou > best_iou:
                best_iou = iou
                best_gt_idx = gt_idx

        is_tp = best_iou >= iou_threshold and best_gt_idx >= 0
        if is_tp:
            matched_gt[img_idx].add(best_gt_idx)
            tp_flags.append(1)
            fp_flags.append(0)
            if score >= score_threshold:
                tp_at_thresh += 1
                tp_ious_at_thresh.append(best_iou)
        else:
            tp_flags.append(0)
            fp_flags.append(1)
            if score >= score_threshold:
                fp_at_thresh += 1

    fn_at_thresh = max(0, total_gt - tp_at_thresh)
    precision = tp_at_thresh / max(tp_at_thresh + fp_at_thresh, 1)
    recall = tp_at_thresh / max(total_gt, 1) if total_gt > 0 else (1.0 if fp_at_thresh == 0 else 0.0)
    f1 = (2 * precision * recall) / max(precision + recall, 1e-8) if (precision + recall) > 0 else 0.0
    mean_iou = float(np.mean(tp_ious_at_thresh)) if tp_ious_at_thresh else 0.0

    # Compute interpolated AP across all predictions
    if total_gt == 0 or not tp_flags:
        ap = 0.0
    else:
        cum_tp = np.cumsum(tp_flags)
        cum_fp = np.cumsum(fp_flags)
        recalls = cum_tp / float(total_gt)
        precisions = cum_tp / np.maximum(cum_tp + cum_fp, 1)
        mrec = np.concatenate(([0.0], recalls, [1.0]))
        mpre = np.concatenate(([0.0], precisions, [0.0]))
        for i in range(len(mpre) - 2, -1, -1):
            mpre[i] = max(mpre[i], mpre[i + 1])
        idx = np.where(mrec[1:] != mrec[:-1])[0]
        ap = float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))

    return DetectionEvalSummary(
        iou_threshold=iou_threshold,
        score_threshold=score_threshold,
        total_gt_boxes=total_gt,
        total_pred_boxes=tp_at_thresh + fp_at_thresh,
        true_positives=tp_at_thresh,
        false_positives=fp_at_thresh,
        false_negatives=fn_at_thresh,
        precision=round(precision, 5),
        recall=round(recall, 5),
        f1=round(f1, 5),
        mean_iou_tp=round(mean_iou, 5),
        ap_50=round(ap, 5),
    )


class FracAtlasCocoDataset(Dataset):
    """Dataset loader respecting original FracAtlas COCO JSON bounding-box annotations."""

    def __init__(self, coco_json_path: Path, images_dir: Path) -> None:
        if not coco_json_path.exists():
            raise FileNotFoundError(
                f"FracAtlas COCO annotation file not found at {coco_json_path}."
            )
        payload = json.loads(coco_json_path.read_text(encoding="utf-8"))
        self.images_dir = images_dir
        # FracAtlas stores images inside subfolders (Fractured / Non_fractured); index recursively by basename.
        self._file_index: Dict[str, Path] = {
            p.name: p for p in images_dir.rglob("*") if p.is_file()
        }
        raw_images: List[Dict[str, Any]] = payload.get("images", [])
        self.images: List[Dict[str, Any]] = [
            info
            for info in raw_images
            if (images_dir / str(info["file_name"])).is_file()
            or Path(str(info["file_name"])).name in self._file_index
        ]
        if not self.images:
            raise FileNotFoundError(
                f"No FracAtlas images from {coco_json_path} matched files under {images_dir}."
            )
        self.ann_by_image: Dict[int, List[Dict[str, Any]]] = {}
        for ann in payload.get("annotations", []):
            self.ann_by_image.setdefault(int(ann["image_id"]), []).append(ann)

    def __len__(self) -> int:
        return len(self.images)

    def _resolve_image_path(self, file_name: str) -> Path:
        direct = self.images_dir / file_name
        if direct.is_file():
            return direct
        return self._file_index[Path(file_name).name]

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        img_info = self.images[idx]
        img_path = self._resolve_image_path(str(img_info["file_name"]))
        with Image.open(img_path) as img:
            rgb = img.convert("RGB")
        tensor = TF.to_tensor(rgb)

        anns = self.ann_by_image.get(int(img_info["id"]), [])
        boxes: List[List[float]] = []
        labels: List[int] = []
        for ann in anns:
            x, y, w, h = ann["bbox"]
            if w > 1.0 and h > 1.0:
                boxes.append([float(x), float(y), float(x + w), float(y + h)])
                labels.append(1)  # 1 = suspected_fracture (0 = background)

        target = {
            "boxes": torch.tensor(boxes, dtype=torch.float32) if boxes else torch.zeros((0, 4), dtype=torch.float32),
            "labels": torch.tensor(labels, dtype=torch.int64) if labels else torch.zeros((0,), dtype=torch.int64),
            "image_id": torch.tensor([int(img_info["id"])]),
        }
        return tensor, target


def build_fracture_detector(num_classes: int = 2, pretrained: bool = True) -> torch.nn.Module:
    """Build Faster R-CNN ResNet50-FPN-v2 fracture localization model."""
    weights = tv_det.FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT if pretrained else None
    model = tv_det.fasterrcnn_resnet50_fpn_v2(weights=weights)
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
    return model


def _collate_fn(batch: Any) -> Any:
    return tuple(zip(*batch))


def train_fracatlas(
    coco_json: Path,
    images_dir: Path,
    output_dir: Path,
    epochs: int = 5,
    batch_size: int = 4,
    lr: float = 1e-4,
) -> Dict[str, object]:
    """Train Faster R-CNN on FracAtlas COCO annotations and save checkpoint."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    full_ds = FracAtlasCocoDataset(coco_json, images_dir)
    n_total = len(full_ds)
    if n_total < 4:
        raise ValueError("Need at least 4 annotated FracAtlas images to run train/val split.")
    n_val = max(1, int(0.2 * n_total))
    n_train = n_total - n_val
    train_ds, val_ds = torch.utils.data.random_split(
        full_ds, [n_train, n_val], generator=torch.Generator().manual_seed(42)
    )

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, collate_fn=_collate_fn)
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, collate_fn=_collate_fn)

    model = build_fracture_detector(num_classes=2, pretrained=True).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    output_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt = output_dir / "best_model.pt"
    best_ap = -1.0

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        steps = 0
        for images, targets in train_loader:
            images = [img.to(device) for img in images]
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
            loss_dict = model(images, targets)
            loss = sum(loss for loss in loss_dict.values())
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            running_loss += float(loss.item())
            steps += 1

        model.eval()
        gt_all, pred_boxes_all, pred_scores_all = [], [], []
        with torch.no_grad():
            for images, targets in val_loader:
                preds = model([img.to(device) for img in images])
                for pred, tgt in zip(preds, targets):
                    gt_all.append(tgt["boxes"].cpu().tolist())
                    pred_boxes_all.append(pred["boxes"].cpu().tolist())
                    pred_scores_all.append(pred["scores"].cpu().tolist())
        eval_res = evaluate_fracture_detections(gt_all, pred_boxes_all, pred_scores_all)
        print(
            f"[FracAtlas] Epoch {epoch}/{epochs} | train_loss={running_loss / max(steps, 1):.4f} "
            f"| val_ap50={eval_res.ap_50:.4f} | val_f1={eval_res.f1:.4f} | mean_iou={eval_res.mean_iou_tp:.4f}",
            flush=True,
        )
        if eval_res.ap_50 >= best_ap:
            best_ap = eval_res.ap_50
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "architecture": "fasterrcnn_resnet50_fpn_v2",
                    "num_classes": 2,
                    "labels": ["background", "suspected_fracture"],
                    "epoch": epoch,
                    "val_eval": asdict(eval_res),
                },
                best_ckpt,
            )

    summary = {
        "dataset": "FracAtlas (CC BY 4.0)",
        "architecture": "fasterrcnn_resnet50_fpn_v2",
        "best_val_ap50": best_ap,
        "checkpoint": str(best_ckpt),
        "patient_leakage_note": "FracAtlas strips patient IDs; apply perceptual duplicate clustering before clinical claims.",
    }
    (output_dir / "evaluation_report.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train FracAtlas Faster R-CNN fracture detector.")
    parser.add_argument("--coco-json", type=Path, required=True)
    parser.add_argument("--images-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("ml/checkpoints/fracatlas"))
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    args = parser.parse_args()
    print(
        json.dumps(
            train_fracatlas(
                coco_json=args.coco_json,
                images_dir=args.images_dir,
                output_dir=args.output_dir,
                epochs=args.epochs,
                batch_size=args.batch_size,
                lr=args.lr,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
