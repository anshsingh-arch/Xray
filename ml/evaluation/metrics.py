"""Multi-label clinical ML evaluation metrics including calibration (ECE and Brier score)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


@dataclass
class LabelMetrics:
    """Evaluation metrics for a single binary pathology label."""

    label: str
    support_pos: int
    support_neg: int
    auroc: Optional[float]
    auprc: Optional[float]
    sensitivity: Optional[float]
    specificity: Optional[float]
    precision: Optional[float]
    f1: Optional[float]
    brier_score: Optional[float]
    ece: Optional[float]


@dataclass
class EvaluationSummary:
    """Macro and per-label evaluation metrics."""

    per_label: Dict[str, LabelMetrics]
    macro_auroc: Optional[float]
    macro_auprc: Optional[float]
    macro_f1: Optional[float]
    macro_brier: Optional[float]
    macro_ece: Optional[float]
    warnings: List[str] = field(default_factory=list)


def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Compute Expected Calibration Error (ECE) over uniform probability bins."""
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    if n == 0:
        return 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        if i == n_bins - 1:
            in_bin = (y_prob >= lo) & (y_prob <= hi)
        else:
            in_bin = (y_prob >= lo) & (y_prob < hi)
        count = int(np.sum(in_bin))
        if count == 0:
            continue
        acc = float(np.mean(y_true[in_bin]))
        conf = float(np.mean(y_prob[in_bin]))
        ece += (count / n) * abs(acc - conf)
    return float(ece)


def evaluate_multilabel_predictions(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    label_names: Sequence[str],
    mask: Optional[np.ndarray] = None,
    threshold: float = 0.5,
) -> EvaluationSummary:
    """Compute AUROC, AUPRC, sensitivity, specificity, precision, F1, Brier, and ECE."""
    if y_true.shape != y_prob.shape:
        raise ValueError(f"Shape mismatch: y_true {y_true.shape} vs y_prob {y_prob.shape}")
    if y_true.shape[1] != len(label_names):
        raise ValueError("Number of columns must match len(label_names).")

    per_label: Dict[str, LabelMetrics] = {}
    warnings: List[str] = []

    for j, name in enumerate(label_names):
        if mask is not None:
            valid = mask[:, j] > 0.5
            yt = y_true[valid, j]
            yp = y_prob[valid, j]
        else:
            yt = y_true[:, j]
            yp = y_prob[:, j]

        support_pos = int(np.sum(yt == 1))
        support_neg = int(np.sum(yt == 0))
        y_pred = (yp >= threshold).astype(int)

        if support_pos == 0 or support_neg == 0:
            warnings.append(
                f"Label '{name}' lacks both positive ({support_pos}) and negative ({support_neg}) examples; AUROC/AUPRC/specificity omitted."
            )
            auroc = None
            auprc = None
            specificity = None
        else:
            auroc = round(float(roc_auc_score(yt, yp)), 5)
            auprc = round(float(average_precision_score(yt, yp)), 5)
            tn, fp, _, _ = confusion_matrix(yt, y_pred, labels=[0, 1]).ravel()
            specificity = round(float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0, 5)

        if len(yt) == 0:
            sens = prec = f1 = brier = ece = None
        else:
            sens = round(float(recall_score(yt, y_pred, zero_division=0)), 5)
            prec = round(float(precision_score(yt, y_pred, zero_division=0)), 5)
            f1 = round(float(f1_score(yt, y_pred, zero_division=0)), 5)
            brier = round(float(brier_score_loss(yt, yp)), 5)
            ece = round(expected_calibration_error(yt, yp), 5)

        per_label[name] = LabelMetrics(
            label=name,
            support_pos=support_pos,
            support_neg=support_neg,
            auroc=auroc,
            auprc=auprc,
            sensitivity=sens,
            specificity=specificity,
            precision=prec,
            f1=f1,
            brier_score=brier,
            ece=ece,
        )

    def _macro(attr: str) -> Optional[float]:
        vals = [getattr(m, attr) for m in per_label.values() if getattr(m, attr) is not None]
        return round(float(np.mean(vals)), 5) if vals else None

    return EvaluationSummary(
        per_label=per_label,
        macro_auroc=_macro("auroc"),
        macro_auprc=_macro("auprc"),
        macro_f1=_macro("f1"),
        macro_brier=_macro("brier_score"),
        macro_ece=_macro("ece"),
        warnings=warnings,
    )
