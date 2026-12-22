"""Confusion-matrix evaluation metrics for multi-class building damage segmentation."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from backend.ml.preprocessing.constants import CLASS_ID_TO_NAME, IGNORE_INDEX, NUM_CLASSES


class ConfusionMatrixMetrics:
    """Accumulates pixel-level confusion matrix across batches and computes IoU, F1, Precision, Recall."""

    def __init__(self, num_classes: int = NUM_CLASSES, ignore_index: int = IGNORE_INDEX) -> None:
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.matrix = np.zeros((num_classes, num_classes), dtype=np.int64)

    def reset(self) -> None:
        self.matrix.fill(0)

    @torch.no_grad()
    def update(self, preds_or_logits: torch.Tensor, targets: torch.Tensor) -> None:
        """Update confusion matrix from logits (B, C, H, W) or class indices (B, H, W)."""
        if preds_or_logits.ndim == 4:
            preds = torch.argmax(preds_or_logits, dim=1)
        else:
            preds = preds_or_logits

        preds_np = preds.detach().cpu().numpy().reshape(-1)
        targets_np = targets.detach().cpu().numpy().reshape(-1)

        valid = (targets_np != self.ignore_index) & (targets_np >= 0) & (targets_np < self.num_classes)
        preds_valid = preds_np[valid]
        targets_valid = targets_np[valid]

        if preds_valid.size == 0:
            return

        indices = targets_valid * self.num_classes + preds_valid
        counts = np.bincount(indices, minlength=self.num_classes * self.num_classes)
        self.matrix += counts.reshape(self.num_classes, self.num_classes)

    def compute(self) -> dict[str, Any]:
        """Compute per-class and aggregate segmentation metrics."""
        cm = self.matrix.astype(np.float64)
        tp = np.diag(cm)
        fp = cm.sum(axis=0) - tp
        fn = cm.sum(axis=1) - tp

        eps = 1e-9
        iou = tp / (tp + fp + fn + eps)
        precision = tp / (tp + fp + eps)
        recall = tp / (tp + fn + eps)
        f1 = (2.0 * precision * recall) / (precision + recall + eps)

        present = cm.sum(axis=1) > 0
        mean_iou = float(np.mean(iou[present])) if present.any() else 0.0
        macro_f1 = float(np.mean(f1[present])) if present.any() else 0.0

        # Foreground damage metrics (classes 1..4) — avoids inflation from 94% background
        fg_mask = np.zeros(self.num_classes, dtype=bool)
        fg_mask[1:] = True
        fg_present = fg_mask & present
        fg_mean_iou = float(np.mean(iou[fg_present])) if fg_present.any() else 0.0
        fg_macro_f1 = float(np.mean(f1[fg_present])) if fg_present.any() else 0.0

        total_pixels = float(cm.sum())
        pixel_acc = float(tp.sum() / total_pixels) if total_pixels > 0 else 0.0

        per_class: dict[str, dict[str, float]] = {}
        for idx in range(self.num_classes):
            name = CLASS_ID_TO_NAME.get(idx, f"class_{idx}")
            per_class[name] = {
                "iou": round(float(iou[idx]), 4),
                "precision": round(float(precision[idx]), 4),
                "recall": round(float(recall[idx]), 4),
                "f1": round(float(f1[idx]), 4),
                "support_pixels": int(cm.sum(axis=1)[idx]),
            }

        return {
            "pixel_accuracy": round(pixel_acc, 4),
            "mean_iou": round(mean_iou, 4),
            "foreground_mean_iou": round(fg_mean_iou, 4),
            "macro_f1": round(macro_f1, 4),
            "foreground_macro_f1": round(fg_macro_f1, 4),
            "per_class": per_class,
            "confusion_matrix": self.matrix.tolist(),
        }
