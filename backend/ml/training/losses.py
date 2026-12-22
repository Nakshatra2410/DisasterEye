"""Segmentation loss functions for imbalanced multi-class building damage assessment."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from backend.ml.preprocessing.constants import IGNORE_INDEX, NUM_CLASSES

# Empirically derived from Phase 3 training split pixels (smoothed inverse-frequency)
DEFAULT_CLASS_WEIGHTS: tuple[float, ...] = (1.0, 4.5715, 13.4213, 11.7421, 16.869)


class SoftDiceLoss(nn.Module):
    """Multi-class Soft Dice loss supporting ignore_index masking."""

    def __init__(
        self,
        num_classes: int = NUM_CLASSES,
        ignore_index: int = IGNORE_INDEX,
        include_background: bool = False,
        smooth: float = 1e-6,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.include_background = include_background
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        valid_mask = targets != self.ignore_index
        if not valid_mask.any():
            return logits.sum() * 0.0

        probs = torch.softmax(logits, dim=1)
        safe_targets = torch.where(valid_mask, targets, torch.zeros_like(targets))
        one_hot = F.one_hot(safe_targets, num_classes=self.num_classes).permute(0, 3, 1, 2).float()

        valid_expand = valid_mask.unsqueeze(1).float()
        probs = probs * valid_expand
        one_hot = one_hot * valid_expand

        start_cls = 0 if self.include_background else 1
        probs = probs[:, start_cls:]
        one_hot = one_hot[:, start_cls:]

        dims = (0, 2, 3)
        intersection = torch.sum(probs * one_hot, dim=dims)
        cardinality = torch.sum(probs + one_hot, dim=dims)

        # Average Dice across classes present in the batch (or all foreground classes)
        present = torch.sum(one_hot, dim=dims) > 0
        dice_per_class = (2.0 * intersection + self.smooth) / (cardinality + self.smooth)
        if present.any():
            return 1.0 - dice_per_class[present].mean()
        return 1.0 - dice_per_class.mean()


class FocalLoss(nn.Module):
    """Multi-class Focal Loss with optional class weights and ignore_index masking."""

    def __init__(
        self,
        weight: torch.Tensor | None = None,
        gamma: float = 2.0,
        ignore_index: int = IGNORE_INDEX,
    ) -> None:
        super().__init__()
        self.register_buffer("weight", weight)
        self.gamma = gamma
        self.ignore_index = ignore_index

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce_loss = F.cross_entropy(
            logits,
            targets,
            weight=self.weight,
            ignore_index=self.ignore_index,
            reduction="none",
        )
        valid_mask = targets != self.ignore_index
        if not valid_mask.any():
            return logits.sum() * 0.0

        log_pt = -F.cross_entropy(
            logits,
            targets,
            ignore_index=self.ignore_index,
            reduction="none",
        )
        pt = torch.exp(log_pt)
        focal = ((1.0 - pt) ** self.gamma) * ce_loss
        return focal[valid_mask].mean()


class CombinedSegmentationLoss(nn.Module):
    """Weighted Cross-Entropy + Multi-class Soft Dice Loss."""

    def __init__(
        self,
        class_weights: torch.Tensor | None = None,
        ce_weight: float = 0.5,
        dice_weight: float = 0.5,
        ignore_index: int = IGNORE_INDEX,
        include_background_in_dice: bool = False,
    ) -> None:
        super().__init__()
        self.ce = nn.CrossEntropyLoss(weight=class_weights, ignore_index=ignore_index)
        self.dice = SoftDiceLoss(
            num_classes=NUM_CLASSES,
            ignore_index=ignore_index,
            include_background=include_background_in_dice,
        )
        self.ce_weight = ce_weight
        self.dice_weight = dice_weight

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return self.ce_weight * self.ce(logits, targets) + self.dice_weight * self.dice(logits, targets)


def build_loss(
    loss_type: str = "combined",
    class_weights: list[float] | tuple[float, ...] | None = DEFAULT_CLASS_WEIGHTS,
    device: torch.device | str = "cpu",
) -> nn.Module:
    """Instantiate a segmentation loss module by name."""
    weight_tensor = (
        torch.tensor(class_weights, dtype=torch.float32, device=device)
        if class_weights is not None
        else None
    )
    lt = loss_type.lower()
    if lt == "ce":
        return nn.CrossEntropyLoss(ignore_index=IGNORE_INDEX)
    if lt == "weighted_ce":
        return nn.CrossEntropyLoss(weight=weight_tensor, ignore_index=IGNORE_INDEX)
    if lt == "dice":
        return SoftDiceLoss(num_classes=NUM_CLASSES, ignore_index=IGNORE_INDEX, include_background=False)
    if lt == "focal":
        return FocalLoss(weight=weight_tensor, gamma=2.0, ignore_index=IGNORE_INDEX)
    if lt == "combined":
        return CombinedSegmentationLoss(class_weights=weight_tensor, ignore_index=IGNORE_INDEX)
    raise ValueError(f"Unsupported loss_type: {loss_type}")
