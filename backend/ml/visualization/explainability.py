"""Segmentation Grad-CAM explainability and uncertainty visualization for U-Net & Siamese U-Net.

Note: Grad-CAM highlights image regions whose features strongly contributed to a class score;
it is an interpretability aid for human review, NOT proof that a prediction is correct.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from backend.ml.architectures.siamese_unet import SiameseUNet
from backend.ml.architectures.unet import UNet
from backend.ml.inference.damage_assessor import compute_uncertainty_map
from backend.ml.preprocessing.constants import CLASS_ID_TO_NAME


class SegmentationGradCAM:
    """Computes spatial Grad-CAM heatmaps for semantic segmentation models."""

    def __init__(self, model: nn.Module, target_layer: nn.Module) -> None:
        self.model = model
        self.target_layer = target_layer
        self.activations: list[torch.Tensor] = []
        self.gradients: list[torch.Tensor] = []
        self._handles: list[Any] = []
        self._register_hooks()

    def _register_hooks(self) -> None:
        def forward_hook(_module: nn.Module, _inp: Any, output: torch.Tensor) -> None:
            self.activations.append(output.detach())

        def backward_hook(_module: nn.Module, _grad_in: Any, grad_out: tuple[torch.Tensor, ...]) -> None:
            # Backward hooks fire in reverse call order (post then pre for shared encoders)
            self.gradients.insert(0, grad_out[0].detach())

        self._handles.append(self.target_layer.register_forward_hook(forward_hook))
        self._handles.append(self.target_layer.register_full_backward_hook(backward_hook))

    def remove_hooks(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()

    @staticmethod
    def _cam_from_act_grad(act: torch.Tensor, grad: torch.Tensor, out_size: tuple[int, int]) -> np.ndarray:
        weights = torch.mean(grad, dim=(2, 3), keepdim=True)  # global average pooling over H, W
        cam = torch.sum(weights * act, dim=1, keepdim=True)
        cam = F.relu(cam)
        cam = F.interpolate(cam, size=out_size, mode="bilinear", align_corners=False)
        cam_np = cam[0, 0].cpu().numpy()
        max_val = float(np.max(cam_np))
        if max_val > 1e-8:
            cam_np = cam_np / max_val
        return np.clip(cam_np, 0.0, 1.0).astype(np.float32)

    def generate(
        self,
        inputs: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        target_class: int | None = None,
    ) -> dict[str, Any]:
        """Generate normalized Grad-CAM heatmap(s) in [0, 1].

        If target_class is None, automatically selects the dominant predicted damage class (1..4),
        falling back to class 1 if only background is predicted.
        """
        self.activations.clear()
        self.gradients.clear()
        self.model.zero_grad(set_to_none=True)

        was_training = self.model.training
        self.model.eval()

        if isinstance(inputs, tuple):
            pre_t, post_t = inputs
            logits = self.model(pre_t, post_t)
        else:
            logits = self.model(inputs)

        h, w = logits.shape[-2:]
        pred_classes = torch.argmax(logits, dim=1)

        if target_class is None:
            fg_vals = pred_classes[(pred_classes >= 1) & (pred_classes <= 4)]
            if fg_vals.numel() > 0:
                vals, counts = torch.unique(fg_vals, return_counts=True)
                target_class = int(vals[torch.argmax(counts)].item())
            else:
                target_class = 1

        # Spatial mask focusing attribution on pixels predicted as target_class (or all pixels if absent)
        cls_mask = (pred_classes == target_class).float()
        if cls_mask.sum() == 0:
            cls_mask = torch.ones_like(cls_mask)

        target_score = torch.sum(logits[:, target_class] * cls_mask)
        target_score.backward()

        cams = [
            self._cam_from_act_grad(act, grad, (h, w))
            for act, grad in zip(self.activations, self.gradients)
        ]

        if was_training:
            self.model.train()

        return {
            "target_class": target_class,
            "target_class_name": CLASS_ID_TO_NAME.get(target_class, str(target_class)),
            "heatmaps": cams,  # [cam] for single-branch or decoder hook; [cam_pre, cam_post] for shared encoder hook
            "probs": torch.softmax(logits.detach(), dim=1)[0].cpu().numpy(),
        }


def compute_model_explainability(
    model: UNet | SiameseUNet,
    post_tensor: torch.Tensor,
    pre_tensor: torch.Tensor | None = None,
    target_class: int | None = None,
) -> dict[str, Any]:
    """Compute Grad-CAM attribution and entropy uncertainty for U-Net or Siamese U-Net."""
    if isinstance(model, SiameseUNet):
        if pre_tensor is None:
            raise ValueError("pre_tensor is required for SiameseUNet explainability.")
        # Hook shared encoder block down3 -> yields both pre-disaster and post-disaster Grad-CAMs!
        cam_engine = SegmentationGradCAM(model, model.encoder.down3)
        try:
            res = cam_engine.generate((pre_tensor, post_tensor), target_class=target_class)
        finally:
            cam_engine.remove_hooks()
        heatmaps = res["heatmaps"]
        cam_pre = heatmaps[0] if len(heatmaps) >= 1 else None
        cam_post = heatmaps[1] if len(heatmaps) >= 2 else heatmaps[0]
    else:
        cam_engine = SegmentationGradCAM(model, model.encoder.down3)
        try:
            res = cam_engine.generate(post_tensor, target_class=target_class)
        finally:
            cam_engine.remove_hooks()
        cam_pre = None
        cam_post = res["heatmaps"][0]

    probs = res["probs"]
    max_conf, norm_entropy = compute_uncertainty_map(probs)
    return {
        "target_class": res["target_class"],
        "target_class_name": res["target_class_name"],
        "gradcam_pre": cam_pre,
        "gradcam_post": cam_post,
        "max_confidence_map": max_conf,
        "entropy_map": norm_entropy,
        "explainability_disclaimer": (
            "Grad-CAM visualizes feature sensitivity for the selected class and is an "
            "interpretability cue only; it does not guarantee prediction correctness."
        ),
    }


def overlay_heatmap_on_rgb(image_rgb: np.ndarray, heatmap: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    """Blend a [0, 1] heatmap onto an RGB image using JET colormap."""
    if heatmap.shape != image_rgb.shape[:2]:
        heatmap = cv2.resize(heatmap, (image_rgb.shape[1], image_rgb.shape[0]), interpolation=cv2.INTER_LINEAR)
    heat_uint8 = np.clip(heatmap * 255.0, 0, 255).astype(np.uint8)
    heat_bgr = cv2.applyColorMap(heat_uint8, cv2.COLORMAP_JET)
    heat_rgb = cv2.cvtColor(heat_bgr, cv2.COLOR_BGR2RGB)
    blended = ((1.0 - alpha) * image_rgb + alpha * heat_rgb).astype(np.uint8)
    return blended


def save_explainability_figure(
    post_rgb: np.ndarray,
    explain_data: dict[str, Any],
    out_path: Path,
    pre_rgb: np.ndarray | None = None,
    title: str = "DisasterEye Explainability",
) -> None:
    """Save Grad-CAM + confidence/entropy visual figure."""
    panels: list[tuple[np.ndarray, str, str | None]] = []

    if pre_rgb is not None and explain_data["gradcam_pre"] is not None:
        panels.append(
            (overlay_heatmap_on_rgb(pre_rgb, explain_data["gradcam_pre"]), "Pre-Image Grad-CAM", None)
        )
    panels.append(
        (overlay_heatmap_on_rgb(post_rgb, explain_data["gradcam_post"]), "Post-Image Grad-CAM", None)
    )
    panels.append((explain_data["max_confidence_map"], "Max Softmax Score", "viridis"))
    panels.append((explain_data["entropy_map"], "Predictive Entropy (Uncertainty)", "magma"))

    fig, axes = plt.subplots(1, len(panels), figsize=(4.8 * len(panels), 4.6), dpi=135)
    for ax, (img, label, cmap) in zip(axes, panels):
        ax.imshow(img, cmap=cmap, vmin=0.0 if cmap else None, vmax=1.0 if cmap else None)
        ax.set_title(label, fontsize=9.5, fontweight="bold")
        ax.axis("off")

    fig.suptitle(
        f"{title} — Attribution Target: {explain_data['target_class_name']}",
        fontsize=11,
    )
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
