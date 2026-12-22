"""Run Siamese U-Net inference on paired pre/post disaster images and save visual predictions."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")

import cv2
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import torch

from backend.ml.architectures.siamese_unet import SiameseUNet
from backend.ml.datasets.xbd_dataset import get_eval_transforms
from backend.ml.preprocessing.constants import CLASS_ID_TO_NAME, CLASS_ID_TO_RGB, mask_to_rgb


def load_siamese_checkpoint(checkpoint_path: Path, device: torch.device) -> tuple[SiameseUNet, dict[str, Any]]:
    """Load a trained Siamese U-Net checkpoint cleanly."""
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Siamese U-Net checkpoint not found: {checkpoint_path}")

    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    cfg = ckpt.get("model_config", {})
    model = SiameseUNet(
        in_channels=int(cfg.get("in_channels", 3)),
        num_classes=int(cfg.get("num_classes", 5)),
        base_channels=int(cfg.get("base_channels", 64)),
        bilinear=bool(cfg.get("bilinear", True)),
        dropout=float(cfg.get("dropout", 0.1)),
        fusion_mode=cfg.get("fusion_mode", "diff_cat"),
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, ckpt


@torch.no_grad()
def predict_paired_images(
    model: SiameseUNet,
    pre_rgb: np.ndarray,
    post_rgb: np.ndarray,
    device: torch.device,
    infer_size: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Predict class mask (H, W) and softmax probabilities (C, H, W) from a pre/post pair."""
    if pre_rgb.shape[:2] != post_rgb.shape[:2]:
        raise ValueError(f"Pre/post dimensions must match: {pre_rgb.shape[:2]} vs {post_rgb.shape[:2]}")

    orig_h, orig_w = post_rgb.shape[:2]
    transform = get_eval_transforms(image_size=infer_size)
    transformed = transform(image=pre_rgb, image_post=post_rgb)
    pre_t = transformed["image"].unsqueeze(0).to(device)
    post_t = transformed["image_post"].unsqueeze(0).to(device)

    logits = model(pre_t, post_t)
    if logits.shape[-2:] != (orig_h, orig_w):
        logits = torch.nn.functional.interpolate(
            logits, size=(orig_h, orig_w), mode="bilinear", align_corners=False
        )
    probs = torch.softmax(logits, dim=1)[0].cpu().numpy()
    pred_mask = np.argmax(probs, axis=0).astype(np.uint8)
    return pred_mask, probs


def save_siamese_prediction_figure(
    pre_rgb: np.ndarray,
    post_rgb: np.ndarray,
    pred_mask: np.ndarray,
    out_path: Path,
    gt_mask: np.ndarray | None = None,
    title: str = "Siamese U-Net Prediction",
) -> None:
    """Save 4- or 5-panel comparison: Pre, Post, optional GT Mask, Predicted Mask, Overlay."""
    pred_rgb = mask_to_rgb(pred_mask)
    overlay = post_rgb.copy()
    fg = pred_mask > 0
    overlay[fg] = (0.45 * post_rgb[fg] + 0.55 * pred_rgb[fg]).astype(np.uint8)

    panels = [(pre_rgb, "Pre-Disaster Image"), (post_rgb, "Post-Disaster Image")]
    if gt_mask is not None:
        panels.append((mask_to_rgb(gt_mask), "Ground-Truth Mask"))
    panels.extend([(pred_rgb, "Siamese Predicted Mask"), (overlay, "Prediction Overlay")])

    fig, axes = plt.subplots(1, len(panels), figsize=(4.5 * len(panels), 5), dpi=130)
    for ax, (img, label) in zip(axes, panels):
        ax.imshow(img)
        ax.set_title(label, fontsize=10, fontweight="bold")
        ax.axis("off")

    legend_patches = [
        mpatches.Patch(color=np.array(CLASS_ID_TO_RGB[k]) / 255.0, label=CLASS_ID_TO_NAME[k])
        for k in (1, 2, 3, 4)
    ]
    fig.legend(handles=legend_patches, loc="lower center", ncol=4, frameon=True, fontsize=9)
    fig.suptitle(title, fontsize=11)
    plt.tight_layout(rect=[0, 0.08, 1, 0.93])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Siamese U-Net prediction on a pre/post pair.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--pre-image", type=Path, required=True)
    parser.add_argument("--post-image", type=Path, required=True)
    parser.add_argument("--gt-mask", type=Path, default=None)
    parser.add_argument("--out-path", type=Path, default=Path("documentation/siamese_prediction_sample.png"))
    parser.add_argument("--infer-size", type=int, default=None)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, ckpt = load_siamese_checkpoint(args.checkpoint, device)
    infer_size = args.infer_size or ckpt.get("model_config", {}).get("image_size")

    pre_bgr = cv2.imread(str(args.pre_image), cv2.IMREAD_COLOR)
    post_bgr = cv2.imread(str(args.post_image), cv2.IMREAD_COLOR)
    if pre_bgr is None or post_bgr is None:
        raise FileNotFoundError("Could not read pre or post image.")
    pre_rgb = cv2.cvtColor(pre_bgr, cv2.COLOR_BGR2RGB)
    post_rgb = cv2.cvtColor(post_bgr, cv2.COLOR_BGR2RGB)

    gt_mask = None
    if args.gt_mask is not None and args.gt_mask.exists():
        gt_mask = cv2.imread(str(args.gt_mask), cv2.IMREAD_UNCHANGED)
        if gt_mask.ndim == 3:
            gt_mask = gt_mask[:, :, 0]

    pred_mask, _ = predict_paired_images(model, pre_rgb, post_rgb, device, infer_size=infer_size)
    tag = " (Smoke-Test Weights)" if ckpt.get("is_smoke_test") else ""
    save_siamese_prediction_figure(
        pre_rgb=pre_rgb,
        post_rgb=post_rgb,
        pred_mask=pred_mask,
        gt_mask=gt_mask,
        out_path=args.out_path,
        title=f"Siamese U-Net{tag}: {args.post_image.name}",
    )
    print(f"Saved Siamese prediction visualization to {args.out_path}")


if __name__ == "__main__":
    main()
