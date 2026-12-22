"""Run Baseline U-Net inference on unseen post-disaster images and save visual predictions."""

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

from backend.ml.architectures.unet import UNet
from backend.ml.datasets.xbd_dataset import get_eval_transforms
from backend.ml.preprocessing.constants import CLASS_ID_TO_NAME, CLASS_ID_TO_RGB, mask_to_rgb


def load_unet_checkpoint(checkpoint_path: Path, device: torch.device) -> tuple[UNet, dict[str, Any]]:
    """Load a trained U-Net checkpoint cleanly."""
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"U-Net checkpoint not found: {checkpoint_path}")

    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    cfg = ckpt.get("model_config", {})
    model = UNet(
        in_channels=int(cfg.get("in_channels", 3)),
        num_classes=int(cfg.get("num_classes", 5)),
        base_channels=int(cfg.get("base_channels", 64)),
        bilinear=bool(cfg.get("bilinear", True)),
        dropout=float(cfg.get("dropout", 0.1)),
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, ckpt


@torch.no_grad()
def predict_single_image(
    model: UNet,
    post_rgb: np.ndarray,
    device: torch.device,
    infer_size: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Predict class mask (H, W) and softmax probabilities (C, H, W) at original resolution."""
    orig_h, orig_w = post_rgb.shape[:2]
    transform = get_eval_transforms(image_size=infer_size)
    transformed = transform(image=post_rgb, image_post=post_rgb)
    tensor = transformed["image_post"].unsqueeze(0).to(device)

    logits = model(tensor)
    if logits.shape[-2:] != (orig_h, orig_w):
        logits = torch.nn.functional.interpolate(
            logits, size=(orig_h, orig_w), mode="bilinear", align_corners=False
        )
    probs = torch.softmax(logits, dim=1)[0].cpu().numpy()
    pred_mask = np.argmax(probs, axis=0).astype(np.uint8)
    return pred_mask, probs


def save_prediction_figure(
    post_rgb: np.ndarray,
    pred_mask: np.ndarray,
    out_path: Path,
    gt_mask: np.ndarray | None = None,
    title: str = "U-Net Prediction",
) -> None:
    """Save visual comparison of post-disaster image, optional GT mask, predicted mask, and overlay."""
    pred_rgb = mask_to_rgb(pred_mask)
    overlay = post_rgb.copy()
    fg = pred_mask > 0
    overlay[fg] = (0.45 * post_rgb[fg] + 0.55 * pred_rgb[fg]).astype(np.uint8)

    panels = [(post_rgb, "Post-Disaster Image")]
    if gt_mask is not None:
        panels.append((mask_to_rgb(gt_mask), "Ground-Truth Mask"))
    panels.extend([(pred_rgb, "U-Net Predicted Mask"), (overlay, "Prediction Overlay")])

    fig, axes = plt.subplots(1, len(panels), figsize=(5 * len(panels), 5), dpi=130)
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
    parser = argparse.ArgumentParser(description="Run U-Net prediction on an unseen post-disaster image.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--post-image", type=Path, required=True)
    parser.add_argument("--gt-mask", type=Path, default=None)
    parser.add_argument("--out-path", type=Path, default=Path("documentation/unet_prediction_sample.png"))
    parser.add_argument("--infer-size", type=int, default=None)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, ckpt = load_unet_checkpoint(args.checkpoint, device)
    infer_size = args.infer_size or ckpt.get("model_config", {}).get("image_size")

    bgr = cv2.imread(str(args.post_image), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"Could not read image: {args.post_image}")
    post_rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    gt_mask = None
    if args.gt_mask is not None and args.gt_mask.exists():
        gt_mask = cv2.imread(str(args.gt_mask), cv2.IMREAD_UNCHANGED)
        if gt_mask.ndim == 3:
            gt_mask = gt_mask[:, :, 0]

    pred_mask, _ = predict_single_image(model, post_rgb, device, infer_size=infer_size)
    tag = " (Smoke-Test Weights)" if ckpt.get("is_smoke_test") else ""
    save_prediction_figure(
        post_rgb=post_rgb,
        pred_mask=pred_mask,
        gt_mask=gt_mask,
        out_path=args.out_path,
        title=f"Baseline U-Net{tag}: {args.post_image.name}",
    )
    print(f"Saved prediction visualization to {args.out_path}")


if __name__ == "__main__":
    main()
