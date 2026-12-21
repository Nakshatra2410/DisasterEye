"""Visualize preprocessed 512x512 tiles and verify paired Albumentations alignment."""

from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path

os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")

import cv2
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

from backend.ml.datasets.xbd_dataset import XBDSegmentationDataset, get_train_transforms
from backend.ml.preprocessing.constants import (
    CLASS_ID_TO_NAME,
    CLASS_ID_TO_RGB,
    IGNORE_INDEX,
    denormalize_image,
    mask_to_rgb,
)


def render_tile_panel(row: dict[str, str], out_path: Path) -> None:
    """Save 4-panel figure for a preprocessed tile: pre, post, GT mask, and overlay."""
    pre_rgb = cv2.cvtColor(cv2.imread(row["pre_path"], cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    post_rgb = cv2.cvtColor(cv2.imread(row["post_path"], cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    mask = cv2.imread(row["mask_path"], cv2.IMREAD_UNCHANGED)
    if mask.ndim == 3:
        mask = mask[:, :, 0]

    mask_rgb = mask_to_rgb(mask)
    overlay = post_rgb.copy()
    fg = mask > 0
    overlay[fg] = (0.45 * post_rgb[fg] + 0.55 * mask_rgb[fg]).astype(np.uint8)

    fig, axes = plt.subplots(1, 4, figsize=(18, 5), dpi=130)
    for ax, (img, title) in zip(
        axes,
        [
            (pre_rgb, "Pre-Disaster Tile (512x512)"),
            (post_rgb, "Post-Disaster Tile (512x512)"),
            (mask_rgb, "Ground-Truth Mask"),
            (overlay, "Combined Annotated Overlay"),
        ],
    ):
        ax.imshow(img)
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.axis("off")

    legend_patches = [
        mpatches.Patch(color=np.array(CLASS_ID_TO_RGB[k]) / 255.0, label=CLASS_ID_TO_NAME[k])
        for k in (1, 2, 3, 4, IGNORE_INDEX)
    ]
    fig.legend(handles=legend_patches, loc="lower center", ncol=5, frameon=True, fontsize=9)
    fig.suptitle(f"Preprocessed Tile: {row['tile_id']} ({row['disaster_type']})", fontsize=11)
    plt.tight_layout(rect=[0, 0.08, 1, 0.93])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def render_augmentation_check(manifest_path: Path, out_path: Path, seed: int = 7) -> None:
    """Apply random paired train augmentations and render pre/post/mask to verify alignment."""
    np.random.seed(seed)
    ds = XBDSegmentationDataset(
        manifest_path=manifest_path,
        mode="siamese",
        transform=get_train_transforms(),
        only_building_tiles=True,
    )
    # Pick a damaged tile if present
    idx = 0
    for i, row in enumerate(ds.rows):
        if int(row.get("has_damage", 0)) == 1:
            idx = i
            break

    sample = ds[idx]
    pre_aug = denormalize_image(sample["pre_image"].numpy())
    post_aug = denormalize_image(sample["post_image"].numpy())
    mask_aug = sample["mask"].numpy()
    mask_rgb = mask_to_rgb(mask_aug)

    overlay = post_aug.copy()
    fg = mask_aug > 0
    overlay[fg] = (0.45 * post_aug[fg] + 0.55 * mask_rgb[fg]).astype(np.uint8)

    fig, axes = plt.subplots(1, 4, figsize=(18, 5), dpi=130)
    for ax, (img, title) in zip(
        axes,
        [
            (pre_aug, "Augmented Pre-Image"),
            (post_aug, "Augmented Post-Image"),
            (mask_rgb, "Augmented Mask"),
            (overlay, "Alignment Check Overlay"),
        ],
    ):
        ax.imshow(img)
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.axis("off")

    fig.suptitle(f"Paired Augmentation Alignment Verification: {sample['tile_id']}", fontsize=11)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    default_processed = Path(os.getenv("PROCESSED_DATA_DIR", r"D:\DisasterEye_Data\processed"))
    parser = argparse.ArgumentParser(description="Visualize preprocessed xBD tiles and augmentations.")
    parser.add_argument("--manifest", type=Path, default=default_processed / "manifests" / "train_manifest.csv")
    parser.add_argument("--out-dir", type=Path, default=Path("documentation/preprocessing_visualizations"))
    parser.add_argument("--num-samples", type=int, default=4)
    args = parser.parse_args()

    with args.manifest.open("r", encoding="utf-8", newline="") as f:
        rows = [r for r in csv.DictReader(f) if int(r.get("has_damage", 0)) == 1]

    seen_events: set[str] = set()
    chosen: list[dict[str, str]] = []
    for r in rows:
        if r["disaster"] not in seen_events:
            seen_events.add(r["disaster"])
            chosen.append(r)
            if len(chosen) >= args.num_samples:
                break

    for r in chosen:
        out_file = args.out_dir / f"{r['tile_id']}_tile.png"
        render_tile_panel(r, out_file)
        print(f"Saved {out_file}")

    aug_out = args.out_dir / "paired_augmentation_alignment.png"
    render_augmentation_check(args.manifest, aug_out)
    print(f"Saved {aug_out}")


if __name__ == "__main__":
    main()
