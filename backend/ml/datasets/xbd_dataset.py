"""PyTorch Dataset and paired Albumentations pipeline for single-image and Siamese segmentation."""

from __future__ import annotations

import csv
import os
from pathlib import Path
from typing import Literal

os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")

import albumentations as A
import cv2
import numpy as np
import torch
from albumentations.pytorch import ToTensorV2
from torch.utils.data import Dataset, WeightedRandomSampler

from backend.ml.preprocessing.constants import IMAGENET_MEAN, IMAGENET_STD, NUM_CLASSES


def get_train_transforms(image_size: int | None = None) -> A.Compose:
    """Build geometry-consistent paired augmentations for pre-image, post-image, and mask.

    All spatial transforms apply identically to image (pre), image_post (post), and mask.
    Photometric jitter is intentionally mild so genuine disaster color changes remain clear.
    """
    ops: list[A.BasicTransform] = []
    if image_size is not None:
        ops.append(A.Resize(height=image_size, width=image_size, interpolation=cv2.INTER_LINEAR))

    ops.extend(
        [
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.RandomRotate90(p=0.5),
            A.RandomBrightnessContrast(brightness_limit=0.12, contrast_limit=0.12, p=0.4),
            A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD, max_pixel_value=255.0),
            ToTensorV2(),
        ]
    )
    return A.Compose(
        ops,
        additional_targets={"image_post": "image"},
    )


def get_eval_transforms(image_size: int | None = None) -> A.Compose:
    """Deterministic preprocessing pipeline for validation and test evaluation."""
    ops: list[A.BasicTransform] = []
    if image_size is not None:
        ops.append(A.Resize(height=image_size, width=image_size, interpolation=cv2.INTER_LINEAR))

    ops.extend(
        [
            A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD, max_pixel_value=255.0),
            ToTensorV2(),
        ]
    )
    return A.Compose(
        ops,
        additional_targets={"image_post": "image"},
    )


class XBDSegmentationDataset(Dataset):
    """Dataset reading preprocessed xBD tiles from a CSV manifest.

    Args:
        manifest_path: Path to train_manifest.csv, val_manifest.csv, or test_manifest.csv.
        mode: 'single' returns {'image': post_tensor, 'mask': mask_tensor, ...} for U-Net;
              'siamese' returns {'pre_image': pre_tensor, 'post_image': post_tensor, 'mask': mask_tensor, ...}.
        transform: Albumentations Compose pipeline with additional_targets={'image_post': 'image'}.
        only_building_tiles: If True, filter manifest rows to tiles containing at least one building pixel.
    """

    def __init__(
        self,
        manifest_path: Path | str,
        mode: Literal["single", "siamese"] = "siamese",
        transform: A.Compose | None = None,
        only_building_tiles: bool = False,
    ) -> None:
        self.manifest_path = Path(manifest_path)
        self.mode = mode
        self.transform = transform

        with self.manifest_path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            rows = list(reader)

        if only_building_tiles:
            rows = [r for r in rows if int(r.get("has_buildings", 0)) == 1]

        if not rows:
            raise ValueError(f"No usable rows loaded from manifest: {self.manifest_path}")

        self.rows = rows

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor | str]:
        row = self.rows[idx]

        post_bgr = cv2.imread(row["post_path"], cv2.IMREAD_COLOR)
        if post_bgr is None:
            raise FileNotFoundError(f"Could not read post image: {row['post_path']}")
        post_rgb = cv2.cvtColor(post_bgr, cv2.COLOR_BGR2RGB)

        if self.mode == "siamese":
            pre_bgr = cv2.imread(row["pre_path"], cv2.IMREAD_COLOR)
            if pre_bgr is None:
                raise FileNotFoundError(f"Could not read pre image: {row['pre_path']}")
            pre_rgb = cv2.cvtColor(pre_bgr, cv2.COLOR_BGR2RGB)
        else:
            # Dummy placeholder so the exact same Albumentations signature works uniformly
            pre_rgb = post_rgb

        mask = cv2.imread(row["mask_path"], cv2.IMREAD_UNCHANGED)
        if mask is None:
            raise FileNotFoundError(f"Could not read mask: {row['mask_path']}")
        if mask.ndim == 3:
            mask = mask[:, :, 0]

        if self.transform is not None:
            augmented = self.transform(image=pre_rgb, image_post=post_rgb, mask=mask)
            pre_tensor = augmented["image"]
            post_tensor = augmented["image_post"]
            mask_tensor = augmented["mask"].long()
        else:
            pre_tensor = torch.from_numpy(np.transpose(pre_rgb, (2, 0, 1))).float() / 255.0
            post_tensor = torch.from_numpy(np.transpose(post_rgb, (2, 0, 1))).float() / 255.0
            mask_tensor = torch.from_numpy(mask.astype(np.int64))

        sample: dict[str, torch.Tensor | str] = {
            "mask": mask_tensor,
            "tile_id": row["tile_id"],
            "disaster": row["disaster"],
            "disaster_type": row["disaster_type"],
        }
        if self.mode == "single":
            sample["image"] = post_tensor
        else:
            sample["pre_image"] = pre_tensor
            sample["post_image"] = post_tensor
        return sample


def compute_inverse_frequency_weights(
    pixel_counts: list[int] | np.ndarray,
    smooth_power: float = 0.5,
    max_weight: float = 25.0,
) -> list[float]:
    """Compute smoothed inverse-frequency class weights for classes 0..4 to handle imbalance.

    Using square-root inverse frequency (smooth_power=0.5) prevents tiny minority classes
    (minor/major/destroyed) from exploding gradients while still penalizing missed damage.
    """
    counts = np.asarray(pixel_counts[:NUM_CLASSES], dtype=np.float64)
    counts = np.maximum(counts, 1.0)
    freqs = counts / counts.sum()
    raw_weights = (1.0 / freqs) ** smooth_power
    normalized = raw_weights / raw_weights[0]  # normalize relative to background=1.0
    clipped = np.clip(normalized, 1.0, max_weight)
    return [round(float(w), 4) for w in clipped]


def build_damage_aware_sampler(dataset: XBDSegmentationDataset) -> WeightedRandomSampler:
    """Create a WeightedRandomSampler that oversamples tiles containing damaged buildings."""
    weights: list[float] = []
    for row in dataset.rows:
        has_damage = int(row.get("has_damage", 0)) == 1
        has_buildings = int(row.get("has_buildings", 0)) == 1
        if has_damage:
            weights.append(4.0)
        elif has_buildings:
            weights.append(1.5)
        else:
            weights.append(0.25)
    return WeightedRandomSampler(weights=weights, num_samples=len(weights), replacement=True)
