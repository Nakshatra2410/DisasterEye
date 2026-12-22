"""Reusable held-out test-set evaluator for Baseline U-Net and Siamese U-Net checkpoints."""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any, Literal

os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from backend.ml.datasets.xbd_dataset import XBDSegmentationDataset, get_eval_transforms
from backend.ml.evaluation.metrics import ConfusionMatrixMetrics
from backend.ml.inference.predict_siamese_unet import load_siamese_checkpoint
from backend.ml.inference.predict_unet import load_unet_checkpoint
from backend.ml.preprocessing.constants import IGNORE_INDEX, NUM_CLASSES


def _tile_foreground_iou(pred_mask: np.ndarray, gt_mask: np.ndarray) -> float | None:
    """Compute mean foreground IoU (classes 1..4) for a single tile, or None if no FG ground truth."""
    ious: list[float] = []
    valid = gt_mask != IGNORE_INDEX
    for cls_id in range(1, NUM_CLASSES):
        gt_c = (gt_mask == cls_id) & valid
        if not np.any(gt_c):
            continue
        pred_c = (pred_mask == cls_id) & valid
        inter = float(np.sum(gt_c & pred_c))
        union = float(np.sum(gt_c | pred_c))
        ious.append(inter / union if union > 0 else 0.0)
    if not ious:
        return None
    return float(np.mean(ious))


@torch.no_grad()
def evaluate_checkpoint(
    checkpoint_path: Path,
    model_kind: Literal["unet", "siamese"],
    manifest_path: Path,
    device: torch.device | None = None,
    batch_size: int = 8,
    num_workers: int = 0,
    eval_size: int | None = None,
    max_batches: int | None = None,
    store_tile_records: bool = True,
) -> dict[str, Any]:
    """Evaluate a saved U-Net or Siamese U-Net checkpoint on a manifest split.

    Returns aggregate ConfusionMatrixMetrics, inference latency statistics,
    checkpoint metadata (including is_smoke_test), and optional per-tile scores.
    """
    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if model_kind == "unet":
        model, ckpt = load_unet_checkpoint(checkpoint_path, dev)
        ds_mode: Literal["single", "siamese"] = "single"
    elif model_kind == "siamese":
        model, ckpt = load_siamese_checkpoint(checkpoint_path, dev)
        ds_mode = "siamese"
    else:
        raise ValueError(f"Unsupported model_kind: {model_kind}")

    cfg = ckpt.get("model_config", {})
    target_size = eval_size or cfg.get("image_size")

    ds = XBDSegmentationDataset(
        manifest_path=manifest_path,
        mode=ds_mode,
        transform=get_eval_transforms(image_size=target_size),
        only_building_tiles=False,
    )
    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(dev.type == "cuda"),
    )

    metrics = ConfusionMatrixMetrics(num_classes=NUM_CLASSES, ignore_index=IGNORE_INDEX)
    total_infer_sec = 0.0
    total_tiles = 0
    tile_records: list[dict[str, Any]] = []
    manifest_lookup = {r["tile_id"]: r for r in ds.rows}

    # One warmup forward pass to avoid cold-start overhead skewing latency
    if len(ds) > 0:
        sample0 = ds[0]
        if ds_mode == "single":
            _ = model(sample0["image"].unsqueeze(0).to(dev))
        else:
            _ = model(
                sample0["pre_image"].unsqueeze(0).to(dev),
                sample0["post_image"].unsqueeze(0).to(dev),
            )
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)

    pbar = tqdm(loader, desc=f"Evaluating {model_kind}", leave=False)
    for batch_idx, batch in enumerate(pbar):
        if max_batches is not None and batch_idx >= max_batches:
            break

        masks = batch["mask"].to(dev, non_blocking=True)
        t0 = time.perf_counter()
        if ds_mode == "single":
            logits = model(batch["image"].to(dev, non_blocking=True))
        else:
            logits = model(
                batch["pre_image"].to(dev, non_blocking=True),
                batch["post_image"].to(dev, non_blocking=True),
            )
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        total_infer_sec += time.perf_counter() - t0

        preds = torch.argmax(logits, dim=1)
        metrics.update(preds, masks)

        batch_n = int(masks.shape[0])
        total_tiles += batch_n

        if store_tile_records:
            preds_np = preds.cpu().numpy()
            masks_np = masks.cpu().numpy()
            tile_ids = batch["tile_id"]
            for i, tid in enumerate(tile_ids):
                fg_iou = _tile_foreground_iou(preds_np[i], masks_np[i])
                row_meta = manifest_lookup[tid]
                tile_records.append(
                    {
                        "tile_id": tid,
                        "disaster": row_meta["disaster"],
                        "disaster_type": row_meta["disaster_type"],
                        "has_damage": int(row_meta.get("has_damage", 0)),
                        "pre_path": row_meta["pre_path"],
                        "post_path": row_meta["post_path"],
                        "mask_path": row_meta["mask_path"],
                        "fg_iou": fg_iou,
                        "pred_mask": preds_np[i].astype(np.uint8),
                        "gt_mask": masks_np[i].astype(np.uint8),
                    }
                )

    computed = metrics.compute()
    ms_per_tile = (total_infer_sec * 1000.0 / total_tiles) if total_tiles > 0 else 0.0
    tiles_per_sec = (total_tiles / total_infer_sec) if total_infer_sec > 0 else 0.0

    return {
        "model_kind": model_kind,
        "checkpoint_path": str(checkpoint_path),
        "epoch_trained": int(ckpt.get("epoch", 0)),
        "is_smoke_test": bool(ckpt.get("is_smoke_test", False)),
        "model_config": cfg,
        "device": str(dev),
        "eval_image_size": target_size,
        "tiles_evaluated": total_tiles,
        "total_dataset_tiles": len(ds),
        "is_partial_eval": bool(max_batches is not None and total_tiles < len(ds)),
        "inference_latency": {
            "total_sec": round(total_infer_sec, 4),
            "ms_per_tile": round(ms_per_tile, 2),
            "tiles_per_sec": round(tiles_per_sec, 2),
        },
        "metrics": computed,
        "tile_records": tile_records,
    }
