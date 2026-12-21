"""Unit tests for Phase 3 preprocessing, tiling, zero-leakage splitting, and PyTorch Dataset."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from backend.ml.datasets.xbd_dataset import (
    XBDSegmentationDataset,
    build_damage_aware_sampler,
    compute_inverse_frequency_weights,
    get_eval_transforms,
    get_train_transforms,
)
from backend.ml.preprocessing.constants import IGNORE_INDEX, rasterize_xbd_label
from backend.ml.preprocessing.prepare_dataset import (
    discover_pairs,
    process_split,
    stratified_pair_split,
)


def _create_dummy_pair(root: Path, pair_id: str, size: int = 128) -> dict:
    images_dir = root / "images"
    labels_dir = root / "labels"
    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)

    pre = Image.new("RGB", (size, size), color=(80, 100, 120))
    post = Image.new("RGB", (size, size), color=(90, 95, 105))
    pre_path = images_dir / f"{pair_id}_pre_disaster.png"
    post_path = images_dir / f"{pair_id}_post_disaster.png"
    pre.save(pre_path)
    post.save(post_path)

    label_data = {
        "metadata": {
            "disaster": pair_id.rsplit("_", 1)[0],
            "disaster_type": "flooding",
            "gsd": 0.5,
            "sun_elevation": 60.0,
            "off_nadir_angle": 15.0,
            "width": size,
            "height": size,
        },
        "features": {
            "xy": [
                {
                    "properties": {"feature_type": "building", "subtype": "no-damage"},
                    "wkt": "POLYGON ((5 5, 30 5, 30 30, 5 30, 5 5))",
                },
                {
                    "properties": {"feature_type": "building", "subtype": "major-damage"},
                    "wkt": "POLYGON ((70 70, 110 70, 110 110, 70 110, 70 70))",
                },
                {
                    "properties": {"feature_type": "building", "subtype": "un-classified"},
                    "wkt": "POLYGON ((70 5, 100 5, 100 30, 70 30, 70 5))",
                },
            ]
        },
    }
    lbl_path = labels_dir / f"{pair_id}_post_disaster.json"
    lbl_path.write_text(json.dumps(label_data), encoding="utf-8")
    return {"pair_id": pair_id, "disaster": pair_id.rsplit("_", 1)[0], "pre_img": pre_path, "post_img": post_path, "post_lbl": lbl_path}


def test_rasterize_unclassified_maps_to_ignore(tmp_path: Path) -> None:
    pair = _create_dummy_pair(tmp_path / "raw", "event-a_00000001", size=128)
    mask, info = rasterize_xbd_label(pair["post_lbl"], height=128, width=128)
    assert mask.shape == (128, 128)
    assert mask[15, 15] == 1
    assert mask[85, 85] == 3
    assert mask[15, 85] == IGNORE_INDEX
    assert mask[0, 0] == 0
    assert info["invalid_polygons"] == 0


def test_stratified_split_zero_leakage(tmp_path: Path) -> None:
    raw_dir = tmp_path / "train"
    for i in range(10):
        _create_dummy_pair(raw_dir, f"event-a_{i:08d}", size=128)
    for i in range(6):
        _create_dummy_pair(raw_dir, f"event-b_{i:08d}", size=128)

    pairs = discover_pairs(raw_dir)
    tr, va = stratified_pair_split(pairs, val_ratio=0.2, seed=42)
    tr_ids = {p["pair_id"] for p in tr}
    va_ids = {p["pair_id"] for p in va}
    assert len(tr_ids & va_ids) == 0
    assert len(tr) + len(va) == 16
    assert any(p["disaster"] == "event-a" for p in va)
    assert any(p["disaster"] == "event-b" for p in va)


def test_tiling_dataset_and_paired_augmentation(tmp_path: Path) -> None:
    raw_dir = tmp_path / "train"
    _create_dummy_pair(raw_dir, "event-a_00000000", size=128)
    pairs = discover_pairs(raw_dir)

    processed_dir = tmp_path / "processed"
    stats = process_split(pairs, "train", processed_dir, tile_size=64, geotransforms=None, workers=2)
    assert stats["total_tiles"] == 4
    assert stats["tiles_with_buildings"] == 2  # (0,0)=no-dmg, (1,1)=major-dmg; (0,1)=only un-classified, (1,0)=empty
    assert stats["tiles_with_damage"] == 1

    manifest_path = Path(stats["manifest_path"])

    # Test single-image mode (U-Net)
    ds_single = XBDSegmentationDataset(manifest_path, mode="single", transform=get_eval_transforms())
    s0 = ds_single[0]
    assert s0["image"].shape == (3, 64, 64)
    assert s0["mask"].shape == (64, 64)
    assert s0["mask"].dtype == torch.int64

    # Test Siamese paired mode + geometric consistency under train transforms
    ds_siamese = XBDSegmentationDataset(manifest_path, mode="siamese", transform=get_train_transforms())
    s_pair = ds_siamese[3]  # tile r1_c1 containing major-damage (class 3)
    assert s_pair["pre_image"].shape == (3, 64, 64)
    assert s_pair["post_image"].shape == (3, 64, 64)
    assert (s_pair["mask"] == 3).sum().item() > 0

    sampler = build_damage_aware_sampler(ds_siamese)
    assert len(sampler) == 4


def test_compute_inverse_frequency_weights() -> None:
    weights = compute_inverse_frequency_weights([10000, 1000, 100, 100, 50])
    assert len(weights) == 5
    assert weights[0] == 1.0
    assert weights[4] > weights[1] > weights[0]
