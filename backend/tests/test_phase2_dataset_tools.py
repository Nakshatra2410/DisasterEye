"""Unit tests for Phase 2 xBD extraction, inspection, and visualization utilities."""

from __future__ import annotations

import json
import tarfile
from pathlib import Path

import numpy as np
from PIL import Image

from backend.ml.visualization.visualize_xbd_samples import rasterize_polygons, save_sample_figure
from backend.scripts.extract_xbd import compute_sha1, safe_extract_tar
from backend.scripts.inspect_xbd import inspect_split, parse_image_stem


def test_parse_image_stem() -> None:
    assert parse_image_stem("hurricane-harvey_00000012_pre_disaster.png") == (
        "hurricane-harvey_00000012",
        "pre",
    )
    assert parse_image_stem("mexico-earthquake_00000001_post_disaster.png") == (
        "mexico-earthquake_00000001",
        "post",
    )
    assert parse_image_stem("random.png") is None


def test_inspect_split_and_rasterize(tmp_path: Path) -> None:
    split_dir = tmp_path / "train"
    images_dir = split_dir / "images"
    labels_dir = split_dir / "labels"
    images_dir.mkdir(parents=True)
    labels_dir.mkdir(parents=True)

    pair_id = "sample-event_00000001"
    pre_path = images_dir / f"{pair_id}_pre_disaster.png"
    post_path = images_dir / f"{pair_id}_post_disaster.png"
    Image.new("RGB", (64, 64), color=(100, 120, 140)).save(pre_path)
    Image.new("RGB", (64, 64), color=(90, 80, 70)).save(post_path)

    label_data = {
        "metadata": {
            "img_name": f"{pair_id}_post_disaster.png",
            "width": 64,
            "height": 64,
            "disaster_type": "flooding",
        },
        "features": {
            "xy": [
                {
                    "properties": {"feature_type": "building", "subtype": "no-damage", "uid": "b1"},
                    "wkt": "POLYGON ((5 5, 20 5, 20 20, 5 20, 5 5))",
                },
                {
                    "properties": {"feature_type": "building", "subtype": "destroyed", "uid": "b2"},
                    "wkt": "POLYGON ((30 30, 50 30, 50 50, 30 50, 30 30))",
                },
            ],
            "lng_lat": [],
        },
    }
    lbl_path = labels_dir / f"{pair_id}_post_disaster.json"
    lbl_path.write_text(json.dumps(label_data), encoding="utf-8")

    summary = inspect_split(split_dir, verify_images=True)
    assert summary["complete_image_pairs"] == 1
    assert summary["complete_labeled_pairs"] == 1
    assert summary["damage_class_counts"] == {"no-damage": 1, "destroyed": 1}
    assert summary["invalid_wkt_count"] == 0
    assert summary["dimension_mismatches_count"] == 0

    mask, counts, disaster_type = rasterize_polygons(lbl_path, 64, 64)
    assert disaster_type == "flooding"
    assert counts == {"no-damage": 1, "destroyed": 1}
    assert mask[10, 10] == 1
    assert mask[40, 40] == 4
    assert mask[0, 0] == 0

    out_fig = tmp_path / "vis.png"
    save_sample_figure(pre_path, post_path, lbl_path, out_fig)
    assert out_fig.exists()
    assert out_fig.stat().st_size > 0


def test_safe_extract_tar_and_sha1(tmp_path: Path) -> None:
    src_file = tmp_path / "hello.txt"
    src_file.write_text("disastereye", encoding="utf-8")
    digest = compute_sha1(src_file)
    assert len(digest) == 40

    tar_path = tmp_path / "sample.tar"
    with tarfile.open(tar_path, "w") as tar:
        tar.add(src_file, arcname="nested/hello.txt")

    extract_dir = tmp_path / "out"
    count = safe_extract_tar(tar_path, extract_dir)
    assert count == 1
    assert (extract_dir / "nested" / "hello.txt").read_text(encoding="utf-8") == "disastereye"
