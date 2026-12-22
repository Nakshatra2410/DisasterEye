"""Unit tests for Phase 7 damage assessment, overlays, manual review flags, Grad-CAM, and geospatial."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from backend.ml.architectures.siamese_unet import SiameseUNet
from backend.ml.architectures.unet import UNet
from backend.ml.inference.damage_assessor import (
    assess_damage,
    generate_colored_overlays,
    save_assessment_panel,
)
from backend.ml.inference.geospatial import buildings_to_geojson, lookup_xview_geotransform
from backend.ml.visualization.explainability import compute_model_explainability, save_explainability_figure


def test_assess_damage_buildings_and_manual_review() -> None:
    h, w = 128, 128
    probs = np.zeros((5, h, w), dtype=np.float32)
    probs[0] = 0.98
    probs[1:] = 0.005

    pred_mask = np.zeros((h, w), dtype=np.uint8)

    # Confident intact building (class 1)
    pred_mask[10:35, 10:35] = 1
    probs[:, 10:35, 10:35] = np.array([0.02, 0.92, 0.03, 0.02, 0.01])[:, None, None]

    # Ambiguous destroyed/major building (class 4, narrow margin + high entropy -> manual review)
    pred_mask[60:95, 60:95] = 4
    probs[:, 60:95, 60:95] = np.array([0.05, 0.05, 0.15, 0.36, 0.39])[:, None, None]

    res = assess_damage(pred_mask, probs, min_building_area_px=25)
    assert res["total_buildings"] == 2
    assert res["counts"]["no-damage"] == 1
    assert res["counts"]["destroyed"] == 1
    assert res["affected_buildings"] == 1
    assert res["affected_percentage"] == 50.0
    assert res["manual_review_count"] == 1
    assert res["buildings"][1]["needs_manual_review"] is True

    post_rgb = np.full((h, w, 3), 120, dtype=np.uint8)
    rgba, blended = generate_colored_overlays(post_rgb, pred_mask, alpha=0.5)
    assert rgba.shape == (h, w, 4)
    assert rgba[0, 0, 3] == 0       # background is transparent
    assert rgba[20, 20, 3] > 0      # building is visible
    assert tuple(rgba[20, 20, :3]) == (34, 197, 94)  # green for no-damage
    assert tuple(rgba[75, 75, :3]) == (239, 68, 68)  # red for destroyed
    assert blended.shape == (h, w, 3)


def test_gradcam_unet_and_siamese_and_panels(tmp_path: Path) -> None:
    post_t = torch.randn(1, 3, 64, 64)
    pre_t = torch.randn(1, 3, 64, 64)

    unet = UNet(in_channels=3, num_classes=5, base_channels=8)
    exp_u = compute_model_explainability(unet, post_tensor=post_t)
    assert exp_u["gradcam_pre"] is None
    assert exp_u["gradcam_post"].shape == (64, 64)
    assert 0.0 <= float(exp_u["gradcam_post"].min()) <= float(exp_u["gradcam_post"].max()) <= 1.0

    siam = SiameseUNet(in_channels=3, num_classes=5, base_channels=8, fusion_mode="diff_cat")
    exp_s = compute_model_explainability(siam, post_tensor=post_t, pre_tensor=pre_t)
    assert exp_s["gradcam_pre"] is not None
    assert exp_s["gradcam_pre"].shape == (64, 64)
    assert exp_s["gradcam_post"].shape == (64, 64)

    rgb = np.zeros((64, 64, 3), dtype=np.uint8)
    probs = exp_s["entropy_map"]
    assert probs.shape == (64, 64)

    exp_fig = tmp_path / "explain.png"
    save_explainability_figure(rgb, exp_s, exp_fig, pre_rgb=rgb)
    assert exp_fig.exists()

    # Check assessment panel renders cleanly
    probs_full = np.full((5, 64, 64), 0.2, dtype=np.float32)
    mask = np.zeros((64, 64), dtype=np.uint8)
    mask[10:30, 10:30] = 3
    assessment = assess_damage(mask, probs_full)
    panel_fig = tmp_path / "panel.png"
    save_assessment_panel(rgb, rgb, mask, probs_full, assessment, panel_fig)
    assert panel_fig.exists()


def test_geospatial_real_vs_missing_coords(tmp_path: Path) -> None:
    buildings = [
        {
            "building_id": 1,
            "damage_label": "major-damage",
            "damage_class_id": 3,
            "bbox": [10, 10, 20, 20],
            "centroid": [15.0, 15.0],
            "mean_confidence": 0.8,
            "mean_entropy": 0.2,
            "needs_manual_review": False,
        }
    ]
    # Missing transform -> must return None (never invent coordinates!)
    assert buildings_to_geojson(buildings, affine=None) is None

    geo_json = tmp_path / "xview_geotransforms.json"
    geo_json.write_text(
        json.dumps(
            {
                "sample_post_disaster.png": [
                    [-90.82, 4.5e-6, 0.0, 14.41, 0.0, -4.5e-6],
                    "EPSG:4326",
                ]
            }
        ),
        encoding="utf-8",
    )
    res = lookup_xview_geotransform("sample_post_disaster.png", geo_json)
    assert res is not None
    affine, crs = res
    geojson = buildings_to_geojson(buildings, affine=affine, crs_str=crs, tile_offset_xy=(512, 0))
    assert geojson is not None
    assert geojson["type"] == "FeatureCollection"
    assert len(geojson["features"]) == 1
    assert -91.0 < geojson["features"][0]["properties"]["centroid_lon"] < -90.0
