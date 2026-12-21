"""Canonical class definitions, normalization constants, and polygon rasterization helpers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from shapely import wkt

IGNORE_INDEX: int = 255
NUM_CLASSES: int = 5

SUBTYPE_TO_CLASS_ID: dict[str, int] = {
    "no-damage": 1,
    "minor-damage": 2,
    "major-damage": 3,
    "destroyed": 4,
    "un-classified": IGNORE_INDEX,
}

CLASS_ID_TO_NAME: dict[int, str] = {
    0: "background",
    1: "no-damage",
    2: "minor-damage",
    3: "major-damage",
    4: "destroyed",
    IGNORE_INDEX: "un-classified",
}

# Overlay colors matching project visualization spec
CLASS_ID_TO_RGB: dict[int, tuple[int, int, int]] = {
    0: (15, 23, 42),      # Background: dark slate
    1: (34, 197, 94),     # No damage: Green
    2: (250, 204, 21),    # Minor damage: Yellow
    3: (249, 115, 22),    # Major damage: Orange
    4: (239, 68, 68),     # Destroyed: Red
    IGNORE_INDEX: (148, 163, 184),  # Un-classified: Slate Gray
}

# Standard ImageNet RGB statistics
IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)


def rasterize_xbd_label(
    label_path: Path,
    height: int = 1024,
    width: int = 1024,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Convert xBD JSON pixel-space building polygons into a 5-class (+ ignore=255) mask.

    Painting order ensures severe damage classes are not accidentally overwritten by
    background; valid classes (1..4) and ignore polygons (255) are filled cleanly.
    """
    data = json.loads(label_path.read_text(encoding="utf-8"))
    mask = np.zeros((height, width), dtype=np.uint8)
    polygon_counts: dict[str, int] = {
        "no-damage": 0,
        "minor-damage": 0,
        "major-damage": 0,
        "destroyed": 0,
        "un-classified": 0,
    }
    invalid_polygons = 0

    for feat in data.get("features", {}).get("xy", []):
        subtype = feat.get("properties", {}).get("subtype", "un-classified")
        cls_id = SUBTYPE_TO_CLASS_ID.get(subtype, IGNORE_INDEX)
        polygon_counts[subtype] = polygon_counts.get(subtype, 0) + 1

        try:
            geom = wkt.loads(feat["wkt"])
        except Exception:
            invalid_polygons += 1
            continue

        if geom.is_empty:
            invalid_polygons += 1
            continue

        polys = [geom] if geom.geom_type == "Polygon" else list(getattr(geom, "geoms", []))
        for poly in polys:
            if poly.exterior is None:
                continue
            coords = np.round(np.array(poly.exterior.coords)).astype(np.int32)
            if len(coords) < 3:
                continue
            cv2.fillPoly(mask, [coords], color=int(cls_id))
            # Respect interior holes (courtyards) if present
            for interior in poly.interiors:
                hole_coords = np.round(np.array(interior.coords)).astype(np.int32)
                if len(hole_coords) >= 3:
                    cv2.fillPoly(mask, [hole_coords], color=0)

    metadata = data.get("metadata", {})
    info = {
        "disaster": metadata.get("disaster", "unknown"),
        "disaster_type": metadata.get("disaster_type", "unknown"),
        "gsd": metadata.get("gsd"),
        "sun_elevation": metadata.get("sun_elevation"),
        "off_nadir_angle": metadata.get("off_nadir_angle"),
        "polygon_counts": polygon_counts,
        "invalid_polygons": invalid_polygons,
    }
    return mask, info


def compute_nodata_fraction(image_rgb: np.ndarray) -> float:
    """Return fraction of pure-black (0, 0, 0) swath-border nodata pixels."""
    black_pixels = np.all(image_rgb == 0, axis=-1)
    return float(np.mean(black_pixels))


def mask_to_rgb(mask: np.ndarray) -> np.ndarray:
    """Convert a 2D class-index mask to an RGB visualization array."""
    rgb = np.zeros((*mask.shape, 3), dtype=np.uint8)
    for cls_id, color in CLASS_ID_TO_RGB.items():
        rgb[mask == cls_id] = color
    return rgb


def denormalize_image(tensor_chw: np.ndarray) -> np.ndarray:
    """Invert ImageNet normalization for visualization (expects C, H, W float array)."""
    mean = np.array(IMAGENET_MEAN, dtype=np.float32)[:, None, None]
    std = np.array(IMAGENET_STD, dtype=np.float32)[:, None, None]
    img = (tensor_chw * std + mean) * 255.0
    img = np.clip(img, 0, 255).astype(np.uint8)
    return np.transpose(img, (1, 2, 0))
