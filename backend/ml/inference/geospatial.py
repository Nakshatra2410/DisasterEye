"""Real georeferencing helper: maps pixel building polygons/bboxes to WGS 84 GeoJSON
ONLY when verified geotransform/CRS metadata exists (never fabricates coordinates).
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Any

import rasterio
from affine import Affine
from rasterio.errors import NotGeoreferencedWarning


def lookup_xview_geotransform(
    image_filename: str,
    geotransforms_json: Path | None,
) -> tuple[Affine, str] | None:
    """Look up real affine geotransform and CRS WKT from xview_geotransforms.json."""
    if geotransforms_json is None or not geotransforms_json.exists():
        return None
    data = json.loads(geotransforms_json.read_text(encoding="utf-8"))
    entry = data.get(image_filename)
    if not entry or len(entry) < 2:
        return None
    # GDAL GeoTransform tuple: (x_origin, px_width, row_rot, y_origin, col_rot, px_height)
    gt = entry[0]
    affine = Affine.from_gdal(*gt)
    crs_wkt = str(entry[1])
    return affine, crs_wkt


def extract_geotransform_from_image(image_path: Path) -> tuple[Affine, str] | None:
    """Read embedded GeoTIFF transform & CRS via rasterio if the file is georeferenced."""
    if not image_path.exists():
        return None
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", NotGeoreferencedWarning)
            with rasterio.open(image_path) as src:
                if src.crs is not None and src.transform != Affine.identity():
                    return src.transform, src.crs.to_string()
    except Exception:
        return None
    return None


def buildings_to_geojson(
    buildings: list[dict[str, Any]],
    affine: Affine | None,
    crs_str: str | None = None,
    tile_offset_xy: tuple[int, int] = (0, 0),
) -> dict[str, Any] | None:
    """Transform pixel bounding boxes/centroids into a real WGS 84 GeoJSON FeatureCollection.

    Returns None when no verified affine geotransform is available (never fabricates lat/lon).
    """
    if affine is None:
        return None

    ox, oy = tile_offset_xy
    features: list[dict[str, Any]] = []
    for b in buildings:
        x0, y0, x1, y1 = b["bbox"]
        gx0, gy0 = affine @ (x0 + ox, y0 + oy)
        gx1, gy1 = affine @ (x1 + ox, y1 + oy)
        cx, cy = affine @ (b["centroid"][0] + ox, b["centroid"][1] + oy)

        coords = [
            [
                [float(gx0), float(gy0)],
                [float(gx1), float(gy0)],
                [float(gx1), float(gy1)],
                [float(gx0), float(gy1)],
                [float(gx0), float(gy0)],
            ]
        ]
        features.append(
            {
                "type": "Feature",
                "geometry": {"type": "Polygon", "coordinates": coords},
                "properties": {
                    "building_id": b["building_id"],
                    "damage_label": b["damage_label"],
                    "damage_class_id": b["damage_class_id"],
                    "mean_confidence": b["mean_confidence"],
                    "mean_entropy": b["mean_entropy"],
                    "needs_manual_review": b["needs_manual_review"],
                    "centroid_lon": round(float(cx), 7),
                    "centroid_lat": round(float(cy), 7),
                },
            }
        )

    return {
        "type": "FeatureCollection",
        "crs": crs_str or "EPSG:4326",
        "features": features,
    }
