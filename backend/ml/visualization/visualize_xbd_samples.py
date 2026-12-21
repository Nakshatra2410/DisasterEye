"""Generate 4-panel visual inspections of xBD pre/post images and ground-truth building masks."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import cv2
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from shapely import wkt

DAMAGE_CLASS_MAP: dict[str, int] = {
    "no-damage": 1,
    "minor-damage": 2,
    "major-damage": 3,
    "destroyed": 4,
    "un-classified": 5,
}

# RGB colors matching project convention
CLASS_COLORS_RGB: dict[int, tuple[int, int, int]] = {
    0: (15, 23, 42),      # Background: dark slate
    1: (34, 197, 94),     # No damage: Green
    2: (250, 204, 21),    # Minor damage: Yellow
    3: (249, 115, 22),    # Major damage: Orange
    4: (239, 68, 68),     # Destroyed: Red
    5: (148, 163, 184),   # Un-classified: Slate Gray
}

CLASS_NAMES: dict[int, str] = {
    0: "Background",
    1: "No damage",
    2: "Minor damage",
    3: "Major damage",
    4: "Destroyed",
    5: "Un-classified",
}


def rasterize_polygons(label_path: Path, height: int, width: int) -> tuple[np.ndarray, dict[str, int], str]:
    """Rasterize building polygons from an xBD JSON annotation into a class-index mask."""
    data = json.loads(label_path.read_text(encoding="utf-8"))
    mask = np.zeros((height, width), dtype=np.uint8)
    counts: dict[str, int] = {}
    disaster_type = data.get("metadata", {}).get("disaster_type", "unknown")

    for feat in data.get("features", {}).get("xy", []):
        subtype = feat.get("properties", {}).get("subtype", "un-classified")
        cls_id = DAMAGE_CLASS_MAP.get(subtype, 5)
        counts[subtype] = counts.get(subtype, 0) + 1

        geom = wkt.loads(feat["wkt"])
        if geom.is_empty:
            continue

        polys = [geom] if geom.geom_type == "Polygon" else list(getattr(geom, "geoms", []))
        for poly in polys:
            coords = np.round(np.array(poly.exterior.coords)).astype(np.int32)
            cv2.fillPoly(mask, [coords], color=int(cls_id))

    return mask, counts, disaster_type


def mask_to_rgb(mask: np.ndarray) -> np.ndarray:
    """Convert a 2D class-index mask into an RGB image."""
    rgb = np.zeros((*mask.shape, 3), dtype=np.uint8)
    for cls_id, color in CLASS_COLORS_RGB.items():
        rgb[mask == cls_id] = color
    return rgb


def save_sample_figure(
    pre_img_path: Path,
    post_img_path: Path,
    post_lbl_path: Path,
    output_path: Path,
) -> dict[str, int]:
    """Render and save a 4-panel visualization (pre, post, GT mask, post+overlay)."""
    pre_bgr = cv2.imread(str(pre_img_path))
    post_bgr = cv2.imread(str(post_img_path))
    if pre_bgr is None or post_bgr is None:
        raise RuntimeError(f"Failed to read image pair: {pre_img_path.name}, {post_img_path.name}")

    pre_rgb = cv2.cvtColor(pre_bgr, cv2.COLOR_BGR2RGB)
    post_rgb = cv2.cvtColor(post_bgr, cv2.COLOR_BGR2RGB)
    h, w = post_rgb.shape[:2]

    mask, counts, disaster_type = rasterize_polygons(post_lbl_path, h, w)
    mask_rgb = mask_to_rgb(mask)

    overlay = post_rgb.copy()
    fg = mask > 0
    overlay[fg] = (0.45 * post_rgb[fg] + 0.55 * mask_rgb[fg]).astype(np.uint8)

    fig, axes = plt.subplots(1, 4, figsize=(20, 5.5), dpi=140)
    panels = [
        (pre_rgb, "Pre-Disaster Image"),
        (post_rgb, "Post-Disaster Image"),
        (mask_rgb, "Ground-Truth Mask"),
        (overlay, "Combined Annotated Overlay"),
    ]
    for ax, (img, title) in zip(axes, panels):
        ax.imshow(img)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.axis("off")

    legend_patches = [
        mpatches.Patch(color=np.array(CLASS_COLORS_RGB[k]) / 255.0, label=CLASS_NAMES[k])
        for k in (1, 2, 3, 4, 5)
    ]
    fig.legend(handles=legend_patches, loc="lower center", ncol=5, frameon=True, fontsize=10)
    pair_id = post_img_path.name.replace("_post_disaster.png", "")
    fig.suptitle(f"xBD Sample: {pair_id} | Disaster: {disaster_type} | Buildings: {counts}", fontsize=12)
    plt.tight_layout(rect=[0, 0.08, 1, 0.94])

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return counts


def select_diverse_samples(split_dir: Path, num_samples: int) -> list[tuple[Path, Path, Path]]:
    """Pick samples that span multiple disaster events and contain damaged buildings."""
    labels_dir = split_dir / "labels"
    images_dir = split_dir / "images"
    selected_by_event: dict[str, tuple[Path, Path, Path]] = {}

    for lbl_path in sorted(labels_dir.glob("*_post_disaster.json")):
        pair_id = lbl_path.name[: -len("_post_disaster.json")]
        event = pair_id.rsplit("_", 1)[0]
        if event in selected_by_event:
            continue

        pre_img = images_dir / f"{pair_id}_pre_disaster.png"
        post_img = images_dir / f"{pair_id}_post_disaster.png"
        if not (pre_img.exists() and post_img.exists()):
            continue

        data = json.loads(lbl_path.read_text(encoding="utf-8"))
        subtypes = {f.get("properties", {}).get("subtype") for f in data.get("features", {}).get("xy", [])}
        # Prefer tiles that actually show mixed damage classes
        if subtypes & {"minor-damage", "major-damage", "destroyed"}:
            selected_by_event[event] = (pre_img, post_img, lbl_path)
            if len(selected_by_event) >= num_samples:
                break

    return list(selected_by_event.values())


def main() -> None:
    default_extracted = Path(os.getenv("EXTRACTED_DATA_DIR", r"D:\DisasterEye_Data\extracted"))
    parser = argparse.ArgumentParser(description="Visualize annotated xBD image pairs.")
    parser.add_argument("--split-dir", type=Path, default=default_extracted / "train")
    parser.add_argument("--out-dir", type=Path, default=Path("documentation/sample_visualizations"))
    parser.add_argument("--num-samples", type=int, default=6)
    args = parser.parse_args()

    samples = select_diverse_samples(args.split_dir, args.num_samples)
    if not samples:
        raise RuntimeError(f"No valid annotated damaged samples found in {args.split_dir}")

    for pre_img, post_img, post_lbl in samples:
        pair_id = post_img.name.replace("_post_disaster.png", "")
        out_file = args.out_dir / f"{pair_id}_inspection.png"
        counts = save_sample_figure(pre_img, post_img, post_lbl, out_file)
        print(f"Saved {out_file} -> {counts}")


if __name__ == "__main__":
    main()
