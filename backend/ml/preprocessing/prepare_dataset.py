"""Full xBD preprocessing pipeline: stratified full-pair splitting, mask rasterization,
512x512 tiling, radiometric/geotransform audit, and manifest generation.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from tqdm import tqdm

from backend.ml.datasets.xbd_dataset import compute_inverse_frequency_weights
from backend.ml.preprocessing.constants import (
    CLASS_ID_TO_NAME,
    IGNORE_INDEX,
    compute_nodata_fraction,
    rasterize_xbd_label,
)


def discover_pairs(split_dir: Path) -> list[dict[str, Any]]:
    """Collect verified pre/post image and post-label triplets in a split directory."""
    images_dir = split_dir / "images"
    labels_dir = split_dir / "labels"
    pairs: list[dict[str, Any]] = []

    for post_lbl in sorted(labels_dir.glob("*_post_disaster.json")):
        pair_id = post_lbl.name[: -len("_post_disaster.json")]
        pre_img = images_dir / f"{pair_id}_pre_disaster.png"
        post_img = images_dir / f"{pair_id}_post_disaster.png"
        if not (pre_img.exists() and post_img.exists()):
            continue
        event = pair_id.rsplit("_", 1)[0]
        pairs.append(
            {
                "pair_id": pair_id,
                "disaster": event,
                "pre_img": pre_img,
                "post_img": post_img,
                "post_lbl": post_lbl,
            }
        )
    return pairs


def stratified_pair_split(
    pairs: list[dict[str, Any]],
    val_ratio: float = 0.15,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Split full 1024x1024 image pairs into train/validation stratified by disaster event.

    Splitting at the parent pair level ensures tiles from the same image never leak across splits.
    """
    by_event: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in pairs:
        by_event[item["disaster"]].append(item)

    rng = random.Random(seed)
    train_pairs: list[dict[str, Any]] = []
    val_pairs: list[dict[str, Any]] = []

    for event in sorted(by_event.keys()):
        group = list(by_event[event])
        rng.shuffle(group)
        n_val = max(1, int(round(len(group) * val_ratio))) if len(group) > 1 else 0
        val_pairs.extend(group[:n_val])
        train_pairs.extend(group[n_val:])

    return train_pairs, val_pairs


def tile_pair(
    item: dict[str, Any],
    split_name: str,
    processed_dir: Path,
    tile_size: int = 512,
    geotransforms: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Load one pre/post pair, rasterize mask, audit alignment/illumination, and write tiles."""
    pre_bgr = cv2.imread(str(item["pre_img"]), cv2.IMREAD_COLOR)
    post_bgr = cv2.imread(str(item["post_img"]), cv2.IMREAD_COLOR)
    if pre_bgr is None or post_bgr is None:
        raise RuntimeError(f"Unreadable image pair: {item['pair_id']}")

    if pre_bgr.shape != post_bgr.shape:
        raise ValueError(f"Pre/post shape mismatch for {item['pair_id']}: {pre_bgr.shape} vs {post_bgr.shape}")

    h, w = post_bgr.shape[:2]
    mask, info = rasterize_xbd_label(item["post_lbl"], height=h, width=w)

    pre_rgb = cv2.cvtColor(pre_bgr, cv2.COLOR_BGR2RGB)
    post_rgb = cv2.cvtColor(post_bgr, cv2.COLOR_BGR2RGB)

    # Audit illumination shift & nodata borders
    pre_mean = float(np.mean(pre_rgb))
    post_mean = float(np.mean(post_rgb))
    illum_diff = abs(post_mean - pre_mean)
    nodata_pre = compute_nodata_fraction(pre_rgb)
    nodata_post = compute_nodata_fraction(post_rgb)

    geo_shift_deg: float | None = None
    if geotransforms is not None:
        pre_geo = geotransforms.get(item["pre_img"].name)
        post_geo = geotransforms.get(item["post_img"].name)
        if pre_geo and post_geo:
            t_pre = pre_geo[0]
            t_post = post_geo[0]
            geo_shift_deg = float(abs(t_pre[0] - t_post[0]) + abs(t_pre[3] - t_post[3]))

    split_dir = processed_dir / split_name
    pre_dir = split_dir / "pre"
    post_dir = split_dir / "post"
    mask_dir = split_dir / "masks"
    pre_dir.mkdir(parents=True, exist_ok=True)
    post_dir.mkdir(parents=True, exist_ok=True)
    mask_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    split_pixel_counts = np.zeros(6, dtype=np.int64)  # indices 0..4 + 5 for ignore_index=255

    n_rows = h // tile_size
    n_cols = w // tile_size
    for r in range(n_rows):
        for c in range(n_cols):
            y0, y1 = r * tile_size, (r + 1) * tile_size
            x0, x1 = c * tile_size, (c + 1) * tile_size

            pre_tile = pre_bgr[y0:y1, x0:x1]
            post_tile = post_bgr[y0:y1, x0:x1]
            mask_tile = mask[y0:y1, x0:x1]

            tile_id = f"{item['pair_id']}_r{r}_c{c}"
            pre_out = pre_dir / f"{tile_id}_pre.png"
            post_out = post_dir / f"{tile_id}_post.png"
            mask_out = mask_dir / f"{tile_id}_mask.png"

            cv2.imwrite(str(pre_out), pre_tile, [cv2.IMWRITE_PNG_COMPRESSION, 1])
            cv2.imwrite(str(post_out), post_tile, [cv2.IMWRITE_PNG_COMPRESSION, 1])
            cv2.imwrite(str(mask_out), mask_tile, [cv2.IMWRITE_PNG_COMPRESSION, 1])

            c_counts = [int(np.sum(mask_tile == cls_id)) for cls_id in (0, 1, 2, 3, 4)]
            c_ignore = int(np.sum(mask_tile == IGNORE_INDEX))
            split_pixel_counts[:5] += c_counts
            split_pixel_counts[5] += c_ignore

            building_pixels = sum(c_counts[1:])
            damage_pixels = sum(c_counts[2:])
            tile_nodata = float(
                max(
                    np.mean(np.all(pre_tile == 0, axis=-1)),
                    np.mean(np.all(post_tile == 0, axis=-1)),
                )
            )

            rows.append(
                {
                    "tile_id": tile_id,
                    "pair_id": item["pair_id"],
                    "split": split_name,
                    "disaster": info["disaster"],
                    "disaster_type": info["disaster_type"],
                    "pre_path": str(pre_out),
                    "post_path": str(post_out),
                    "mask_path": str(mask_out),
                    "px_bg": c_counts[0],
                    "px_no_damage": c_counts[1],
                    "px_minor_damage": c_counts[2],
                    "px_major_damage": c_counts[3],
                    "px_destroyed": c_counts[4],
                    "px_unclassified": c_ignore,
                    "has_buildings": int(building_pixels > 0),
                    "has_damage": int(damage_pixels > 0),
                    "nodata_fraction": round(tile_nodata, 4),
                }
            )

    return {
        "rows": rows,
        "pixel_counts": split_pixel_counts,
        "polygon_counts": info["polygon_counts"],
        "invalid_polygons": info["invalid_polygons"],
        "gsd": info["gsd"],
        "sun_elevation": info["sun_elevation"],
        "off_nadir_angle": info["off_nadir_angle"],
        "illum_diff": illum_diff,
        "nodata_pair": max(nodata_pre, nodata_post),
        "geo_shift_deg": geo_shift_deg,
    }


def write_manifest(rows: list[dict[str, Any]], out_path: Path) -> None:
    """Write tile manifest CSV sorted deterministically by tile_id."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sorted_rows = sorted(rows, key=lambda r: r["tile_id"])
    fieldnames = list(sorted_rows[0].keys())
    with out_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(sorted_rows)


def process_split(
    pairs: list[dict[str, Any]],
    split_name: str,
    processed_dir: Path,
    tile_size: int,
    geotransforms: dict[str, Any] | None,
    workers: int,
) -> dict[str, Any]:
    """Process all pairs in a split concurrently and aggregate statistics."""
    all_rows: list[dict[str, Any]] = []
    total_pixels = np.zeros(6, dtype=np.int64)
    polygon_totals: Counter[str] = Counter()
    invalid_polygons_total = 0
    gsd_vals: list[float] = []
    illum_diffs: list[float] = []
    nodata_pairs = 0
    geo_shifts: list[float] = []

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [
            pool.submit(tile_pair, item, split_name, processed_dir, tile_size, geotransforms)
            for item in pairs
        ]
        for fut in tqdm(as_completed(futures), total=len(futures), desc=f"Tiling {split_name}"):
            res = fut.result()
            all_rows.extend(res["rows"])
            total_pixels += res["pixel_counts"]
            polygon_totals.update(res["polygon_counts"])
            invalid_polygons_total += res["invalid_polygons"]
            if res["gsd"] is not None:
                gsd_vals.append(float(res["gsd"]))
            illum_diffs.append(float(res["illum_diff"]))
            if res["nodata_pair"] > 0.01:
                nodata_pairs += 1
            if res["geo_shift_deg"] is not None:
                geo_shifts.append(float(res["geo_shift_deg"]))

    manifest_name = "val_manifest.csv" if split_name == "validation" else f"{split_name}_manifest.csv"
    manifest_path = processed_dir / "manifests" / manifest_name
    write_manifest(all_rows, manifest_path)

    total_valid_px = int(total_pixels[:5].sum())
    px_dist = {
        CLASS_ID_TO_NAME[i]: {
            "pixels": int(total_pixels[i]),
            "pct_valid": round(100.0 * float(total_pixels[i]) / max(total_valid_px, 1), 4),
        }
        for i in range(5)
    }
    px_dist["un-classified"] = {
        "pixels": int(total_pixels[5]),
        "pct_of_all": round(100.0 * float(total_pixels[5]) / max(int(total_pixels.sum()), 1), 4),
    }

    return {
        "split": split_name,
        "parent_image_pairs": len(pairs),
        "total_tiles": len(all_rows),
        "tiles_with_buildings": sum(r["has_buildings"] for r in all_rows),
        "tiles_with_damage": sum(r["has_damage"] for r in all_rows),
        "empty_tiles": sum(1 - r["has_buildings"] for r in all_rows),
        "manifest_path": str(manifest_path),
        "polygon_counts": dict(polygon_totals),
        "invalid_polygons": invalid_polygons_total,
        "pixel_distribution": px_dist,
        "raw_pixel_counts_0_to_4": [int(x) for x in total_pixels[:5]],
        "audit": {
            "gsd_min": round(min(gsd_vals), 4) if gsd_vals else None,
            "gsd_max": round(max(gsd_vals), 4) if gsd_vals else None,
            "gsd_mean": round(float(np.mean(gsd_vals)), 4) if gsd_vals else None,
            "mean_abs_illum_diff_rgb": round(float(np.mean(illum_diffs)), 2) if illum_diffs else None,
            "pairs_with_gt_1pct_nodata": nodata_pairs,
            "geotransform_origin_shift_zero_count": sum(1 for s in geo_shifts if s < 1e-9),
            "geotransform_origin_shift_nonzero_count": sum(1 for s in geo_shifts if s >= 1e-9),
        },
    }


def main() -> None:
    default_extracted = Path(os.getenv("EXTRACTED_DATA_DIR", r"D:\DisasterEye_Data\extracted"))
    default_processed = Path(os.getenv("PROCESSED_DATA_DIR", r"D:\DisasterEye_Data\processed"))

    parser = argparse.ArgumentParser(description="Preprocess and tile xBD dataset for training/evaluation.")
    parser.add_argument("--extracted-dir", type=Path, default=default_extracted)
    parser.add_argument("--processed-dir", type=Path, default=default_processed)
    parser.add_argument("--tile-size", type=int, default=512)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument(
        "--stats-out",
        type=Path,
        default=Path("documentation/phase3_preprocessing_stats.json"),
    )
    args = parser.parse_args()

    geo_path = args.extracted_dir / "geotransforms" / "xview_geotransforms.json"
    geotransforms = json.loads(geo_path.read_text(encoding="utf-8")) if geo_path.exists() else None

    raw_train_pairs = discover_pairs(args.extracted_dir / "train")
    raw_test_pairs = discover_pairs(args.extracted_dir / "test")

    train_pairs, val_pairs = stratified_pair_split(raw_train_pairs, val_ratio=args.val_ratio, seed=args.seed)

    # Verify zero parent pair overlap
    train_ids = {p["pair_id"] for p in train_pairs}
    val_ids = {p["pair_id"] for p in val_pairs}
    test_ids = {p["pair_id"] for p in raw_test_pairs}
    assert not (train_ids & val_ids), "Leakage detected between train and validation!"
    assert not (train_ids & test_ids), "Leakage detected between train and test!"
    assert not (val_ids & test_ids), "Leakage detected between validation and test!"

    print(
        f"Split summary (parent 1024x1024 pairs): train={len(train_pairs)}, "
        f"validation={len(val_pairs)}, test={len(raw_test_pairs)}"
    )

    train_stats = process_split(
        train_pairs, "train", args.processed_dir, args.tile_size, geotransforms, args.workers
    )
    val_stats = process_split(
        val_pairs, "validation", args.processed_dir, args.tile_size, geotransforms, args.workers
    )
    test_stats = process_split(
        raw_test_pairs, "test", args.processed_dir, args.tile_size, geotransforms, args.workers
    )

    recommended_weights = compute_inverse_frequency_weights(train_stats["raw_pixel_counts_0_to_4"])

    report = {
        "tile_size": args.tile_size,
        "val_ratio": args.val_ratio,
        "seed": args.seed,
        "leakage_verified_zero_overlap": True,
        "recommended_class_weights_0_to_4": recommended_weights,
        "splits": {
            "train": train_stats,
            "validation": val_stats,
            "test": test_stats,
        },
    }

    args.stats_out.parent.mkdir(parents=True, exist_ok=True)
    args.stats_out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nPreprocessing complete! Stats saved to {args.stats_out}")
    print(f"Recommended class weights (0..4): {recommended_weights}")


if __name__ == "__main__":
    main()
