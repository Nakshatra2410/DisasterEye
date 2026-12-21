"""Inspect extracted xBD dataset splits, JSON schemas, image pairs, and geotransforms."""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from PIL import Image
from shapely import wkt


def find_split_dirs(extracted_dir: Path) -> list[Path]:
    """Discover split directories containing images/ (and optionally labels/)."""
    splits: list[Path] = []
    for candidate in sorted(extracted_dir.iterdir()):
        if candidate.is_dir() and (candidate / "images").is_dir():
            splits.append(candidate)
    return splits


def parse_image_stem(filename: str) -> tuple[str, str] | None:
    """Split '<event>_<tile_id>_pre_disaster.png' into ('<event>_<tile_id>', 'pre'|'post')."""
    if filename.endswith("_pre_disaster.png"):
        return filename[: -len("_pre_disaster.png")], "pre"
    if filename.endswith("_post_disaster.png"):
        return filename[: -len("_post_disaster.png")], "post"
    return None


def inspect_split(split_dir: Path, verify_images: bool = True, max_image_checks: int | None = None) -> dict[str, Any]:
    """Validate pairing, image readability, JSON structure, polygons, and damage distributions."""
    images_dir = split_dir / "images"
    labels_dir = split_dir / "labels"

    image_files = sorted(images_dir.glob("*.png"))
    label_files = sorted(labels_dir.glob("*.json")) if labels_dir.is_dir() else []

    pairs: dict[str, dict[str, Path | None]] = defaultdict(
        lambda: {"pre_img": None, "post_img": None, "pre_lbl": None, "post_lbl": None}
    )
    unrecognized_images: list[str] = []

    for img_path in image_files:
        parsed = parse_image_stem(img_path.name)
        if parsed is None:
            unrecognized_images.append(img_path.name)
            continue
        pair_id, phase = parsed
        pairs[pair_id][f"{phase}_img"] = img_path

    for lbl_path in label_files:
        if lbl_path.name.endswith("_pre_disaster.json"):
            pair_id = lbl_path.name[: -len("_pre_disaster.json")]
            pairs[pair_id]["pre_lbl"] = lbl_path
        elif lbl_path.name.endswith("_post_disaster.json"):
            pair_id = lbl_path.name[: -len("_post_disaster.json")]
            pairs[pair_id]["post_lbl"] = lbl_path

    complete_img_pairs = 0
    complete_labeled_pairs = 0
    missing_pre_img = 0
    missing_post_img = 0
    missing_post_lbl = 0

    disaster_counts: Counter[str] = Counter()
    disaster_type_counts: Counter[str] = Counter()
    damage_counts: Counter[str] = Counter()
    feature_type_counts: Counter[str] = Counter()
    image_dimensions: Counter[str] = Counter()
    invalid_wkt_count = 0
    empty_post_label_tiles = 0
    corrupt_images: list[str] = []
    dimension_mismatches: list[str] = []
    sample_json_schema: dict[str, Any] | None = None

    checked_images = 0
    for pair_id, entry in sorted(pairs.items()):
        pre_img = entry["pre_img"]
        post_img = entry["post_img"]
        post_lbl = entry["post_lbl"]

        if pre_img is None:
            missing_pre_img += 1
        if post_img is None:
            missing_post_img += 1
        if pre_img is not None and post_img is not None:
            complete_img_pairs += 1
        if post_lbl is None:
            missing_post_lbl += 1
        if pre_img is not None and post_img is not None and post_lbl is not None:
            complete_labeled_pairs += 1

        event_name = pair_id.rsplit("_", 1)[0]
        disaster_counts[event_name] += 1

        img_w = img_h = None
        if verify_images and (max_image_checks is None or checked_images < max_image_checks):
            for img_p in (pre_img, post_img):
                if img_p is None:
                    continue
                try:
                    with Image.open(img_p) as im:
                        w, h = im.size
                        image_dimensions[f"{w}x{h} ({im.mode})"] += 1
                        img_w, img_h = w, h
                except Exception as exc:
                    corrupt_images.append(f"{img_p.name}: {exc}")
                checked_images += 1

        if post_lbl is not None:
            data = json.loads(post_lbl.read_text(encoding="utf-8"))
            if sample_json_schema is None:
                sample_json_schema = {
                    "top_level_keys": list(data.keys()),
                    "metadata": data.get("metadata", {}),
                    "features_keys": list(data.get("features", {}).keys()),
                    "sample_xy_feature": (data.get("features", {}).get("xy") or [None])[0],
                    "sample_lng_lat_feature": (data.get("features", {}).get("lng_lat") or [None])[0],
                }

            meta = data.get("metadata", {})
            disaster_type = meta.get("disaster_type", "unknown")
            disaster_type_counts[disaster_type] += 1

            meta_w = meta.get("width")
            meta_h = meta.get("height")
            if img_w is not None and meta_w is not None and (img_w != meta_w or img_h != meta_h):
                dimension_mismatches.append(f"{post_lbl.name}: img=({img_w},{img_h}) meta=({meta_w},{meta_h})")

            xy_features = data.get("features", {}).get("xy", [])
            if not xy_features:
                empty_post_label_tiles += 1

            for feat in xy_features:
                props = feat.get("properties", {})
                feature_type_counts[props.get("feature_type", "missing")] += 1
                damage_counts[props.get("subtype", "missing")] += 1
                wkt_str = feat.get("wkt", "")
                try:
                    geom = wkt.loads(wkt_str)
                    if geom.is_empty:
                        invalid_wkt_count += 1
                except Exception:
                    invalid_wkt_count += 1

    return {
        "split": split_dir.name,
        "total_png_files": len(image_files),
        "total_json_files": len(label_files),
        "unique_pair_ids": len(pairs),
        "complete_image_pairs": complete_img_pairs,
        "complete_labeled_pairs": complete_labeled_pairs,
        "missing_pre_img": missing_pre_img,
        "missing_post_img": missing_post_img,
        "missing_post_lbl": missing_post_lbl,
        "unrecognized_images": unrecognized_images[:10],
        "image_dimensions_checked": dict(image_dimensions),
        "corrupt_images_count": len(corrupt_images),
        "corrupt_images_sample": corrupt_images[:10],
        "dimension_mismatches_count": len(dimension_mismatches),
        "disaster_events": dict(sorted(disaster_counts.items())),
        "disaster_types": dict(sorted(disaster_type_counts.items())),
        "damage_class_counts": dict(damage_counts),
        "feature_type_counts": dict(feature_type_counts),
        "empty_post_label_tiles": empty_post_label_tiles,
        "invalid_wkt_count": invalid_wkt_count,
        "sample_json_schema": sample_json_schema,
    }


def inspect_geotransforms(extracted_dir: Path) -> dict[str, Any]:
    """Inspect extracted xview_geotransforms JSON files if present."""
    geo_dir = extracted_dir / "geotransforms"
    if not geo_dir.exists():
        return {"found": False}

    json_files = sorted(geo_dir.rglob("*.json"))
    if not json_files:
        return {"found": False, "dir_entries": [p.name for p in geo_dir.iterdir()]}

    summary: dict[str, Any] = {"found": True, "files": []}
    for jf in json_files:
        data = json.loads(jf.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            sample_keys = list(data.keys())[:3]
            summary["files"].append(
                {
                    "name": jf.name,
                    "entry_count": len(data),
                    "sample": {k: data[k] for k in sample_keys},
                }
            )
        elif isinstance(data, list):
            summary["files"].append(
                {
                    "name": jf.name,
                    "entry_count": len(data),
                    "sample": data[:2],
                }
            )
    return summary


def main() -> None:
    default_extracted = Path(os.getenv("EXTRACTED_DATA_DIR", r"D:\DisasterEye_Data\extracted"))
    parser = argparse.ArgumentParser(description="Inspect extracted xBD dataset.")
    parser.add_argument("--extracted-dir", type=Path, default=default_extracted)
    parser.add_argument(
        "--out-report",
        type=Path,
        default=Path("documentation/phase2_dataset_inspection.json"),
    )
    parser.add_argument("--max-image-checks", type=int, default=None, help="Limit image header opens for speed")
    args = parser.parse_args()

    if not args.extracted_dir.exists():
        raise FileNotFoundError(f"Extracted directory not found: {args.extracted_dir}")

    splits = find_split_dirs(args.extracted_dir)
    if not splits:
        raise FileNotFoundError(f"No split folders with images/ found inside {args.extracted_dir}")

    report: dict[str, Any] = {
        "extracted_dir": str(args.extracted_dir),
        "splits": [],
        "geotransforms": inspect_geotransforms(args.extracted_dir),
    }

    for split_dir in splits:
        print(f"Inspecting split: {split_dir.name} ...")
        split_summary = inspect_split(split_dir, verify_images=True, max_image_checks=args.max_image_checks)
        report["splits"].append(split_summary)
        print(
            f"  PNGs={split_summary['total_png_files']}, JSONs={split_summary['total_json_files']}, "
            f"Complete pairs={split_summary['complete_image_pairs']}, "
            f"Labeled pairs={split_summary['complete_labeled_pairs']}"
        )
        print(f"  Damage classes: {split_summary['damage_class_counts']}")
        print(f"  Disaster events ({len(split_summary['disaster_events'])}): {list(split_summary['disaster_events'].keys())}")

    args.out_report.parent.mkdir(parents=True, exist_ok=True)
    args.out_report.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved inspection report to {args.out_report}")


if __name__ == "__main__":
    main()
