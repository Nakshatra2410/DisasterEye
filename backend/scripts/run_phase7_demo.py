"""Run end-to-end Phase 7 damage assessment, overlays, Grad-CAM explainability, and GeoJSON export."""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path

os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")

import cv2
import torch

from backend.ml.datasets.xbd_dataset import get_eval_transforms
from backend.ml.inference.damage_assessor import assess_damage, generate_colored_overlays, save_assessment_panel
from backend.ml.inference.geospatial import buildings_to_geojson, lookup_xview_geotransform
from backend.ml.inference.predict_siamese_unet import load_siamese_checkpoint, predict_paired_images
from backend.ml.inference.predict_unet import load_unet_checkpoint, predict_single_image
from backend.ml.visualization.explainability import compute_model_explainability, save_explainability_figure


def main() -> None:
    default_processed = Path(os.getenv("PROCESSED_DATA_DIR", r"D:\DisasterEye_Data\processed"))
    default_extracted = Path(os.getenv("EXTRACTED_DATA_DIR", r"D:\DisasterEye_Data\extracted"))

    parser = argparse.ArgumentParser(description="Run Phase 7 damage assessment & explainability demo.")
    parser.add_argument("--checkpoint", type=Path, default=Path("model_checkpoints/unet_smoke_test/best_unet.pth"))
    parser.add_argument("--model-kind", type=str, default="unet", choices=["unet", "siamese"])
    parser.add_argument("--test-manifest", type=Path, default=default_processed / "manifests" / "test_manifest.csv")
    parser.add_argument(
        "--geotransforms",
        type=Path,
        default=default_extracted / "geotransforms" / "xview_geotransforms.json",
    )
    parser.add_argument("--out-dir", type=Path, default=Path("documentation/phase7_demo"))
    args = parser.parse_args()

    with args.test_manifest.open("r", encoding="utf-8", newline="") as f:
        row = next(r for r in csv.DictReader(f) if int(r.get("has_damage", 0)) == 1)

    pre_rgb = cv2.cvtColor(cv2.imread(row["pre_path"], cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    post_rgb = cv2.cvtColor(cv2.imread(row["post_path"], cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    gt_mask = cv2.imread(row["mask_path"], cv2.IMREAD_UNCHANGED)
    if gt_mask.ndim == 3:
        gt_mask = gt_mask[:, :, 0]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.model_kind == "unet":
        model, ckpt = load_unet_checkpoint(args.checkpoint, device)
        infer_size = ckpt.get("model_config", {}).get("image_size")
        pred_mask, probs = predict_single_image(model, post_rgb, device, infer_size=infer_size)
    else:
        model, ckpt = load_siamese_checkpoint(args.checkpoint, device)
        infer_size = ckpt.get("model_config", {}).get("image_size")
        pred_mask, probs = predict_paired_images(model, pre_rgb, post_rgb, device, infer_size=infer_size)

    assessment = assess_damage(pred_mask, probs)
    rgba_overlay, _ = generate_colored_overlays(post_rgb, pred_mask)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(args.out_dir / "overlay_rgba.png"), cv2.cvtColor(rgba_overlay, cv2.COLOR_RGBA2BGRA))

    tag = " (Smoke-Test Weights)" if ckpt.get("is_smoke_test") else ""
    save_assessment_panel(
        pre_rgb=pre_rgb,
        post_rgb=post_rgb,
        pred_mask=pred_mask,
        probs=probs,
        assessment=assessment,
        gt_mask=gt_mask,
        out_path=args.out_dir / "assessment_panel.png",
        title=f"Phase 7 Assessment{tag}: {row['tile_id']}",
    )

    transform = get_eval_transforms(image_size=infer_size)
    transformed = transform(image=pre_rgb, image_post=post_rgb)
    pre_t = transformed["image"].unsqueeze(0).to(device)
    post_t = transformed["image_post"].unsqueeze(0).to(device)

    explain_data = compute_model_explainability(
        model=model,
        post_tensor=post_t,
        pre_tensor=pre_t if args.model_kind == "siamese" else None,
    )
    save_explainability_figure(
        post_rgb=post_rgb,
        pre_rgb=pre_rgb if args.model_kind == "siamese" else None,
        explain_data=explain_data,
        out_path=args.out_dir / "explainability_panel.png",
        title=f"Phase 7 Explainability{tag}: {row['tile_id']}",
    )

    # Real georeferencing lookup for parent 1024x1024 xBD tile + quadrant offset
    parent_post_name = f"{row['pair_id']}_post_disaster.png"
    geo_res = lookup_xview_geotransform(parent_post_name, args.geotransforms)
    tile_suffix = row["tile_id"].replace(f"{row['pair_id']}_", "")
    r_idx = int(tile_suffix.split("_")[0][1:])
    c_idx = int(tile_suffix.split("_")[1][1:])
    tile_offset = (c_idx * 512, r_idx * 512)

    geojson = (
        buildings_to_geojson(assessment["buildings"], geo_res[0], geo_res[1], tile_offset_xy=tile_offset)
        if geo_res is not None
        else None
    )

    summary_out = {
        "tile_id": row["tile_id"],
        "model_kind": args.model_kind,
        "is_smoke_test": bool(ckpt.get("is_smoke_test", False)),
        "georeferenced": geojson is not None,
        "geojson_feature_count": len(geojson["features"]) if geojson else 0,
        "assessment": assessment,
        "explainability_target_class": explain_data["target_class_name"],
        "explainability_disclaimer": explain_data["explainability_disclaimer"],
    }
    (args.out_dir / "phase7_summary.json").write_text(json.dumps(summary_out, indent=2), encoding="utf-8")
    if geojson is not None:
        (args.out_dir / "buildings.geojson").write_text(json.dumps(geojson, indent=2), encoding="utf-8")

    print(f"Phase 7 demo saved to {args.out_dir}")
    print(f"Buildings={assessment['total_buildings']}, Affected={assessment['affected_percentage']}%, ManualReview={assessment['manual_review_count']}, Georeferenced={geojson is not None}")


if __name__ == "__main__":
    main()
