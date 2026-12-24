"""Thread-safe PyTorch model manager and inference orchestration service."""

from __future__ import annotations

import json
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from affine import Affine

from backend.app.core.config import Settings
from backend.app.schemas.analysis import ModelAvailability, ModelStatus, ModelType
from backend.ml.datasets.xbd_dataset import get_eval_transforms
from backend.ml.inference.damage_assessor import (
    assess_damage,
    compute_uncertainty_map,
    generate_colored_overlays,
)
from backend.ml.inference.geospatial import buildings_to_geojson
from backend.ml.inference.predict_siamese_unet import load_siamese_checkpoint, predict_paired_images
from backend.ml.inference.predict_unet import load_unet_checkpoint, predict_single_image
from backend.ml.preprocessing.constants import mask_to_rgb
from backend.ml.visualization.explainability import compute_model_explainability, overlay_heatmap_on_rgb


class ModelUnavailableError(RuntimeError):
    """Raised when no usable checkpoint exists for the requested model."""


class ModelManager:
    """Discovers, caches, and executes U-Net and Siamese U-Net checkpoints."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._lock = threading.Lock()
        self._cache: dict[str, tuple[Any, dict[str, Any], Path]] = {}

    def _candidate_paths(self, model_type: ModelType) -> list[Path]:
        ckpt_root = self.settings.checkpoint_dir
        if model_type == "unet":
            return [
                ckpt_root / "unet_baseline" / "best_unet.pth",
                ckpt_root / "unet_smoke_test" / "best_unet.pth",
            ]
        return [
            ckpt_root / "siamese_unet" / "best_siamese_unet.pth",
            ckpt_root / "siamese_smoke_test" / "best_siamese_unet.pth",
        ]

    def resolve_checkpoint(self, model_type: ModelType) -> Path | None:
        for candidate in self._candidate_paths(model_type):
            if candidate.is_file():
                return candidate
        return None

    def get_availability(self, model_type: ModelType) -> ModelAvailability:
        ckpt_path = self.resolve_checkpoint(model_type)
        if ckpt_path is None:
            return ModelAvailability(model_type=model_type, status="unavailable")

        try:
            _, ckpt = self._load_model(model_type, ckpt_path)
            is_smoke = bool(ckpt.get("is_smoke_test", False))
            status_str: ModelStatus = "smoke_test" if is_smoke else "trained"
            return ModelAvailability(
                model_type=model_type,
                status=status_str,
                checkpoint_path=str(ckpt_path),
                epoch_trained=int(ckpt.get("epoch", 0)),
                is_smoke_test=is_smoke,
            )
        except Exception:
            return ModelAvailability(model_type=model_type, status="unavailable", checkpoint_path=str(ckpt_path))

    def _load_model(self, model_type: ModelType, ckpt_path: Path) -> tuple[Any, dict[str, Any]]:
        cache_key = f"{model_type}:{ckpt_path.resolve()}"
        with self._lock:
            if cache_key in self._cache:
                cached_model, cached_ckpt, _ = self._cache[cache_key]
                return cached_model, cached_ckpt

            if model_type == "unet":
                model, ckpt = load_unet_checkpoint(ckpt_path, self.device)
            else:
                model, ckpt = load_siamese_checkpoint(ckpt_path, self.device)
            self._cache[cache_key] = (model, ckpt, ckpt_path)
            return model, ckpt

    def run_analysis(
        self,
        record: dict[str, Any],
        model_type: ModelType = "siamese",
        include_explainability: bool = True,
    ) -> dict[str, Any]:
        """Execute full segmentation, building damage assessment, overlays, and explainability."""
        ckpt_path = self.resolve_checkpoint(model_type)
        if ckpt_path is None:
            raise ModelUnavailableError(
                f"No checkpoint available for '{model_type}'. Expected weights under {self.settings.checkpoint_dir}."
            )

        model, ckpt = self._load_model(model_type, ckpt_path)
        is_smoke = bool(ckpt.get("is_smoke_test", False))
        infer_size = ckpt.get("model_config", {}).get("image_size")

        pre_rgb = cv2.cvtColor(cv2.imread(record["pre_png_path"], cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        post_rgb = cv2.cvtColor(cv2.imread(record["post_png_path"], cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)

        t0 = time.perf_counter()
        if model_type == "unet":
            pred_mask, probs = predict_single_image(model, post_rgb, self.device, infer_size=infer_size)
        else:
            pred_mask, probs = predict_paired_images(model, pre_rgb, post_rgb, self.device, infer_size=infer_size)
        inference_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        assessment = assess_damage(pred_mask, probs)
        rgba_overlay, blended_overlay = generate_colored_overlays(post_rgb, pred_mask, alpha=0.55)
        _, entropy_map = compute_uncertainty_map(probs)

        folder = self.settings.analyses_dir / record["analysis_id"]
        folder.mkdir(parents=True, exist_ok=True)

        mask_rgb = mask_to_rgb(pred_mask)
        cv2.imwrite(str(folder / "pred_mask.png"), cv2.cvtColor(mask_rgb, cv2.COLOR_RGB2BGR))
        cv2.imwrite(str(folder / "overlay_rgba.png"), cv2.cvtColor(rgba_overlay, cv2.COLOR_RGBA2BGRA))
        cv2.imwrite(str(folder / "overlay_blended.png"), cv2.cvtColor(blended_overlay, cv2.COLOR_RGB2BGR))

        entropy_vis = overlay_heatmap_on_rgb(post_rgb, entropy_map, alpha=0.50)
        cv2.imwrite(str(folder / "entropy_map.png"), cv2.cvtColor(entropy_vis, cv2.COLOR_RGB2BGR))

        gradcam_pre_file: str | None = None
        gradcam_post_file: str | None = None
        target_cls_name: str | None = None
        explain_disclaimer: str | None = None

        if include_explainability:
            transform = get_eval_transforms(image_size=infer_size)
            transformed = transform(image=pre_rgb, image_post=post_rgb)
            pre_t = transformed["image"].unsqueeze(0).to(self.device)
            post_t = transformed["image_post"].unsqueeze(0).to(self.device)

            explain_data = compute_model_explainability(
                model=model,
                post_tensor=post_t,
                pre_tensor=pre_t if model_type == "siamese" else None,
            )
            target_cls_name = explain_data["target_class_name"]
            explain_disclaimer = explain_data["explainability_disclaimer"]

            cam_post_vis = overlay_heatmap_on_rgb(post_rgb, explain_data["gradcam_post"], alpha=0.45)
            cv2.imwrite(str(folder / "gradcam_post.png"), cv2.cvtColor(cam_post_vis, cv2.COLOR_RGB2BGR))
            gradcam_post_file = "gradcam_post.png"

            if explain_data["gradcam_pre"] is not None:
                cam_pre_vis = overlay_heatmap_on_rgb(pre_rgb, explain_data["gradcam_pre"], alpha=0.45)
                cv2.imwrite(str(folder / "gradcam_pre.png"), cv2.cvtColor(cam_pre_vis, cv2.COLOR_RGB2BGR))
                gradcam_pre_file = "gradcam_pre.png"

        # Real geospatial mapping ONLY when genuine geotransform metadata exists
        geojson = None
        geo_meta = record.get("geotransform")
        if geo_meta is not None:
            affine = Affine.from_gdal(*geo_meta["gdal"])
            geojson = buildings_to_geojson(assessment["buildings"], affine=affine, crs_str=geo_meta["crs"])
            if geojson is not None:
                (folder / "buildings.geojson").write_text(json.dumps(geojson, indent=2), encoding="utf-8")

        updated = dict(record)
        updated.update(
            {
                "status": "completed",
                "model_type": model_type,
                "model_status": "smoke_test" if is_smoke else "trained",
                "is_smoke_test": is_smoke,
                "model_warning": (
                    "Running with unconverged smoke-test weights for pipeline verification; "
                    "replace with full GPU-trained weights in model_checkpoints/ for accurate damage assessment."
                    if is_smoke
                    else None
                ),
                "inference_time_ms": inference_ms,
                "completed_at": datetime.now(timezone.utc).isoformat(),
                "error_message": None,
                "statistics": {
                    "analysis_id": record["analysis_id"],
                    "total_buildings": assessment["total_buildings"],
                    "affected_buildings": assessment["affected_buildings"],
                    "affected_percentage": assessment["affected_percentage"],
                    "manual_review_count": assessment["manual_review_count"],
                    "counts": assessment["counts"],
                    "percentages": assessment["percentages"],
                    "mean_image_entropy": assessment["mean_image_entropy"],
                    "confidence_note": assessment["confidence_note"],
                },
                "buildings": assessment["buildings"],
                "geojson": geojson,
                "explainability_target_class": target_cls_name,
                "explainability_disclaimer": explain_disclaimer,
                "artifact_files": {
                    "pre_image": "pre.png",
                    "post_image": "post.png",
                    "mask": "pred_mask.png",
                    "overlay_rgba": "overlay_rgba.png",
                    "overlay_blended": "overlay_blended.png",
                    "entropy": "entropy_map.png",
                    "gradcam_pre": gradcam_pre_file,
                    "gradcam_post": gradcam_post_file,
                    "geojson": "buildings.geojson" if geojson is not None else None,
                },
            }
        )
        return updated
