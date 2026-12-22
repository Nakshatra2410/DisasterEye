"""Post-processing pipeline: building-region extraction, per-building damage assessment,
uncertainty-based manual review flagging, and colored damage overlays.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

from backend.ml.preprocessing.constants import CLASS_ID_TO_NAME, CLASS_ID_TO_RGB, mask_to_rgb


@dataclass
class BuildingAssessment:
    """Structured damage summary for a single detected building region."""

    building_id: int
    damage_class_id: int
    damage_label: str
    area_pixels: int
    bbox: list[int]          # [x_min, y_min, x_max, y_max]
    centroid: list[float]    # [cx, cy] in pixel space
    mean_confidence: float   # Uncalibrated mean softmax score for assigned class
    mean_entropy: float      # Normalized predictive entropy in [0, 1]
    prob_margin: float       # Top-1 minus top-2 class probability
    needs_manual_review: bool
    review_reason: str | None


def compute_uncertainty_map(probs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-pixel max softmax score and normalized Shannon entropy in [0, 1].

    Note: Softmax scores are uncalibrated model confidence indicators, not calibrated probabilities.
    Args:
        probs: Array of shape (C, H, W) summing to 1 along axis 0.
    Returns:
        max_conf: (H, W) float32 in [0, 1].
        norm_entropy: (H, W) float32 in [0, 1] where 1.0 = maximum class ambiguity.
    """
    clipped = np.clip(probs, 1e-8, 1.0)
    num_classes = clipped.shape[0]
    entropy = -np.sum(clipped * np.log(clipped), axis=0) / np.log(num_classes)
    max_conf = np.max(clipped, axis=0)
    return max_conf.astype(np.float32), np.clip(entropy, 0.0, 1.0).astype(np.float32)


def generate_colored_overlays(
    post_rgb: np.ndarray,
    pred_mask: np.ndarray,
    alpha: float = 0.55,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate both a transparent RGBA overlay and a blended RGB overlay.

    Background pixels (class 0) remain fully transparent (alpha=0) in the RGBA overlay.
    """
    h, w = pred_mask.shape
    mask_rgb = mask_to_rgb(pred_mask)

    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    fg = (pred_mask >= 1) & (pred_mask <= 4)
    rgba[fg, :3] = mask_rgb[fg]
    rgba[fg, 3] = int(round(alpha * 255))

    blended = post_rgb.copy()
    blended[fg] = ((1.0 - alpha) * post_rgb[fg] + alpha * mask_rgb[fg]).astype(np.uint8)
    return rgba, blended


def assess_damage(
    pred_mask: np.ndarray,
    probs: np.ndarray,
    min_building_area_px: int = 25,
    entropy_review_threshold: float = 0.55,
    margin_review_threshold: float = 0.20,
    small_region_review_px: int = 60,
    building_polygons: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Extract building instances, assign damage severities, compute statistics, and flag reviews.

    If `building_polygons` (each with 'coords': list[[x, y]]) is provided, aggregates predictions
    within those footprints; otherwise extracts connected foreground components from `pred_mask > 0`.
    """
    h, w = pred_mask.shape
    max_conf, norm_entropy = compute_uncertainty_map(probs)

    buildings: list[BuildingAssessment] = []
    counts = {
        "no-damage": 0,
        "minor-damage": 0,
        "major-damage": 0,
        "destroyed": 0,
    }

    def _evaluate_region(bid: int, region_mask: np.ndarray, bbox: list[int], centroid: list[float]) -> None:
        area = int(np.sum(region_mask))
        if area == 0:
            return

        # Aggregate foreground class probabilities (indices 1..4) across region pixels
        fg_probs_mean = np.mean(probs[1:5, region_mask], axis=1)  # shape (4,)
        best_fg_idx = int(np.argmax(fg_probs_mean))
        cls_id = best_fg_idx + 1
        label = CLASS_ID_TO_NAME[cls_id]

        # Also inspect full 5-class probabilities for top-2 margin & entropy
        all_probs_mean = np.mean(probs[:, region_mask], axis=1)
        sorted_probs = np.sort(all_probs_mean)[::-1]
        margin = float(sorted_probs[0] - sorted_probs[1]) if len(sorted_probs) > 1 else float(sorted_probs[0])
        region_entropy = float(np.mean(norm_entropy[region_mask]))
        region_conf = float(all_probs_mean[cls_id])

        reasons: list[str] = []
        if region_entropy >= entropy_review_threshold:
            reasons.append(f"high_entropy ({region_entropy:.2f})")
        if margin <= margin_review_threshold:
            reasons.append(f"narrow_class_margin ({margin:.2f})")
        if area < small_region_review_px:
            reasons.append(f"small_footprint ({area}px)")

        needs_review = len(reasons) > 0
        counts[label] += 1
        buildings.append(
            BuildingAssessment(
                building_id=bid,
                damage_class_id=cls_id,
                damage_label=label,
                area_pixels=area,
                bbox=bbox,
                centroid=[round(float(centroid[0]), 2), round(float(centroid[1]), 2)],
                mean_confidence=round(region_conf, 4),
                mean_entropy=round(region_entropy, 4),
                prob_margin=round(margin, 4),
                needs_manual_review=needs_review,
                review_reason=", ".join(reasons) if reasons else None,
            )
        )

    if building_polygons:
        for idx, poly in enumerate(building_polygons, start=1):
            region = np.zeros((h, w), dtype=np.uint8)
            pts = np.round(np.asarray(poly["coords"], dtype=np.float32)).astype(np.int32)
            if len(pts) < 3:
                continue
            cv2.fillPoly(region, [pts], color=1)
            ys, xs = np.where(region > 0)
            if len(xs) == 0:
                continue
            bbox = [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]
            centroid = [float(xs.mean()), float(ys.mean())]
            _evaluate_region(idx, region > 0, bbox, centroid)
    else:
        fg_binary = ((pred_mask >= 1) & (pred_mask <= 4)).astype(np.uint8)
        # Clean isolated 1-2px noise speckles while preserving building shapes
        kernel = np.ones((3, 3), dtype=np.uint8)
        cleaned = cv2.morphologyEx(fg_binary, cv2.MORPH_OPEN, kernel)
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(cleaned, connectivity=8)

        bid = 0
        for comp_id in range(1, num_labels):
            area = int(stats[comp_id, cv2.CC_STAT_AREA])
            if area < min_building_area_px:
                continue
            bid += 1
            x0 = int(stats[comp_id, cv2.CC_STAT_LEFT])
            y0 = int(stats[comp_id, cv2.CC_STAT_TOP])
            bw = int(stats[comp_id, cv2.CC_STAT_WIDTH])
            bh = int(stats[comp_id, cv2.CC_STAT_HEIGHT])
            bbox = [x0, y0, x0 + bw - 1, y0 + bh - 1]
            _evaluate_region(bid, labels == comp_id, bbox, [float(centroids[comp_id][0]), float(centroids[comp_id][1])])

    total_buildings = len(buildings)
    affected = counts["minor-damage"] + counts["major-damage"] + counts["destroyed"]
    affected_pct = round(100.0 * affected / total_buildings, 2) if total_buildings > 0 else 0.0
    review_count = sum(1 for b in buildings if b.needs_manual_review)

    percentages = {
        k: round(100.0 * v / total_buildings, 2) if total_buildings > 0 else 0.0
        for k, v in counts.items()
    }

    return {
        "total_buildings": total_buildings,
        "affected_buildings": affected,
        "affected_percentage": affected_pct,
        "manual_review_count": review_count,
        "counts": counts,
        "percentages": percentages,
        "mean_image_entropy": round(float(np.mean(norm_entropy)), 4),
        "confidence_note": (
            "Confidence and entropy values are uncalibrated softmax indicators used to flag "
            "ambiguous regions for human review, not calibrated probabilities."
        ),
        "buildings": [asdict(b) for b in buildings],
    }


def save_assessment_panel(
    pre_rgb: np.ndarray | None,
    post_rgb: np.ndarray,
    pred_mask: np.ndarray,
    probs: np.ndarray,
    assessment: dict[str, Any],
    out_path: Path,
    gt_mask: np.ndarray | None = None,
    title: str = "DisasterEye Damage Assessment",
) -> None:
    """Save visual comparison: Pre (if available), Post, GT (if available), Pred Mask, Overlay+Review Boxes."""
    _, overlay = generate_colored_overlays(post_rgb, pred_mask, alpha=0.55)
    overlay_annotated = overlay.copy()

    # Draw dashed/cyan outline around buildings flagged for manual inspection
    for b in assessment["buildings"]:
        if b["needs_manual_review"]:
            x0, y0, x1, y1 = b["bbox"]
            cv2.rectangle(overlay_annotated, (x0, y0), (x1, y1), (56, 189, 248), 2)

    _, entropy_map = compute_uncertainty_map(probs)

    panels: list[tuple[np.ndarray, str, str | None]] = []
    if pre_rgb is not None:
        panels.append((pre_rgb, "Pre-Disaster Image", None))
    panels.append((post_rgb, "Post-Disaster Image", None))
    if gt_mask is not None:
        panels.append((mask_to_rgb(gt_mask), "Ground-Truth Mask", None))
    panels.append((mask_to_rgb(pred_mask), "Predicted Damage Mask", None))
    panels.append((overlay_annotated, f"Overlay (Cyan = Manual Review: {assessment['manual_review_count']})", None))
    panels.append((entropy_map, "Predictive Entropy (Uncertainty)", "magma"))

    fig, axes = plt.subplots(1, len(panels), figsize=(4.2 * len(panels), 4.8), dpi=135)
    for ax, (img, label, cmap) in zip(axes, panels):
        ax.imshow(img, cmap=cmap, vmin=0.0 if cmap else None, vmax=1.0 if cmap else None)
        ax.set_title(label, fontsize=9, fontweight="bold")
        ax.axis("off")

    legend_patches = [
        mpatches.Patch(color=np.array(CLASS_ID_TO_RGB[k]) / 255.0, label=CLASS_ID_TO_NAME[k])
        for k in (1, 2, 3, 4)
    ]
    legend_patches.append(mpatches.Patch(edgecolor="#38bdf8", facecolor="none", linewidth=2, label="Manual review"))
    fig.legend(handles=legend_patches, loc="lower center", ncol=5, frameon=True, fontsize=8.5)
    fig.suptitle(
        f"{title} | Buildings: {assessment['total_buildings']} | Affected: {assessment['affected_percentage']}%",
        fontsize=11,
    )
    plt.tight_layout(rect=[0, 0.08, 1, 0.92])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
