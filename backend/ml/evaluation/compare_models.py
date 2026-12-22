"""Compare Baseline U-Net vs. Siamese U-Net on a consistent held-out test set.

Generates comparison tables, normalized confusion matrices, per-class IoU/F1 charts,
training curve overlays, qualitative best/worst prediction figures, and Markdown/JSON reports.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import torch

from backend.ml.evaluation.evaluate_checkpoint import evaluate_checkpoint
from backend.ml.preprocessing.constants import CLASS_ID_TO_NAME, CLASS_ID_TO_RGB, mask_to_rgb

CLASS_ORDER = ["background", "no-damage", "minor-damage", "major-damage", "destroyed"]


def plot_metric_comparison(
    unet_res: dict[str, Any],
    siamese_res: dict[str, Any],
    metric_key: str,
    title: str,
    out_path: Path,
) -> None:
    """Create a grouped bar chart comparing per-class IoU or F1 for U-Net vs. Siamese U-Net."""
    unet_vals = [unet_res["metrics"]["per_class"][c][metric_key] for c in CLASS_ORDER]
    siam_vals = [siamese_res["metrics"]["per_class"][c][metric_key] for c in CLASS_ORDER]

    x = np.arange(len(CLASS_ORDER))
    width = 0.36

    fig, ax = plt.subplots(figsize=(10, 5), dpi=140)
    b1 = ax.bar(x - width / 2, unet_vals, width, label="Baseline U-Net", color="#38bdf8")
    b2 = ax.bar(x + width / 2, siam_vals, width, label="Siamese U-Net", color="#f97316")

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.3f}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(CLASS_ORDER, fontsize=10)
    ax.set_ylim(0.0, 1.08)
    ax.set_ylabel(metric_key.upper(), fontsize=10)
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.grid(axis="y", alpha=0.3)
    ax.legend()

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_confusion_matrices(
    unet_res: dict[str, Any],
    siamese_res: dict[str, Any],
    out_path: Path,
    subtitle: str = "",
) -> None:
    """Plot row-normalized (%) 5x5 confusion matrices side by side."""
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.8), dpi=140)
    fig.subplots_adjust(wspace=0.38, right=0.88)

    for idx, (ax, res, name) in enumerate(zip(axes, [unet_res, siamese_res], ["Baseline U-Net", "Siamese U-Net"])):
        cm = np.array(res["metrics"]["confusion_matrix"], dtype=np.float64)
        row_sums = cm.sum(axis=1, keepdims=True)
        norm_cm = np.divide(cm, np.maximum(row_sums, 1.0)) * 100.0

        im = ax.imshow(norm_cm, cmap="Blues", vmin=0.0, vmax=100.0)
        ax.set_xticks(np.arange(len(CLASS_ORDER)))
        ax.set_yticks(np.arange(len(CLASS_ORDER)))
        ax.set_xticklabels(CLASS_ORDER, rotation=30, ha="right", fontsize=9)
        ax.set_yticklabels(CLASS_ORDER, fontsize=9)
        ax.set_xlabel("Predicted Class", fontsize=10)
        if idx == 0:
            ax.set_ylabel("True Class", fontsize=10)
        ax.set_title(f"{name} (Row-Normalized %)", fontsize=11, fontweight="bold")

        for i in range(norm_cm.shape[0]):
            for j in range(norm_cm.shape[1]):
                val = norm_cm[i, j]
                color = "white" if val > 50.0 else "black"
                ax.text(j, i, f"{val:.1f}%", ha="center", va="center", color=color, fontsize=8)

    cbar_ax = fig.add_axes([0.91, 0.16, 0.018, 0.68])
    fig.colorbar(im, cax=cbar_ax, label="Row Recall (%)")
    if subtitle:
        fig.suptitle(subtitle, fontsize=12, fontweight="bold", y=0.98)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_training_history_comparison(
    unet_history_path: Path | None,
    siamese_history_path: Path | None,
    out_path: Path,
) -> bool:
    """Plot validation loss and foreground mIoU progression if history JSONs exist."""
    histories: list[tuple[str, list[dict[str, Any]], str]] = []
    if unet_history_path and unet_history_path.exists():
        data = json.loads(unet_history_path.read_text(encoding="utf-8"))
        histories.append(("Baseline U-Net", data.get("epochs", []), "#38bdf8"))
    if siamese_history_path and siamese_history_path.exists():
        data = json.loads(siamese_history_path.read_text(encoding="utf-8"))
        histories.append(("Siamese U-Net", data.get("epochs", []), "#f97316"))

    if not histories:
        return False

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5), dpi=140)
    for label, epochs, color in histories:
        if not epochs:
            continue
        xs = [e["epoch"] for e in epochs]
        ax1.plot(xs, [e["val_loss"] for e in epochs], marker="o", label=f"{label} Val Loss", color=color)
        ax1.plot(xs, [e["train_loss"] for e in epochs], linestyle="--", alpha=0.6, label=f"{label} Train Loss", color=color)
        ax2.plot(xs, [e["val_foreground_mean_iou"] for e in epochs], marker="s", label=f"{label} Val FG mIoU", color=color)

    ax1.set_title("Training & Validation Loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=8)

    ax2.set_title("Validation Foreground mIoU (Classes 1–4)")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("FG mIoU")
    ax2.set_ylim(0.0, 1.0)
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=8)

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return True


def save_qualitative_comparison_examples(
    unet_res: dict[str, Any],
    siamese_res: dict[str, Any],
    out_dir: Path,
    num_examples: int = 2,
) -> dict[str, list[str]]:
    """Render side-by-side 5-panel figures for best and worst damaged test tiles."""
    unet_map = {r["tile_id"]: r for r in unet_res["tile_records"]}
    siam_map = {r["tile_id"]: r for r in siamese_res["tile_records"]}

    common_damaged = []
    for tid, s_rec in siam_map.items():
        if tid in unet_map and s_rec["has_damage"] == 1 and s_rec["fg_iou"] is not None:
            u_rec = unet_map[tid]
            avg_iou = 0.5 * (float(s_rec["fg_iou"]) + float(u_rec["fg_iou"] or 0.0))
            common_damaged.append((avg_iou, tid, u_rec, s_rec))

    if not common_damaged:
        return {"best": [], "worst": []}

    common_damaged.sort(key=lambda item: item[0], reverse=True)
    best_items = common_damaged[:num_examples]
    worst_items = list(reversed(common_damaged[-num_examples:]))

    saved: dict[str, list[str]] = {"best": [], "worst": []}
    for category, items in [("best", best_items), ("worst", worst_items)]:
        for idx, (avg_iou, tid, u_rec, s_rec) in enumerate(items):
            pre_rgb = cv2.cvtColor(cv2.imread(u_rec["pre_path"], cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
            post_rgb = cv2.cvtColor(cv2.imread(u_rec["post_path"], cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)

            gt_vis = mask_to_rgb(u_rec["gt_mask"])
            u_vis = mask_to_rgb(u_rec["pred_mask"])
            s_vis = mask_to_rgb(s_rec["pred_mask"])

            # Resize pre/post to match prediction dimensions if eval_image_size != 512
            ph, pw = u_rec["pred_mask"].shape
            if pre_rgb.shape[:2] != (ph, pw):
                pre_rgb = cv2.resize(pre_rgb, (pw, ph), interpolation=cv2.INTER_LINEAR)
                post_rgb = cv2.resize(post_rgb, (pw, ph), interpolation=cv2.INTER_LINEAR)

            fig, axes = plt.subplots(1, 5, figsize=(21, 4.8), dpi=130)
            panels = [
                (pre_rgb, "Pre-Disaster"),
                (post_rgb, "Post-Disaster"),
                (gt_vis, "Ground Truth"),
                (u_vis, f"U-Net (FG IoU={u_rec['fg_iou']:.3f})"),
                (s_vis, f"Siamese (FG IoU={s_rec['fg_iou']:.3f})"),
            ]
            for ax, (img, label) in zip(axes, panels):
                ax.imshow(img)
                ax.set_title(label, fontsize=9.5, fontweight="bold")
                ax.axis("off")

            legend_patches = [
                mpatches.Patch(color=np.array(CLASS_ID_TO_RGB[k]) / 255.0, label=CLASS_ID_TO_NAME[k])
                for k in (1, 2, 3, 4)
            ]
            fig.legend(handles=legend_patches, loc="lower center", ncol=4, frameon=True, fontsize=9)
            fig.suptitle(f"{category.upper()} Example: {tid} ({u_rec['disaster_type']})", fontsize=11)
            plt.tight_layout(rect=[0, 0.08, 1, 0.93])

            out_file = out_dir / f"example_predictions_{category}_{idx}.png"
            out_file.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(out_file, bbox_inches="tight")
            plt.close(fig)
            saved[category].append(str(out_file))

    return saved


def write_markdown_report(
    unet_res: dict[str, Any],
    siamese_res: dict[str, Any],
    charts: dict[str, Any],
    out_md: Path,
) -> None:
    """Write a complete, honest Phase 6 comparison Markdown report."""
    is_smoke = unet_res["is_smoke_test"] or siamese_res["is_smoke_test"]
    is_partial = unet_res["is_partial_eval"] or siamese_res["is_partial_eval"]

    lines: list[str] = ["# Phase 6 Model Evaluation & Comparison Report — DisasterEye", ""]

    if is_smoke or is_partial:
        lines.extend(
            [
                "> [!WARNING]",
                "> **PRELIMINARY VERIFICATION RUN:** One or both checkpoints are tagged `is_smoke_test=true` "
                f"and/or evaluated on a partial subset (`{unet_res['tiles_evaluated']}/{unet_res['total_dataset_tiles']}` tiles). "
                "Do **not** cite these preliminary numbers as final research conclusions—re-run without `--max-batches` "
                "once full 25-epoch GPU checkpoints (`best_unet.pth` and `best_siamese_unet.pth`) are placed in `model_checkpoints/`.",
                "",
            ]
        )

    um = unet_res["metrics"]
    sm = siamese_res["metrics"]
    ul = unet_res["inference_latency"]
    sl = siamese_res["inference_latency"]

    lines.extend(
        [
            "## 1. Overall Held-Out Test Comparison",
            "",
            f"- **Test Manifest:** `{unet_res['tiles_evaluated']}` / `{unet_res['total_dataset_tiles']}` tiles evaluated on `{unet_res['device']}` at `{unet_res['eval_image_size']}`px.",
            "",
            "| Metric | Baseline U-Net (Single-Image) | Siamese U-Net (Pre+Post) | Delta (Siamese − U-Net) |",
            "| :--- | :---: | :---: | :---: |",
            f"| Epochs Trained | {unet_res['epoch_trained']} | {siamese_res['epoch_trained']} | — |",
            f"| Mean IoU (All 5 Classes) | {um['mean_iou']:.4f} | {sm['mean_iou']:.4f} | {sm['mean_iou'] - um['mean_iou']:+.4f} |",
            f"| **Foreground Mean IoU (1–4)** | **{um['foreground_mean_iou']:.4f}** | **{sm['foreground_mean_iou']:.4f}** | **{sm['foreground_mean_iou'] - um['foreground_mean_iou']:+.4f}** |",
            f"| Macro F1 (All 5 Classes) | {um['macro_f1']:.4f} | {sm['macro_f1']:.4f} | {sm['macro_f1'] - um['macro_f1']:+.4f} |",
            f"| **Foreground Macro F1 (1–4)** | **{um['foreground_macro_f1']:.4f}** | **{sm['foreground_macro_f1']:.4f}** | **{sm['foreground_macro_f1'] - um['foreground_macro_f1']:+.4f}** |",
            f"| Overall Pixel Accuracy | {um['pixel_accuracy']:.4f} | {sm['pixel_accuracy']:.4f} | {sm['pixel_accuracy'] - um['pixel_accuracy']:+.4f} |",
            f"| Inference Latency (ms / tile) | {ul['ms_per_tile']:.2f} ms | {sl['ms_per_tile']:.2f} ms | {sl['ms_per_tile'] - ul['ms_per_tile']:+.2f} ms |",
            f"| Throughput (tiles / sec) | {ul['tiles_per_sec']:.2f} | {sl['tiles_per_sec']:.2f} | {sl['tiles_per_sec'] - ul['tiles_per_sec']:+.2f} |",
            "",
            "## 2. Per-Class Performance Breakdown",
            "",
            "| Class | U-Net IoU | Siamese IoU | U-Net Precision | Siamese Precision | U-Net Recall | Siamese Recall | U-Net F1 | Siamese F1 |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )

    for cls_name in CLASS_ORDER:
        uc = um["per_class"][cls_name]
        sc = sm["per_class"][cls_name]
        lines.append(
            f"| `{cls_name}` | {uc['iou']:.4f} | {sc['iou']:.4f} | "
            f"{uc['precision']:.4f} | {sc['precision']:.4f} | "
            f"{uc['recall']:.4f} | {sc['recall']:.4f} | "
            f"{uc['f1']:.4f} | {sc['f1']:.4f} |"
        )

    lines.extend(
        [
            "",
            "## 3. Generated Artifacts",
            "",
            f"- Per-Class IoU Chart: `{charts['iou_chart']}`",
            f"- Per-Class F1 Chart: `{charts['f1_chart']}`",
            f"- Confusion Matrices: `{charts['confusion_chart']}`",
        ]
    )
    if charts.get("training_chart"):
        lines.append(f"- Training Curves: `{charts['training_chart']}`")
    if charts.get("qualitative", {}).get("best"):
        lines.append(f"- Best Example Predictions: `{charts['qualitative']['best']}`")
    if charts.get("qualitative", {}).get("worst"):
        lines.append(f"- Worst / Error Examples: `{charts['qualitative']['worst']}`")

    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_comparison(
    unet_ckpt: Path,
    siamese_ckpt: Path,
    test_manifest: Path,
    charts_dir: Path,
    out_json: Path,
    out_md: Path,
    unet_history: Path | None = None,
    siamese_history: Path | None = None,
    batch_size: int = 8,
    num_workers: int = 0,
    eval_size: int | None = None,
    max_batches: int | None = None,
    num_examples: int = 2,
) -> dict[str, Any]:
    """Run full held-out comparison across both models and emit all charts and reports."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    unet_res = evaluate_checkpoint(
        checkpoint_path=unet_ckpt,
        model_kind="unet",
        manifest_path=test_manifest,
        device=device,
        batch_size=batch_size,
        num_workers=num_workers,
        eval_size=eval_size,
        max_batches=max_batches,
        store_tile_records=True,
    )
    siamese_res = evaluate_checkpoint(
        checkpoint_path=siamese_ckpt,
        model_kind="siamese",
        manifest_path=test_manifest,
        device=device,
        batch_size=batch_size,
        num_workers=num_workers,
        eval_size=eval_size,
        max_batches=max_batches,
        store_tile_records=True,
    )

    tag_suffix = " (Smoke-Test Weights)" if (unet_res["is_smoke_test"] or siamese_res["is_smoke_test"]) else ""

    iou_chart = charts_dir / "per_class_iou_comparison.png"
    f1_chart = charts_dir / "per_class_f1_comparison.png"
    cm_chart = charts_dir / "confusion_matrices.png"
    curves_chart = charts_dir / "training_curves_comparison.png"

    plot_metric_comparison(
        unet_res, siamese_res, "iou", f"Per-Class IoU: U-Net vs. Siamese U-Net{tag_suffix}", iou_chart
    )
    plot_metric_comparison(
        unet_res, siamese_res, "f1", f"Per-Class F1-Score: U-Net vs. Siamese U-Net{tag_suffix}", f1_chart
    )
    plot_confusion_matrices(unet_res, siamese_res, cm_chart, subtitle=f"Confusion Matrices{tag_suffix}")

    u_hist = unet_history or (unet_ckpt.parent / "unet_history.json")
    s_hist = siamese_history or (siamese_ckpt.parent / "siamese_unet_history.json")
    has_curves = plot_training_history_comparison(u_hist, s_hist, curves_chart)

    qualitative = save_qualitative_comparison_examples(unet_res, siamese_res, charts_dir, num_examples=num_examples)

    charts_meta = {
        "iou_chart": str(iou_chart),
        "f1_chart": str(f1_chart),
        "confusion_chart": str(cm_chart),
        "training_chart": str(curves_chart) if has_curves else None,
        "qualitative": qualitative,
    }

    write_markdown_report(unet_res, siamese_res, charts_meta, out_md)

    # Strip large numpy arrays before serializing JSON
    def _strip(res: dict[str, Any]) -> dict[str, Any]:
        clean = {k: v for k, v in res.items() if k != "tile_records"}
        return clean

    summary = {
        "unet": _strip(unet_res),
        "siamese_unet": _strip(siamese_res),
        "charts": charts_meta,
        "report_md": str(out_md),
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    default_processed = Path(os.getenv("PROCESSED_DATA_DIR", r"D:\DisasterEye_Data\processed"))
    parser = argparse.ArgumentParser(description="Evaluate and compare U-Net vs. Siamese U-Net on test set.")
    parser.add_argument("--unet-ckpt", type=Path, default=Path("model_checkpoints/unet_baseline/best_unet.pth"))
    parser.add_argument("--siamese-ckpt", type=Path, default=Path("model_checkpoints/siamese_unet/best_siamese_unet.pth"))
    parser.add_argument("--test-manifest", type=Path, default=default_processed / "manifests" / "test_manifest.csv")
    parser.add_argument("--charts-dir", type=Path, default=Path("documentation/evaluation_charts"))
    parser.add_argument("--out-json", type=Path, default=Path("documentation/phase6_evaluation_results.json"))
    parser.add_argument("--out-md", type=Path, default=Path("documentation/phase6_evaluation_report.md"))
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--eval-size", type=int, default=None)
    parser.add_argument("--max-batches", type=int, default=None)
    parser.add_argument("--num-examples", type=int, default=2)
    args = parser.parse_args()

    summary = run_comparison(
        unet_ckpt=args.unet_ckpt,
        siamese_ckpt=args.siamese_ckpt,
        test_manifest=args.test_manifest,
        charts_dir=args.charts_dir,
        out_json=args.out_json,
        out_md=args.out_md,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        eval_size=args.eval_size,
        max_batches=args.max_batches,
        num_examples=args.num_examples,
    )
    print(f"Saved evaluation JSON -> {args.out_json}")
    print(f"Saved evaluation MD   -> {args.out_md}")
    print(f"U-Net FG mIoU:   {summary['unet']['metrics']['foreground_mean_iou']:.4f}")
    print(f"Siamese FG mIoU: {summary['siamese_unet']['metrics']['foreground_mean_iou']:.4f}")


if __name__ == "__main__":
    main()
