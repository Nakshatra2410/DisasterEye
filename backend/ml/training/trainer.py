"""Shared PyTorch training, validation, checkpointing, and resume engine for U-Net and Siamese U-Net."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Literal

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from backend.ml.evaluation.metrics import ConfusionMatrixMetrics
from backend.ml.preprocessing.constants import IGNORE_INDEX, NUM_CLASSES


def _forward_batch(
    model: nn.Module,
    batch: dict[str, Any],
    mode: Literal["single", "siamese"],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run forward pass for either single-image or paired Siamese inputs."""
    masks = batch["mask"].to(device, non_blocking=True)
    if mode == "single":
        images = batch["image"].to(device, non_blocking=True)
        logits = model(images)
    else:
        pre_images = batch["pre_image"].to(device, non_blocking=True)
        post_images = batch["post_image"].to(device, non_blocking=True)
        logits = model(pre_images, post_images)
    return logits, masks


def plot_training_curves(history: list[dict[str, Any]], out_path: Path, title_prefix: str) -> None:
    """Save training/validation loss and mIoU/F1 curves as a PNG figure."""
    if not history:
        return

    epochs = [h["epoch"] for h in history]
    train_losses = [h["train_loss"] for h in history]
    val_losses = [h["val_loss"] for h in history]
    fg_miou = [h["val_foreground_mean_iou"] for h in history]
    fg_f1 = [h["val_foreground_macro_f1"] for h in history]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5), dpi=130)

    ax1.plot(epochs, train_losses, marker="o", label="Train Loss")
    ax1.plot(epochs, val_losses, marker="s", label="Val Loss")
    ax1.set_title(f"{title_prefix} — Loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    ax2.plot(epochs, fg_miou, marker="o", label="Val Foreground mIoU (1..4)")
    ax2.plot(epochs, fg_f1, marker="s", label="Val Foreground Macro-F1 (1..4)")
    ax2.set_title(f"{title_prefix} — Validation Segmentation Metrics")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Score")
    ax2.set_ylim(0.0, 1.0)
    ax2.grid(True, alpha=0.3)
    ax2.legend()

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def train_model(
    model: nn.Module,
    mode: Literal["single", "siamese"],
    model_tag: str,
    model_config: dict[str, Any],
    train_loader: DataLoader,
    val_loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler | None,
    device: torch.device,
    output_dir: Path,
    epochs: int = 25,
    use_amp: bool = True,
    resume_path: Path | None = None,
    max_train_batches: int | None = None,
    max_val_batches: int | None = None,
) -> dict[str, Any]:
    """Train and validate a segmentation model with full checkpoint saving and resume support."""
    output_dir.mkdir(parents=True, exist_ok=True)
    amp_enabled = bool(use_amp and device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)

    start_epoch = 1
    best_score = -1.0
    history: list[dict[str, Any]] = []
    is_smoke_test = bool(max_train_batches is not None or max_val_batches is not None)

    if resume_path is not None and resume_path.exists():
        ckpt = torch.load(resume_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if scheduler is not None and ckpt.get("scheduler_state_dict") is not None:
            scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        if ckpt.get("scaler_state_dict") is not None and amp_enabled:
            scaler.load_state_dict(ckpt["scaler_state_dict"])
        start_epoch = int(ckpt["epoch"]) + 1
        best_score = float(ckpt.get("best_score", -1.0))
        history = list(ckpt.get("history", []))
        print(f"Resumed {model_tag} from {resume_path} at epoch {start_epoch} (best_fg_mIoU={best_score:.4f})")

    last_ckpt_path = output_dir / f"last_{model_tag}.pth"
    best_ckpt_path = output_dir / f"best_{model_tag}.pth"
    history_path = output_dir / f"{model_tag}_history.json"
    curves_path = output_dir / f"{model_tag}_training_curves.png"

    for epoch in range(start_epoch, epochs + 1):
        t0 = time.perf_counter()
        model.train()
        running_train_loss = 0.0
        train_steps = 0

        pbar = tqdm(train_loader, desc=f"[{model_tag}] Epoch {epoch}/{epochs} (train)", leave=False)
        for batch_idx, batch in enumerate(pbar):
            if max_train_batches is not None and batch_idx >= max_train_batches:
                break

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=amp_enabled):
                logits, masks = _forward_batch(model, batch, mode, device)
                loss = criterion(logits, masks)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            running_train_loss += float(loss.item())
            train_steps += 1
            pbar.set_postfix(loss=f"{running_train_loss / train_steps:.4f}")

        avg_train_loss = running_train_loss / max(train_steps, 1)

        # Validation pass
        model.eval()
        running_val_loss = 0.0
        val_steps = 0
        metrics_acc = ConfusionMatrixMetrics(num_classes=NUM_CLASSES, ignore_index=IGNORE_INDEX)

        with torch.no_grad():
            for batch_idx, batch in enumerate(val_loader):
                if max_val_batches is not None and batch_idx >= max_val_batches:
                    break
                with torch.amp.autocast(device_type=device.type, enabled=amp_enabled):
                    logits, masks = _forward_batch(model, batch, mode, device)
                    loss = criterion(logits, masks)
                running_val_loss += float(loss.item())
                val_steps += 1
                metrics_acc.update(logits, masks)

        avg_val_loss = running_val_loss / max(val_steps, 1)
        val_metrics = metrics_acc.compute()
        if scheduler is not None:
            scheduler.step()

        elapsed = time.perf_counter() - t0
        current_lr = optimizer.param_groups[0]["lr"]
        score = val_metrics["foreground_mean_iou"]

        epoch_record = {
            "epoch": epoch,
            "train_loss": round(avg_train_loss, 5),
            "val_loss": round(avg_val_loss, 5),
            "val_pixel_accuracy": val_metrics["pixel_accuracy"],
            "val_mean_iou": val_metrics["mean_iou"],
            "val_foreground_mean_iou": score,
            "val_macro_f1": val_metrics["macro_f1"],
            "val_foreground_macro_f1": val_metrics["foreground_macro_f1"],
            "val_per_class": val_metrics["per_class"],
            "lr": current_lr,
            "epoch_time_sec": round(elapsed, 2),
        }
        history.append(epoch_record)

        print(
            f"[{model_tag}] Epoch {epoch}/{epochs} | "
            f"train_loss={avg_train_loss:.4f} | val_loss={avg_val_loss:.4f} | "
            f"fg_mIoU={score:.4f} | fg_F1={val_metrics['foreground_macro_f1']:.4f} | "
            f"time={elapsed:.1f}s"
        )

        checkpoint_payload = {
            "epoch": epoch,
            "model_tag": model_tag,
            "mode": mode,
            "model_config": model_config,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
            "scaler_state_dict": scaler.state_dict() if amp_enabled else None,
            "best_score": max(best_score, score),
            "val_metrics": val_metrics,
            "history": history,
            "is_smoke_test": is_smoke_test,
        }
        torch.save(checkpoint_payload, last_ckpt_path)

        if score >= best_score:
            best_score = score
            checkpoint_payload["best_score"] = best_score
            torch.save(checkpoint_payload, best_ckpt_path)
            print(f"  -> Saved new best checkpoint: {best_ckpt_path} (fg_mIoU={best_score:.4f})")

        history_summary = {
            "model_tag": model_tag,
            "mode": mode,
            "model_config": model_config,
            "is_smoke_test": is_smoke_test,
            "best_foreground_mean_iou": best_score,
            "epochs": history,
        }
        history_path.write_text(json.dumps(history_summary, indent=2), encoding="utf-8")
        plot_training_curves(history, curves_path, title_prefix=model_tag.upper())

    return {
        "best_checkpoint": str(best_ckpt_path),
        "last_checkpoint": str(last_ckpt_path),
        "history_path": str(history_path),
        "curves_path": str(curves_path),
        "best_foreground_mean_iou": best_score,
        "epochs_completed": len(history),
        "is_smoke_test": is_smoke_test,
    }
