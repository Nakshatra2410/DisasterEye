"""CLI training script for Baseline U-Net (single-image post-disaster segmentation)."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")

import torch
from torch.utils.data import DataLoader

from backend.ml.architectures.unet import UNet
from backend.ml.datasets.xbd_dataset import (
    XBDSegmentationDataset,
    build_damage_aware_sampler,
    get_eval_transforms,
    get_train_transforms,
)
from backend.ml.preprocessing.constants import NUM_CLASSES
from backend.ml.training.losses import DEFAULT_CLASS_WEIGHTS, build_loss
from backend.ml.training.trainer import train_model


def parse_args() -> argparse.Namespace:
    default_processed = Path(os.getenv("PROCESSED_DATA_DIR", r"D:\DisasterEye_Data\processed"))
    parser = argparse.ArgumentParser(description="Train Baseline U-Net on xBD post-disaster imagery.")
    parser.add_argument("--train-manifest", type=Path, default=default_processed / "manifests" / "train_manifest.csv")
    parser.add_argument("--val-manifest", type=Path, default=default_processed / "manifests" / "val_manifest.csv")
    parser.add_argument("--output-dir", type=Path, default=Path("model_checkpoints/unet_baseline"))
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--image-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--base-channels", type=int, default=64)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument(
        "--loss-type",
        type=str,
        default="combined",
        choices=["ce", "weighted_ce", "dice", "combined", "focal"],
    )
    parser.add_argument("--use-damage-sampler", action="store_true", help="Oversample tiles containing damaged buildings")
    parser.add_argument("--only-building-tiles", action="store_true", help="Filter training set to tiles with buildings")
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--no-amp", action="store_true", help="Disable CUDA automatic mixed precision")
    parser.add_argument("--resume", type=Path, default=None, help="Checkpoint .pth to resume training from")
    parser.add_argument("--max-train-batches", type=int, default=None, help="Cap train batches per epoch (smoke test)")
    parser.add_argument("--max-val-batches", type=int, default=None, help="Cap val batches per epoch (smoke test)")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device} | image_size={args.image_size} | batch_size={args.batch_size} | loss={args.loss_type}")

    train_ds = XBDSegmentationDataset(
        manifest_path=args.train_manifest,
        mode="single",
        transform=get_train_transforms(image_size=args.image_size),
        only_building_tiles=args.only_building_tiles,
    )
    val_ds = XBDSegmentationDataset(
        manifest_path=args.val_manifest,
        mode="single",
        transform=get_eval_transforms(image_size=args.image_size),
        only_building_tiles=False,
    )

    sampler = build_damage_aware_sampler(train_ds) if args.use_damage_sampler else None
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=(sampler is None),
        sampler=sampler,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )

    model_config = {
        "architecture": "UNet",
        "in_channels": 3,
        "num_classes": NUM_CLASSES,
        "base_channels": args.base_channels,
        "bilinear": True,
        "dropout": args.dropout,
        "image_size": args.image_size,
    }
    model = UNet(
        in_channels=3,
        num_classes=NUM_CLASSES,
        base_channels=args.base_channels,
        bilinear=True,
        dropout=args.dropout,
    ).to(device)

    criterion = build_loss(args.loss_type, class_weights=DEFAULT_CLASS_WEIGHTS, device=device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(args.epochs, 1))

    summary = train_model(
        model=model,
        mode="single",
        model_tag="unet",
        model_config=model_config,
        train_loader=train_loader,
        val_loader=val_loader,
        criterion=criterion,
        optimizer=optimizer,
        scheduler=scheduler,
        device=device,
        output_dir=args.output_dir,
        epochs=args.epochs,
        use_amp=not args.no_amp,
        resume_path=args.resume,
        max_train_batches=args.max_train_batches,
        max_val_batches=args.max_val_batches,
    )
    print(f"Training summary: {summary}")


if __name__ == "__main__":
    main()
