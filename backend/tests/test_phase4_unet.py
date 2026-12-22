"""Unit tests for Phase 4 Baseline U-Net architecture, losses, metrics, checkpointing, and inference."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader

from backend.ml.architectures.unet import UNet
from backend.ml.datasets.xbd_dataset import XBDSegmentationDataset, get_eval_transforms
from backend.ml.evaluation.metrics import ConfusionMatrixMetrics
from backend.ml.inference.predict_unet import load_unet_checkpoint, predict_single_image, save_prediction_figure
from backend.ml.preprocessing.constants import IGNORE_INDEX
from backend.ml.training.losses import build_loss
from backend.ml.training.trainer import train_model


def test_unet_forward_shapes_and_odd_dims() -> None:
    model = UNet(in_channels=3, num_classes=5, base_channels=16)
    x = torch.randn(2, 3, 128, 128)
    out = model(x)
    assert out.shape == (2, 5, 128, 128)

    probs = model.predict_proba(x)
    assert torch.allclose(probs.sum(dim=1), torch.ones(2, 128, 128), atol=1e-5)

    # Non-power-of-two spatial size verifies symmetric skip padding
    x_odd = torch.randn(1, 3, 130, 130)
    assert model(x_odd).shape == (1, 5, 130, 130)


def test_losses_ignore_index_and_backprop() -> None:
    for loss_name in ("ce", "weighted_ce", "dice", "combined", "focal"):
        logits = torch.randn(2, 5, 32, 32, requires_grad=True)
        targets = torch.randint(0, 5, (2, 32, 32))
        targets[:, :8, :8] = IGNORE_INDEX

        criterion = build_loss(loss_name)
        loss = criterion(logits, targets)
        assert torch.isfinite(loss), f"Non-finite loss for {loss_name}"
        loss.backward()
        assert logits.grad is not None


def test_confusion_matrix_metrics_exact() -> None:
    metrics = ConfusionMatrixMetrics(num_classes=5, ignore_index=IGNORE_INDEX)
    targets = torch.tensor([[[0, 1, 2, IGNORE_INDEX], [3, 4, 0, 1]]])
    preds = torch.tensor([[[0, 1, 2, 4], [3, 4, 0, 1]]])  # ignored pixel (idx 255) predicted as 4
    metrics.update(preds, targets)
    res = metrics.compute()
    assert res["pixel_accuracy"] == 1.0
    assert res["mean_iou"] == 1.0
    assert res["foreground_mean_iou"] == 1.0


def test_train_resume_and_inference_roundtrip(tmp_path: Path) -> None:
    # Build tiny synthetic dataset manifest for end-to-end training/resume/inference verification
    img_dir = tmp_path / "imgs"
    img_dir.mkdir()
    manifest = tmp_path / "manifest.csv"
    rows = ["tile_id,pair_id,split,disaster,disaster_type,pre_path,post_path,mask_path,has_buildings,has_damage"]

    for i in range(4):
        pre_p = img_dir / f"t{i}_pre.png"
        post_p = img_dir / f"t{i}_post.png"
        mask_p = img_dir / f"t{i}_mask.png"
        Image.new("RGB", (64, 64), color=(50 + i * 20, 80, 100)).save(pre_p)
        Image.new("RGB", (64, 64), color=(70 + i * 20, 60, 90)).save(post_p)
        mask_arr = np.zeros((64, 64), dtype=np.uint8)
        mask_arr[10:30, 10:30] = 1
        mask_arr[35:50, 35:50] = 3
        Image.fromarray(mask_arr, mode="L").save(mask_p)
        rows.append(f"t{i},p{i},train,ev,wind,{pre_p},{post_p},{mask_p},1,1")

    manifest.write_text("\n".join(rows), encoding="utf-8")

    ds = XBDSegmentationDataset(manifest, mode="single", transform=get_eval_transforms(64))
    loader = DataLoader(ds, batch_size=2, shuffle=False)

    model = UNet(in_channels=3, num_classes=5, base_channels=8)
    cfg = {"architecture": "UNet", "in_channels": 3, "num_classes": 5, "base_channels": 8, "bilinear": True, "dropout": 0.1, "image_size": 64}
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    crit = build_loss("combined")
    out_dir = tmp_path / "ckpts"

    # Run 1 epoch
    res1 = train_model(
        model=model, mode="single", model_tag="unet", model_config=cfg,
        train_loader=loader, val_loader=loader, criterion=crit, optimizer=opt,
        scheduler=None, device=torch.device("cpu"), output_dir=out_dir,
        epochs=1, use_amp=False, max_train_batches=2, max_val_batches=2,
    )
    assert Path(res1["best_checkpoint"]).exists()
    assert Path(res1["last_checkpoint"]).exists()
    assert Path(res1["curves_path"]).exists()

    # Resume to epoch 2
    model2 = UNet(in_channels=3, num_classes=5, base_channels=8)
    opt2 = torch.optim.AdamW(model2.parameters(), lr=1e-3)
    res2 = train_model(
        model=model2, mode="single", model_tag="unet", model_config=cfg,
        train_loader=loader, val_loader=loader, criterion=crit, optimizer=opt2,
        scheduler=None, device=torch.device("cpu"), output_dir=out_dir,
        epochs=2, use_amp=False, resume_path=Path(res1["last_checkpoint"]),
        max_train_batches=2, max_val_batches=2,
    )
    assert res2["epochs_completed"] == 2

    # Inference from saved best checkpoint
    loaded, ckpt = load_unet_checkpoint(Path(res2["best_checkpoint"]), torch.device("cpu"))
    assert ckpt["is_smoke_test"] is True
    rgb = np.zeros((64, 64, 3), dtype=np.uint8)
    pred_mask, probs = predict_single_image(loaded, rgb, torch.device("cpu"), infer_size=64)
    assert pred_mask.shape == (64, 64)
    assert probs.shape == (5, 64, 64)

    fig_path = tmp_path / "pred.png"
    save_prediction_figure(rgb, pred_mask, fig_path)
    assert fig_path.exists()
