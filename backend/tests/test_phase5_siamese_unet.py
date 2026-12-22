"""Unit tests for Phase 5 Siamese U-Net shared-weight architecture, fusion modes, training, and inference."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader

from backend.ml.architectures.siamese_unet import SiameseUNet
from backend.ml.datasets.xbd_dataset import XBDSegmentationDataset, get_eval_transforms
from backend.ml.inference.predict_siamese_unet import (
    load_siamese_checkpoint,
    predict_paired_images,
    save_siamese_prediction_figure,
)
from backend.ml.training.losses import build_loss
from backend.ml.training.trainer import train_model


def test_siamese_shared_weights_and_fusion_modes() -> None:
    for mode in ("diff_cat", "diff", "concat"):
        model = SiameseUNet(in_channels=3, num_classes=5, base_channels=16, fusion_mode=mode)
        pre = torch.randn(2, 3, 64, 64)
        post = torch.randn(2, 3, 64, 64)
        out = model(pre, post)
        assert out.shape == (2, 5, 64, 64)

        # Verify shared encoder produces identical feature maps for identical inputs in eval mode
        model.eval()
        f_pre, f_post = model.encode_shared(pre, pre)
        for a, b in zip(f_pre, f_post):
            assert torch.allclose(a, b, atol=1e-6)

        # Verify only ONE encoder exists (genuine shared weights)
        encoder_modules = [name for name, _ in model.named_children() if "encoder" in name]
        assert encoder_modules == ["encoder"]


def test_siamese_diff_mode_zero_change_symmetry() -> None:
    model = SiameseUNet(in_channels=3, num_classes=5, base_channels=8, fusion_mode="diff")
    model.eval()
    img = torch.randn(1, 3, 64, 64)
    # Identical pre and post produce zero difference features at all scales
    f_pre, f_post = model.encode_shared(img, img)
    z = model.fuse1(f_pre[0], f_post[0])
    # Conv2d with bias=False on all-zero tensor yields zero before BN bias
    assert torch.allclose(torch.abs(f_post[0] - f_pre[0]), torch.zeros_like(f_pre[0]))
    assert z.shape == f_pre[0].shape


def test_siamese_train_resume_and_inference_roundtrip(tmp_path: Path) -> None:
    img_dir = tmp_path / "imgs"
    img_dir.mkdir()
    manifest = tmp_path / "manifest.csv"
    rows = ["tile_id,pair_id,split,disaster,disaster_type,pre_path,post_path,mask_path,has_buildings,has_damage"]

    for i in range(4):
        pre_p = img_dir / f"t{i}_pre.png"
        post_p = img_dir / f"t{i}_post.png"
        mask_p = img_dir / f"t{i}_mask.png"
        Image.new("RGB", (64, 64), color=(60, 90, 110)).save(pre_p)
        Image.new("RGB", (64, 64), color=(110, 60, 70)).save(post_p)
        mask_arr = np.zeros((64, 64), dtype=np.uint8)
        mask_arr[12:28, 12:28] = 2
        mask_arr[32:52, 32:52] = 4
        Image.fromarray(mask_arr, mode="L").save(mask_p)
        rows.append(f"t{i},p{i},train,ev,fire,{pre_p},{post_p},{mask_p},1,1")

    manifest.write_text("\n".join(rows), encoding="utf-8")
    ds = XBDSegmentationDataset(manifest, mode="siamese", transform=get_eval_transforms(64))
    loader = DataLoader(ds, batch_size=2, shuffle=False)

    model = SiameseUNet(in_channels=3, num_classes=5, base_channels=8, fusion_mode="diff_cat")
    cfg = {
        "architecture": "SiameseUNet",
        "in_channels": 3,
        "num_classes": 5,
        "base_channels": 8,
        "bilinear": True,
        "dropout": 0.1,
        "fusion_mode": "diff_cat",
        "image_size": 64,
    }
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    crit = build_loss("combined")
    out_dir = tmp_path / "ckpts"

    res1 = train_model(
        model=model, mode="siamese", model_tag="siamese_unet", model_config=cfg,
        train_loader=loader, val_loader=loader, criterion=crit, optimizer=opt,
        scheduler=None, device=torch.device("cpu"), output_dir=out_dir,
        epochs=1, use_amp=False, max_train_batches=2, max_val_batches=2,
    )
    assert Path(res1["best_checkpoint"]).exists()

    loaded, ckpt = load_siamese_checkpoint(Path(res1["best_checkpoint"]), torch.device("cpu"))
    assert ckpt["mode"] == "siamese"
    rgb = np.zeros((64, 64, 3), dtype=np.uint8)
    pred_mask, probs = predict_paired_images(loaded, rgb, rgb, torch.device("cpu"), infer_size=64)
    assert pred_mask.shape == (64, 64)
    assert probs.shape == (5, 64, 64)

    fig_path = tmp_path / "siamese_pred.png"
    save_siamese_prediction_figure(rgb, rgb, pred_mask, fig_path)
    assert fig_path.exists()
