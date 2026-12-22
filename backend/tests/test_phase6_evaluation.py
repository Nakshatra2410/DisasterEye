"""Unit tests for Phase 6 model evaluation, latency profiling, charts, and comparison report."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image

from backend.ml.architectures.siamese_unet import SiameseUNet
from backend.ml.architectures.unet import UNet
from backend.ml.evaluation.compare_models import run_comparison


def _save_dummy_checkpoints(tmp_path: Path) -> tuple[Path, Path]:
    unet = UNet(in_channels=3, num_classes=5, base_channels=8)
    u_ckpt = tmp_path / "unet" / "best_unet.pth"
    u_ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "epoch": 2,
            "is_smoke_test": True,
            "model_config": {"in_channels": 3, "num_classes": 5, "base_channels": 8, "bilinear": True, "dropout": 0.1, "image_size": 64},
            "model_state_dict": unet.state_dict(),
        },
        u_ckpt,
    )

    siam = SiameseUNet(in_channels=3, num_classes=5, base_channels=8, fusion_mode="diff_cat")
    s_ckpt = tmp_path / "siamese" / "best_siamese_unet.pth"
    s_ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "epoch": 2,
            "is_smoke_test": True,
            "model_config": {
                "in_channels": 3,
                "num_classes": 5,
                "base_channels": 8,
                "bilinear": True,
                "dropout": 0.1,
                "fusion_mode": "diff_cat",
                "image_size": 64,
            },
            "model_state_dict": siam.state_dict(),
        },
        s_ckpt,
    )
    return u_ckpt, s_ckpt


def test_compare_models_end_to_end(tmp_path: Path) -> None:
    u_ckpt, s_ckpt = _save_dummy_checkpoints(tmp_path)

    img_dir = tmp_path / "test_imgs"
    img_dir.mkdir()
    manifest = tmp_path / "test_manifest.csv"
    rows = ["tile_id,pair_id,split,disaster,disaster_type,pre_path,post_path,mask_path,has_buildings,has_damage"]

    for i in range(4):
        pre_p = img_dir / f"t{i}_pre.png"
        post_p = img_dir / f"t{i}_post.png"
        mask_p = img_dir / f"t{i}_mask.png"
        Image.new("RGB", (64, 64), color=(50, 70, 90)).save(pre_p)
        Image.new("RGB", (64, 64), color=(100, 60, 50)).save(post_p)
        mask_arr = np.zeros((64, 64), dtype=np.uint8)
        mask_arr[10:25, 10:25] = 1
        mask_arr[30:50, 30:50] = 4
        Image.fromarray(mask_arr, mode="L").save(mask_p)
        rows.append(f"t{i},p{i},test,ev,earthquake,{pre_p},{post_p},{mask_p},1,1")

    manifest.write_text("\n".join(rows), encoding="utf-8")

    charts_dir = tmp_path / "charts"
    out_json = tmp_path / "results.json"
    out_md = tmp_path / "report.md"

    summary = run_comparison(
        unet_ckpt=u_ckpt,
        siamese_ckpt=s_ckpt,
        test_manifest=manifest,
        charts_dir=charts_dir,
        out_json=out_json,
        out_md=out_md,
        batch_size=2,
        num_examples=1,
    )

    assert out_json.exists()
    assert out_md.exists()
    md_text = out_md.read_text(encoding="utf-8")
    assert "PRELIMINARY VERIFICATION RUN" in md_text
    assert Path(summary["charts"]["iou_chart"]).exists()
    assert Path(summary["charts"]["f1_chart"]).exists()
    assert Path(summary["charts"]["confusion_chart"]).exists()
    assert len(summary["charts"]["qualitative"]["best"]) == 1
    assert len(summary["charts"]["qualitative"]["worst"]) == 1
    assert summary["unet"]["tiles_evaluated"] == 4
    assert summary["siamese_unet"]["inference_latency"]["ms_per_tile"] > 0
