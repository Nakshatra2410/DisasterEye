"""Phase 12 integration, edge-case, GeoTIFF, PDF size, and regression tests."""

from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
import rasterio
import torch
from affine import Affine
from fastapi.testclient import TestClient
from PIL import Image

from backend.app.api.dependencies import get_analysis_repository, get_model_manager, get_storage_service
from backend.app.core.config import Settings, get_settings
from backend.app.main import create_app
from backend.app.services.analysis_repository import FileAnalysisRepository
from backend.app.services.model_manager import ModelManager
from backend.app.services.storage_service import StorageService
from backend.ml.architectures.unet import UNet
from backend.ml.inference.geospatial import extract_geotransform_from_image


def _png_bytes(w: int = 128, h: int = 128, color: tuple[int, int, int] = (70, 100, 130)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (w, h), color=color).save(buf, format="PNG")
    return buf.getvalue()


def test_geotiff_geotransform_extraction_and_plain_png(tmp_path: Path) -> None:
    tif_path = tmp_path / "geo.tif"
    arr = np.full((3, 32, 32), 120, dtype=np.uint8)
    transform = Affine.translation(-95.5, 29.8) * Affine.scale(0.0001, -0.0001)
    with rasterio.open(
        tif_path,
        "w",
        driver="GTiff",
        height=32,
        width=32,
        count=3,
        dtype="uint8",
        crs="EPSG:4326",
        transform=transform,
    ) as dst:
        dst.write(arr)

    res = extract_geotransform_from_image(tif_path)
    assert res is not None
    extracted_affine, crs_str = res
    assert "4326" in crs_str
    assert abs(extracted_affine.c - (-95.5)) < 1e-6

    png_path = tmp_path / "plain.png"
    png_path.write_bytes(_png_bytes(32, 32))
    assert extract_geotransform_from_image(png_path) is None


def test_api_edge_cases_and_compact_pdf(tmp_path: Path) -> None:
    ckpt_dir = tmp_path / "checkpoints" / "unet_baseline"
    ckpt_dir.mkdir(parents=True)
    unet = UNet(in_channels=3, num_classes=5, base_channels=8)
    torch.save(
        {
            "epoch": 25,
            "is_smoke_test": False,
            "model_config": {"in_channels": 3, "num_classes": 5, "base_channels": 8, "bilinear": True, "dropout": 0.1, "image_size": 128},
            "model_state_dict": unet.state_dict(),
        },
        ckpt_dir / "best_unet.pth",
    )

    settings = Settings(
        storage_dir=tmp_path / "storage",
        reports_dir=tmp_path / "reports",
        checkpoint_dir=tmp_path / "checkpoints",
        extracted_data_dir=tmp_path / "extracted",
    )
    app = create_app(settings)
    storage = StorageService(settings)
    repo = FileAnalysisRepository(settings.analyses_dir)
    manager = ModelManager(settings)

    app.dependency_overrides[get_settings] = lambda: settings
    app.dependency_overrides[get_storage_service] = lambda: storage
    app.dependency_overrides[get_analysis_repository] = lambda: repo
    app.dependency_overrides[get_model_manager] = lambda: manager

    client = TestClient(app)

    # 404 on unknown analysis ID
    assert client.get("/api/results/nonexistent").status_code == 404
    assert client.get("/api/statistics/nonexistent").status_code == 404
    assert client.get("/api/report/nonexistent").status_code == 404

    # Upload valid pair, verify 409 conflict before /analyze is run
    up = client.post(
        "/api/upload",
        files={
            "pre_image": ("pre.png", _png_bytes(512, 512, (40, 80, 120)), "image/png"),
            "post_image": ("post.png", _png_bytes(512, 512, (120, 70, 60)), "image/png"),
        },
    )
    assert up.status_code == 200
    aid = up.json()["analysis_id"]
    assert client.get(f"/api/statistics/{aid}").status_code == 409
    assert client.get(f"/api/report/{aid}").status_code == 409

    # Run analysis -> verify compact PDF (< 500 KB even for 512x512 imagery!)
    an = client.post("/api/analyze", json={"analysis_id": aid, "model_type": "unet"})
    assert an.status_code == 200
    pdf_res = client.get(f"/api/report/{aid}")
    assert pdf_res.status_code == 200
    assert pdf_res.content[:5] == b"%PDF-"
    assert len(pdf_res.content) < 500 * 1024

    # Evaluation summary endpoint responds cleanly
    eval_res = client.get("/api/evaluation-summary")
    assert eval_res.status_code == 200
    assert "available" in eval_res.json()
