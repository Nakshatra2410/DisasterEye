"""End-to-end FastAPI tests covering health, upload validation, inference, stats, PDF reports, and security."""

from __future__ import annotations

import io
from pathlib import Path

import torch
from fastapi.testclient import TestClient
from PIL import Image

from backend.app.api.dependencies import get_analysis_repository, get_model_manager, get_storage_service
from backend.app.core.config import Settings, get_settings
from backend.app.main import create_app
from backend.app.services.analysis_repository import FileAnalysisRepository
from backend.app.services.model_manager import ModelManager
from backend.app.services.storage_service import StorageService
from backend.ml.architectures.siamese_unet import SiameseUNet
from backend.ml.architectures.unet import UNet


def _png_bytes(width: int = 64, height: int = 64, color: tuple[int, int, int] = (90, 120, 140)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (width, height), color=color).save(buf, format="PNG")
    return buf.getvalue()


def _setup_test_client(tmp_path: Path, create_checkpoints: bool = True) -> TestClient:
    ckpt_dir = tmp_path / "checkpoints"
    if create_checkpoints:
        u_dir = ckpt_dir / "unet_baseline"
        u_dir.mkdir(parents=True)
        unet = UNet(in_channels=3, num_classes=5, base_channels=8)
        torch.save(
            {
                "epoch": 2,
                "is_smoke_test": True,
                "model_config": {"in_channels": 3, "num_classes": 5, "base_channels": 8, "bilinear": True, "dropout": 0.1, "image_size": 64},
                "model_state_dict": unet.state_dict(),
            },
            u_dir / "best_unet.pth",
        )

        s_dir = ckpt_dir / "siamese_unet"
        s_dir.mkdir(parents=True)
        siam = SiameseUNet(in_channels=3, num_classes=5, base_channels=8, fusion_mode="diff_cat")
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
            s_dir / "best_siamese_unet.pth",
        )

    settings = Settings(
        storage_dir=tmp_path / "storage",
        reports_dir=tmp_path / "reports",
        checkpoint_dir=ckpt_dir,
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

    return TestClient(app)


def test_health_unavailable_when_no_checkpoints(tmp_path: Path) -> None:
    client = _setup_test_client(tmp_path, create_checkpoints=False)
    res = client.get("/api/health")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "degraded"
    assert body["models"]["unet"]["status"] == "unavailable"
    assert body["models"]["siamese"]["status"] == "unavailable"

    up = client.post(
        "/api/upload",
        files={
            "pre_image": ("pre.png", _png_bytes(64, 64), "image/png"),
            "post_image": ("post.png", _png_bytes(64, 64), "image/png"),
        },
    )
    assert up.status_code == 200
    aid = up.json()["analysis_id"]

    an = client.post("/api/analyze", json={"analysis_id": aid, "model_type": "siamese"})
    assert an.status_code == 503


def test_upload_validation_errors(tmp_path: Path) -> None:
    client = _setup_test_client(tmp_path)

    # Unsupported extension
    res_ext = client.post(
        "/api/upload",
        files={
            "pre_image": ("pre.txt", b"not-an-image", "text/plain"),
            "post_image": ("post.png", _png_bytes(64, 64), "image/png"),
        },
    )
    assert res_ext.status_code == 400

    # Corrupt image bytes
    res_corrupt = client.post(
        "/api/upload",
        files={
            "pre_image": ("pre.png", b"corrupt-png-bytes", "image/png"),
            "post_image": ("post.png", _png_bytes(64, 64), "image/png"),
        },
    )
    assert res_corrupt.status_code == 400

    # Mismatched dimensions
    res_mismatch = client.post(
        "/api/upload",
        files={
            "pre_image": ("pre.png", _png_bytes(64, 64), "image/png"),
            "post_image": ("post.png", _png_bytes(128, 128), "image/png"),
        },
    )
    assert res_mismatch.status_code == 422


def test_full_api_workflow_siamese_stats_pdf_and_files(tmp_path: Path) -> None:
    client = _setup_test_client(tmp_path)

    h = client.get("/api/health")
    assert h.status_code == 200
    assert h.json()["models"]["siamese"]["status"] == "smoke_test"

    up = client.post(
        "/api/upload",
        files={
            "pre_image": ("pre.png", _png_bytes(64, 64, (40, 80, 120)), "image/png"),
            "post_image": ("post.png", _png_bytes(64, 64, (140, 70, 50)), "image/png"),
        },
    )
    assert up.status_code == 200
    aid = up.json()["analysis_id"]
    assert up.json()["georeferenced"] is False

    # Run synchronous non-blocking threadpool analysis
    an = client.post("/api/analyze", json={"analysis_id": aid, "model_type": "siamese", "include_explainability": True})
    assert an.status_code == 200
    data = an.json()
    assert data["status"] == "completed"
    assert data["is_smoke_test"] is True
    assert data["model_warning"] is not None
    assert data["artifacts"]["mask_url"] == f"/api/files/{aid}/pred_mask.png"
    assert data["artifacts"]["gradcam_pre_url"] == f"/api/files/{aid}/gradcam_pre.png"
    assert data["artifacts"]["gradcam_post_url"] == f"/api/files/{aid}/gradcam_post.png"

    # Results & Statistics endpoints
    res_get = client.get(f"/api/results/{aid}")
    assert res_get.status_code == 200
    assert res_get.json()["analysis_id"] == aid

    stats_get = client.get(f"/api/statistics/{aid}")
    assert stats_get.status_code == 200
    assert "total_buildings" in stats_get.json()

    # PDF Report endpoint
    pdf_res = client.get(f"/api/report/{aid}")
    assert pdf_res.status_code == 200
    assert pdf_res.headers["content-type"] == "application/pdf"
    assert pdf_res.content[:5] == b"%PDF-"

    # Artifact image fetch & path traversal check
    img_res = client.get(f"/api/files/{aid}/overlay_rgba.png")
    assert img_res.status_code == 200

    bad_res = client.get(f"/api/files/{aid}/..%2F..%2Fsecret.txt")
    assert bad_res.status_code in (400, 404)

    # Async background mode (202 Accepted)
    an_async = client.post(
        "/api/analyze",
        json={"analysis_id": aid, "model_type": "unet", "include_explainability": False, "async_mode": True},
    )
    assert an_async.status_code == 202
