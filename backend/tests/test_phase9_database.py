"""Unit and integration tests for Phase 9 SQLAlchemy ORM, Alembic migrations, and DB repository."""

from __future__ import annotations

import io
from pathlib import Path

import torch
from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
from PIL import Image
from sqlalchemy import inspect, select

from backend.app.api.dependencies import (
    get_analysis_repository,
    get_database_status,
    get_model_manager,
    get_storage_service,
)
from backend.app.core.config import Settings, get_settings
from backend.app.database.session import build_engine, check_database_health, create_session_factory
from backend.app.main import create_app
from backend.app.models.db_models import BuildingPrediction, ReportRecord
from backend.app.services.db_repository import DatabaseAnalysisRepository
from backend.app.services.model_manager import ModelManager
from backend.app.services.storage_service import StorageService
from backend.ml.architectures.unet import UNet


def _png_bytes(w: int = 64, h: int = 64) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (w, h), color=(75, 110, 145)).save(buf, format="PNG")
    return buf.getvalue()


def test_alembic_upgrade_and_downgrade(tmp_path: Path) -> None:
    db_file = tmp_path / "migration_test.db"
    db_url = f"sqlite:///{db_file.as_posix()}"

    cfg = Config("backend/alembic.ini")
    cfg.set_main_option("sqlalchemy.url", db_url)

    command.upgrade(cfg, "head")
    engine = build_engine(db_url)
    tables = set(inspect(engine).get_table_names())
    assert {"analyses", "uploaded_images", "building_predictions", "damage_statistics", "reports"}.issubset(tables)

    command.downgrade(cfg, "base")
    tables_after = set(inspect(engine).get_table_names())
    assert "analyses" not in tables_after
    assert "building_predictions" not in tables_after

    command.upgrade(cfg, "head")
    health = check_database_health(engine)
    assert health["connected"] is True
    engine.dispose()


def test_database_repository_crud_and_georeference(tmp_path: Path) -> None:
    db_url = f"sqlite:///{(tmp_path / 'repo_test.db').as_posix()}"
    cfg = Config("backend/alembic.ini")
    cfg.set_main_option("sqlalchemy.url", db_url)
    command.upgrade(cfg, "head")

    engine = build_engine(db_url)
    factory = create_session_factory(engine)
    repo = DatabaseAnalysisRepository(factory)

    record = {
        "analysis_id": "abc123456789",
        "status": "completed",
        "model_type": "unet",
        "model_status": "trained",
        "is_smoke_test": False,
        "width": 512,
        "height": 512,
        "georeferenced": True,
        "geotransform": {"gdal": [-90.82, 4.5e-6, 0.0, 14.41, 0.0, -4.5e-6], "crs": "EPSG:4326"},
        "pre_filename": "pre.png",
        "post_filename": "post.png",
        "pre_png_path": str(tmp_path / "pre.png"),
        "post_png_path": str(tmp_path / "post.png"),
        "created_at": "2026-12-24T05:00:00+00:00",
        "completed_at": "2026-12-24T05:00:02+00:00",
        "inference_time_ms": 120.5,
        "statistics": {
            "analysis_id": "abc123456789",
            "total_buildings": 2,
            "affected_buildings": 1,
            "affected_percentage": 50.0,
            "manual_review_count": 1,
            "counts": {"no-damage": 1, "minor-damage": 0, "major-damage": 1, "destroyed": 0},
            "percentages": {"no-damage": 50.0, "minor-damage": 0.0, "major-damage": 50.0, "destroyed": 0.0},
            "mean_image_entropy": 0.25,
            "confidence_note": "Uncalibrated indicator",
        },
        "buildings": [
            {
                "building_id": 1,
                "damage_class_id": 1,
                "damage_label": "no-damage",
                "area_pixels": 120,
                "bbox": [10, 10, 30, 30],
                "centroid": [20.0, 20.0],
                "mean_confidence": 0.91,
                "mean_entropy": 0.15,
                "prob_margin": 0.85,
                "needs_manual_review": False,
                "review_reason": None,
            },
            {
                "building_id": 2,
                "damage_class_id": 3,
                "damage_label": "major-damage",
                "area_pixels": 80,
                "bbox": [50, 50, 70, 70],
                "centroid": [60.0, 60.0],
                "mean_confidence": 0.45,
                "mean_entropy": 0.65,
                "prob_margin": 0.10,
                "needs_manual_review": True,
                "review_reason": "high_entropy (0.65)",
            },
        ],
    }

    repo.save(record)
    repo.save_report("abc123456789", str(tmp_path / "report.pdf"))

    fetched = repo.get("abc123456789")
    assert fetched is not None
    assert fetched["statistics"]["total_buildings"] == 2
    assert len(fetched["buildings"]) == 2
    assert fetched["buildings"][1]["needs_manual_review"] is True
    assert len(repo.list_all()) == 1

    with factory() as session:
        b_rows = session.scalars(select(BuildingPrediction)).all()
        assert len(b_rows) == 2
        assert str(b_rows[0].geom).startswith("SRID=4326;POLYGON(")
        r_rows = session.scalars(select(ReportRecord)).all()
        assert len(r_rows) == 1

    engine.dispose()


def test_fastapi_endpoints_with_db_repository(tmp_path: Path) -> None:
    db_url = f"sqlite:///{(tmp_path / 'api_db.db').as_posix()}"
    cfg = Config("backend/alembic.ini")
    cfg.set_main_option("sqlalchemy.url", db_url)
    command.upgrade(cfg, "head")

    ckpt_dir = tmp_path / "checkpoints" / "unet_baseline"
    ckpt_dir.mkdir(parents=True)
    unet = UNet(in_channels=3, num_classes=5, base_channels=8)
    torch.save(
        {
            "epoch": 25,
            "is_smoke_test": False,
            "model_config": {"in_channels": 3, "num_classes": 5, "base_channels": 8, "bilinear": True, "dropout": 0.1, "image_size": 64},
            "model_state_dict": unet.state_dict(),
        },
        ckpt_dir / "best_unet.pth",
    )

    settings = Settings(
        storage_dir=tmp_path / "storage",
        reports_dir=tmp_path / "reports",
        checkpoint_dir=tmp_path / "checkpoints",
        extracted_data_dir=tmp_path / "extracted",
        database_url=db_url,
    )
    engine = build_engine(db_url)
    factory = create_session_factory(engine)
    repo = DatabaseAnalysisRepository(factory)
    storage = StorageService(settings)
    manager = ModelManager(settings)

    app = create_app(settings)
    app.dependency_overrides[get_settings] = lambda: settings
    app.dependency_overrides[get_storage_service] = lambda: storage
    app.dependency_overrides[get_analysis_repository] = lambda: repo
    app.dependency_overrides[get_model_manager] = lambda: manager
    app.dependency_overrides[get_database_status] = lambda: {"backend": "sqlite", "connected": True}

    client = TestClient(app)
    up = client.post(
        "/api/upload",
        files={
            "pre_image": ("pre.png", _png_bytes(64, 64), "image/png"),
            "post_image": ("post.png", _png_bytes(64, 64), "image/png"),
        },
    )
    assert up.status_code == 200
    aid = up.json()["analysis_id"]

    an = client.post("/api/analyze", json={"analysis_id": aid, "model_type": "unet"})
    assert an.status_code == 200
    assert an.json()["model_status"] == "trained"

    pdf = client.get(f"/api/report/{aid}")
    assert pdf.status_code == 200
    assert pdf.content[:5] == b"%PDF-"

    listing = client.get("/api/analyses")
    assert listing.status_code == 200
    assert len(listing.json()) == 1
    assert listing.json()[0]["analysis_id"] == aid

    engine.dispose()
