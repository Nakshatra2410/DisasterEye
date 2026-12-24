"""FastAPI dependency providers for storage, repositories (PostgreSQL or JSON), and models."""

from __future__ import annotations

from functools import lru_cache
from typing import Protocol

from fastapi import Depends

from backend.app.core.config import Settings, get_settings
from backend.app.database.session import build_engine, check_database_health, create_session_factory
from backend.app.services.analysis_repository import FileAnalysisRepository
from backend.app.services.db_repository import DatabaseAnalysisRepository
from backend.app.services.model_manager import ModelManager
from backend.app.services.storage_service import StorageService


class AnalysisRepositoryProtocol(Protocol):
    def save(self, record: dict) -> None: ...
    def save_report(self, analysis_id: str, report_path: str) -> None: ...
    def get(self, analysis_id: str) -> dict | None: ...
    def list_all(self, limit: int = 50) -> list[dict]: ...


@lru_cache(maxsize=1)
def _cached_model_manager(checkpoint_dir: str, analyses_dir: str) -> ModelManager:
    settings = get_settings()
    return ModelManager(settings)


@lru_cache(maxsize=4)
def _cached_session_factory(database_url: str):
    engine = build_engine(database_url)
    return engine, create_session_factory(engine)


def get_storage_service(settings: Settings = Depends(get_settings)) -> StorageService:
    return StorageService(settings)


def get_database_status(settings: Settings = Depends(get_settings)) -> dict:
    if not settings.database_url:
        return {"backend": "file_fallback", "connected": True}
    engine, _ = _cached_session_factory(settings.database_url)
    health = check_database_health(engine)
    return {"backend": "postgresql", **health}


def get_analysis_repository(settings: Settings = Depends(get_settings)) -> AnalysisRepositoryProtocol:
    if settings.database_url:
        _, session_factory = _cached_session_factory(settings.database_url)
        return DatabaseAnalysisRepository(session_factory)
    return FileAnalysisRepository(settings.analyses_dir)


def get_model_manager(settings: Settings = Depends(get_settings)) -> ModelManager:
    return _cached_model_manager(str(settings.checkpoint_dir), str(settings.analyses_dir))
