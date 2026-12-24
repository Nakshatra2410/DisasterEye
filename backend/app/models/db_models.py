"""Relational & PostGIS ORM models for DisasterEye."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from geoalchemy2 import Geometry
from sqlalchemy import (
    JSON,
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship
from sqlalchemy.types import TypeDecorator

from backend.app.database.session import Base


class OptionalPostGISPolygon(TypeDecorator):
    """Real PostGIS POLYGON(4326) on PostgreSQL; clean Text WKT fallback on SQLite."""

    impl = Text
    cache_ok = True

    def load_dialect_impl(self, dialect):
        if dialect.name == "postgresql":
            return dialect.type_descriptor(Geometry(geometry_type="POLYGON", srid=4326))
        return dialect.type_descriptor(Text())


PolygonGeometry = OptionalPostGISPolygon()


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class AnalysisRecord(Base):
    """Top-level disaster damage analysis run."""

    __tablename__ = "analyses"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    analysis_id: Mapped[str] = mapped_column(String(64), unique=True, nullable=False, index=True)
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="uploaded")
    model_type: Mapped[str | None] = mapped_column(String(32), nullable=True)
    model_status: Mapped[str | None] = mapped_column(String(32), nullable=True)
    is_smoke_test: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    model_warning: Mapped[str | None] = mapped_column(Text, nullable=True)
    width: Mapped[int] = mapped_column(Integer, nullable=False)
    height: Mapped[int] = mapped_column(Integer, nullable=False)
    georeferenced: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    geotransform_json: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    artifact_files_json: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    geojson_json: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    inference_time_ms: Mapped[float | None] = mapped_column(Float, nullable=True)
    explainability_target_class: Mapped[str | None] = mapped_column(String(64), nullable=True)
    explainability_disclaimer: Mapped[str | None] = mapped_column(Text, nullable=True)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=_utcnow)
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    images: Mapped[list[UploadedImage]] = relationship(
        back_populates="analysis", cascade="all, delete-orphan"
    )
    buildings: Mapped[list[BuildingPrediction]] = relationship(
        back_populates="analysis", cascade="all, delete-orphan"
    )
    statistics: Mapped[DamageStatistic | None] = relationship(
        back_populates="analysis", uselist=False, cascade="all, delete-orphan"
    )
    reports: Mapped[list[ReportRecord]] = relationship(
        back_populates="analysis", cascade="all, delete-orphan"
    )


class UploadedImage(Base):
    """Metadata and disk references for pre- and post-disaster uploaded imagery."""

    __tablename__ = "uploaded_images"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    analysis_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("analyses.analysis_id", ondelete="CASCADE"), nullable=False, index=True
    )
    role: Mapped[str] = mapped_column(String(16), nullable=False)  # 'pre' or 'post'
    original_filename: Mapped[str] = mapped_column(String(255), nullable=False)
    file_path: Mapped[str] = mapped_column(Text, nullable=False)
    width: Mapped[int] = mapped_column(Integer, nullable=False)
    height: Mapped[int] = mapped_column(Integer, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=_utcnow)

    analysis: Mapped[AnalysisRecord] = relationship(back_populates="images")


class BuildingPrediction(Base):
    """Per-building damage classification, uncertainty indicators, and optional PostGIS footprint."""

    __tablename__ = "building_predictions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    analysis_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("analyses.analysis_id", ondelete="CASCADE"), nullable=False, index=True
    )
    building_id: Mapped[int] = mapped_column(Integer, nullable=False)
    damage_class_id: Mapped[int] = mapped_column(Integer, nullable=False)
    damage_label: Mapped[str] = mapped_column(String(32), nullable=False)
    area_pixels: Mapped[int] = mapped_column(Integer, nullable=False)
    bbox_json: Mapped[list[int]] = mapped_column(JSON, nullable=False)
    centroid_x: Mapped[float] = mapped_column(Float, nullable=False)
    centroid_y: Mapped[float] = mapped_column(Float, nullable=False)
    mean_confidence: Mapped[float] = mapped_column(Float, nullable=False)
    mean_entropy: Mapped[float] = mapped_column(Float, nullable=False)
    prob_margin: Mapped[float] = mapped_column(Float, nullable=False)
    needs_manual_review: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    review_reason: Mapped[str | None] = mapped_column(Text, nullable=True)
    # Populated ONLY when verified georeferencing exists (NULL otherwise)
    geom: Mapped[Any | None] = mapped_column(PolygonGeometry, nullable=True)

    analysis: Mapped[AnalysisRecord] = relationship(back_populates="buildings")


class DamageStatistic(Base):
    """Aggregated building counts and severity percentages for an analysis."""

    __tablename__ = "damage_statistics"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    analysis_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("analyses.analysis_id", ondelete="CASCADE"), unique=True, nullable=False
    )
    total_buildings: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    affected_buildings: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    affected_percentage: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    manual_review_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    no_damage_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    minor_damage_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    major_damage_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    destroyed_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    mean_image_entropy: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    confidence_note: Mapped[str] = mapped_column(Text, nullable=False)

    analysis: Mapped[AnalysisRecord] = relationship(back_populates="statistics")


class ReportRecord(Base):
    """Generated PDF report reference stored in PostgreSQL."""

    __tablename__ = "reports"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    analysis_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("analyses.analysis_id", ondelete="CASCADE"), nullable=False, index=True
    )
    report_path: Mapped[str] = mapped_column(Text, nullable=False)
    generated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=_utcnow)

    analysis: Mapped[AnalysisRecord] = relationship(back_populates="reports")
