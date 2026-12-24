"""PostgreSQL + PostGIS analysis repository implementing the same contract as FileAnalysisRepository."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from affine import Affine
from sqlalchemy import delete, select
from sqlalchemy.orm import Session, selectinload, sessionmaker

from backend.app.database.session import session_scope
from backend.app.models.db_models import (
    AnalysisRecord,
    BuildingPrediction,
    DamageStatistic,
    ReportRecord,
    UploadedImage,
)


def _parse_iso(ts: str | None) -> datetime | None:
    if not ts:
        return None
    return datetime.fromisoformat(ts)


def _building_polygon_wkt(bbox: list[int], geotransform: dict[str, Any] | None) -> str | None:
    """Convert pixel bbox to EWKT WGS-84 Polygon ONLY when real geotransform exists."""
    if not geotransform or "gdal" not in geotransform:
        return None
    affine = Affine.from_gdal(*geotransform["gdal"])
    x0, y0, x1, y1 = bbox
    gx0, gy0 = affine @ (x0, y0)
    gx1, gy1 = affine @ (x1, y1)
    return (
        f"SRID=4326;POLYGON(({gx0} {gy0}, {gx1} {gy0}, "
        f"{gx1} {gy1}, {gx0} {gy1}, {gx0} {gy0}))"
    )


class DatabaseAnalysisRepository:
    """SQLAlchemy-backed repository persisting analysis metadata, stats, buildings, and reports."""

    def __init__(self, session_factory: sessionmaker[Session]) -> None:
        self.session_factory = session_factory

    def save(self, record: dict[str, Any]) -> None:
        """Upsert an analysis record along with images, statistics, and building predictions."""
        aid = record["analysis_id"]
        with session_scope(self.session_factory) as session:
            existing = session.scalar(select(AnalysisRecord).where(AnalysisRecord.analysis_id == aid))
            if existing is None:
                existing = AnalysisRecord(
                    analysis_id=aid,
                    width=record["width"],
                    height=record["height"],
                    created_at=_parse_iso(record.get("created_at")) or datetime.now(timezone.utc),
                )
                session.add(existing)

            existing.status = record["status"]
            existing.model_type = record.get("model_type")
            existing.model_status = record.get("model_status")
            existing.is_smoke_test = bool(record.get("is_smoke_test", False))
            existing.model_warning = record.get("model_warning")
            existing.width = int(record["width"])
            existing.height = int(record["height"])
            existing.georeferenced = bool(record.get("georeferenced", False))
            existing.geotransform_json = record.get("geotransform")
            existing.artifact_files_json = record.get("artifact_files")
            existing.geojson_json = record.get("geojson")
            existing.inference_time_ms = record.get("inference_time_ms")
            existing.explainability_target_class = record.get("explainability_target_class")
            existing.explainability_disclaimer = record.get("explainability_disclaimer")
            existing.error_message = record.get("error_message")
            existing.completed_at = _parse_iso(record.get("completed_at"))

            # Ensure uploaded images are stored once
            session.execute(delete(UploadedImage).where(UploadedImage.analysis_id == aid))
            session.add(
                UploadedImage(
                    analysis_id=aid,
                    role="pre",
                    original_filename=record["pre_filename"],
                    file_path=record["pre_png_path"],
                    width=int(record["width"]),
                    height=int(record["height"]),
                )
            )
            session.add(
                UploadedImage(
                    analysis_id=aid,
                    role="post",
                    original_filename=record["post_filename"],
                    file_path=record["post_png_path"],
                    width=int(record["width"]),
                    height=int(record["height"]),
                )
            )

            # Upsert statistics if present
            stats = record.get("statistics")
            if stats:
                session.execute(delete(DamageStatistic).where(DamageStatistic.analysis_id == aid))
                counts = stats.get("counts", {})
                session.add(
                    DamageStatistic(
                        analysis_id=aid,
                        total_buildings=int(stats["total_buildings"]),
                        affected_buildings=int(stats["affected_buildings"]),
                        affected_percentage=float(stats["affected_percentage"]),
                        manual_review_count=int(stats["manual_review_count"]),
                        no_damage_count=int(counts.get("no-damage", 0)),
                        minor_damage_count=int(counts.get("minor-damage", 0)),
                        major_damage_count=int(counts.get("major-damage", 0)),
                        destroyed_count=int(counts.get("destroyed", 0)),
                        mean_image_entropy=float(stats["mean_image_entropy"]),
                        confidence_note=stats["confidence_note"],
                    )
                )

            # Replace building predictions for this analysis
            buildings = record.get("buildings")
            if buildings is not None:
                session.execute(delete(BuildingPrediction).where(BuildingPrediction.analysis_id == aid))
                geo_meta = record.get("geotransform")
                for b in buildings:
                    wkt_geom = _building_polygon_wkt(b["bbox"], geo_meta)
                    session.add(
                        BuildingPrediction(
                            analysis_id=aid,
                            building_id=int(b["building_id"]),
                            damage_class_id=int(b["damage_class_id"]),
                            damage_label=b["damage_label"],
                            area_pixels=int(b["area_pixels"]),
                            bbox_json=b["bbox"],
                            centroid_x=float(b["centroid"][0]),
                            centroid_y=float(b["centroid"][1]),
                            mean_confidence=float(b["mean_confidence"]),
                            mean_entropy=float(b["mean_entropy"]),
                            prob_margin=float(b["prob_margin"]),
                            needs_manual_review=bool(b["needs_manual_review"]),
                            review_reason=b.get("review_reason"),
                            geom=wkt_geom,
                        )
                    )

    def save_report(self, analysis_id: str, report_path: str) -> None:
        """Persist generated PDF report path in the reports table."""
        with session_scope(self.session_factory) as session:
            session.add(ReportRecord(analysis_id=analysis_id, report_path=report_path))

    @staticmethod
    def _to_dict(row: AnalysisRecord) -> dict[str, Any]:
        pre_img = next((img for img in row.images if img.role == "pre"), None)
        post_img = next((img for img in row.images if img.role == "post"), None)

        stats_dict = None
        if row.statistics is not None:
            s = row.statistics
            total = max(s.total_buildings, 1)
            counts = {
                "no-damage": s.no_damage_count,
                "minor-damage": s.minor_damage_count,
                "major-damage": s.major_damage_count,
                "destroyed": s.destroyed_count,
            }
            pcts = {
                k: round(100.0 * v / total, 2) if s.total_buildings > 0 else 0.0
                for k, v in counts.items()
            }
            stats_dict = {
                "analysis_id": row.analysis_id,
                "total_buildings": s.total_buildings,
                "affected_buildings": s.affected_buildings,
                "affected_percentage": s.affected_percentage,
                "manual_review_count": s.manual_review_count,
                "counts": counts,
                "percentages": pcts,
                "mean_image_entropy": s.mean_image_entropy,
                "confidence_note": s.confidence_note,
            }

        buildings_list = [
            {
                "building_id": b.building_id,
                "damage_class_id": b.damage_class_id,
                "damage_label": b.damage_label,
                "area_pixels": b.area_pixels,
                "bbox": b.bbox_json,
                "centroid": [b.centroid_x, b.centroid_y],
                "mean_confidence": b.mean_confidence,
                "mean_entropy": b.mean_entropy,
                "prob_margin": b.prob_margin,
                "needs_manual_review": b.needs_manual_review,
                "review_reason": b.review_reason,
            }
            for b in sorted(row.buildings, key=lambda x: x.building_id)
        ]

        return {
            "analysis_id": row.analysis_id,
            "status": row.status,
            "model_type": row.model_type,
            "model_status": row.model_status,
            "is_smoke_test": row.is_smoke_test,
            "model_warning": row.model_warning,
            "width": row.width,
            "height": row.height,
            "georeferenced": row.georeferenced,
            "geotransform": row.geotransform_json,
            "artifact_files": row.artifact_files_json,
            "geojson": row.geojson_json,
            "inference_time_ms": row.inference_time_ms,
            "explainability_target_class": row.explainability_target_class,
            "explainability_disclaimer": row.explainability_disclaimer,
            "error_message": row.error_message,
            "pre_filename": pre_img.original_filename if pre_img else "pre.png",
            "post_filename": post_img.original_filename if post_img else "post.png",
            "pre_png_path": pre_img.file_path if pre_img else "",
            "post_png_path": post_img.file_path if post_img else "",
            "created_at": row.created_at.isoformat(),
            "completed_at": row.completed_at.isoformat() if row.completed_at else None,
            "statistics": stats_dict,
            "buildings": buildings_list,
        }

    def get(self, analysis_id: str) -> dict[str, Any] | None:
        with self.session_factory() as session:
            stmt = (
                select(AnalysisRecord)
                .where(AnalysisRecord.analysis_id == analysis_id)
                .options(
                    selectinload(AnalysisRecord.images),
                    selectinload(AnalysisRecord.statistics),
                    selectinload(AnalysisRecord.buildings),
                )
            )
            row = session.scalar(stmt)
            return self._to_dict(row) if row is not None else None

    def list_all(self, limit: int = 50) -> list[dict[str, Any]]:
        with self.session_factory() as session:
            stmt = (
                select(AnalysisRecord)
                .options(
                    selectinload(AnalysisRecord.images),
                    selectinload(AnalysisRecord.statistics),
                    selectinload(AnalysisRecord.buildings),
                )
                .order_by(AnalysisRecord.created_at.desc())
                .limit(limit)
            )
            rows = session.scalars(stmt).all()
            return [self._to_dict(r) for r in rows]
