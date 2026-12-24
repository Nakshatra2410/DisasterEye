"""Initial DisasterEye PostgreSQL + PostGIS schema.

Revision ID: 0001_initial_schema
Revises:
Create Date: 2026-12-24
"""

from __future__ import annotations

import geoalchemy2
import sqlalchemy as sa
from alembic import op

revision = "0001_initial_schema"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "analyses",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("analysis_id", sa.String(length=64), nullable=False),
        sa.Column("status", sa.String(length=32), nullable=False),
        sa.Column("model_type", sa.String(length=32), nullable=True),
        sa.Column("model_status", sa.String(length=32), nullable=True),
        sa.Column("is_smoke_test", sa.Boolean(), nullable=False),
        sa.Column("model_warning", sa.Text(), nullable=True),
        sa.Column("width", sa.Integer(), nullable=False),
        sa.Column("height", sa.Integer(), nullable=False),
        sa.Column("georeferenced", sa.Boolean(), nullable=False),
        sa.Column("geotransform_json", sa.JSON(), nullable=True),
        sa.Column("artifact_files_json", sa.JSON(), nullable=True),
        sa.Column("geojson_json", sa.JSON(), nullable=True),
        sa.Column("inference_time_ms", sa.Float(), nullable=True),
        sa.Column("explainability_target_class", sa.String(length=64), nullable=True),
        sa.Column("explainability_disclaimer", sa.Text(), nullable=True),
        sa.Column("error_message", sa.Text(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("completed_at", sa.DateTime(timezone=True), nullable=True),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(op.f("ix_analyses_analysis_id"), "analyses", ["analysis_id"], unique=True)

    op.create_table(
        "uploaded_images",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("analysis_id", sa.String(length=64), nullable=False),
        sa.Column("role", sa.String(length=16), nullable=False),
        sa.Column("original_filename", sa.String(length=255), nullable=False),
        sa.Column("file_path", sa.Text(), nullable=False),
        sa.Column("width", sa.Integer(), nullable=False),
        sa.Column("height", sa.Integer(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["analysis_id"], ["analyses.analysis_id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(op.f("ix_uploaded_images_analysis_id"), "uploaded_images", ["analysis_id"], unique=False)

    bind = op.get_bind()
    geom_type = (
        geoalchemy2.types.Geometry(
            geometry_type="POLYGON",
            srid=4326,
            from_text="ST_GeomFromEWKT",
            name="geometry",
        )
        if bind.dialect.name == "postgresql"
        else sa.Text()
    )

    op.create_table(
        "building_predictions",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("analysis_id", sa.String(length=64), nullable=False),
        sa.Column("building_id", sa.Integer(), nullable=False),
        sa.Column("damage_class_id", sa.Integer(), nullable=False),
        sa.Column("damage_label", sa.String(length=32), nullable=False),
        sa.Column("area_pixels", sa.Integer(), nullable=False),
        sa.Column("bbox_json", sa.JSON(), nullable=False),
        sa.Column("centroid_x", sa.Float(), nullable=False),
        sa.Column("centroid_y", sa.Float(), nullable=False),
        sa.Column("mean_confidence", sa.Float(), nullable=False),
        sa.Column("mean_entropy", sa.Float(), nullable=False),
        sa.Column("prob_margin", sa.Float(), nullable=False),
        sa.Column("needs_manual_review", sa.Boolean(), nullable=False),
        sa.Column("review_reason", sa.Text(), nullable=True),
        sa.Column("geom", geom_type, nullable=True),
        sa.ForeignKeyConstraint(["analysis_id"], ["analyses.analysis_id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        op.f("ix_building_predictions_analysis_id"),
        "building_predictions",
        ["analysis_id"],
        unique=False,
    )

    op.create_table(
        "damage_statistics",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("analysis_id", sa.String(length=64), nullable=False),
        sa.Column("total_buildings", sa.Integer(), nullable=False),
        sa.Column("affected_buildings", sa.Integer(), nullable=False),
        sa.Column("affected_percentage", sa.Float(), nullable=False),
        sa.Column("manual_review_count", sa.Integer(), nullable=False),
        sa.Column("no_damage_count", sa.Integer(), nullable=False),
        sa.Column("minor_damage_count", sa.Integer(), nullable=False),
        sa.Column("major_damage_count", sa.Integer(), nullable=False),
        sa.Column("destroyed_count", sa.Integer(), nullable=False),
        sa.Column("mean_image_entropy", sa.Float(), nullable=False),
        sa.Column("confidence_note", sa.Text(), nullable=False),
        sa.ForeignKeyConstraint(["analysis_id"], ["analyses.analysis_id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("analysis_id"),
    )

    op.create_table(
        "reports",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("analysis_id", sa.String(length=64), nullable=False),
        sa.Column("report_path", sa.Text(), nullable=False),
        sa.Column("generated_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["analysis_id"], ["analyses.analysis_id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(op.f("ix_reports_analysis_id"), "reports", ["analysis_id"], unique=False)


def downgrade() -> None:
    op.drop_index(op.f("ix_reports_analysis_id"), table_name="reports")
    op.drop_table("reports")
    op.drop_table("damage_statistics")
    op.drop_index(op.f("ix_building_predictions_analysis_id"), table_name="building_predictions")
    op.drop_table("building_predictions")
    op.drop_index(op.f("ix_uploaded_images_analysis_id"), table_name="uploaded_images")
    op.drop_table("uploaded_images")
    op.drop_index(op.f("ix_analyses_analysis_id"), table_name="analyses")
    op.drop_table("analyses")
