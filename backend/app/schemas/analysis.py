"""Pydantic request and response schemas for DisasterEye FastAPI endpoints."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

ModelType = Literal["siamese", "unet"]
ModelStatus = Literal["trained", "smoke_test", "unavailable"]
AnalysisStatus = Literal["uploaded", "processing", "completed", "failed"]


class ModelAvailability(BaseModel):
    model_type: ModelType
    status: ModelStatus
    checkpoint_path: str | None = None
    epoch_trained: int | None = None
    is_smoke_test: bool = False


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    app_name: str
    version: str
    device: str
    database: dict[str, Any] = Field(default_factory=dict)
    models: dict[ModelType, ModelAvailability]


class UploadResponse(BaseModel):
    analysis_id: str
    status: AnalysisStatus
    pre_filename: str
    post_filename: str
    width: int
    height: int
    georeferenced: bool
    pre_image_url: str
    post_image_url: str
    created_at: str


class AnalyzeRequest(BaseModel):
    analysis_id: str = Field(..., min_length=4, max_length=64)
    model_type: ModelType = "siamese"
    include_explainability: bool = True
    async_mode: bool = False


class BuildingPredictionSchema(BaseModel):
    building_id: int
    damage_class_id: int
    damage_label: str
    area_pixels: int
    bbox: list[int]
    centroid: list[float]
    mean_confidence: float
    mean_entropy: float
    prob_margin: float
    needs_manual_review: bool
    review_reason: str | None = None


class DamageStatisticsSchema(BaseModel):
    analysis_id: str
    total_buildings: int
    affected_buildings: int
    affected_percentage: float
    manual_review_count: int
    counts: dict[str, int]
    percentages: dict[str, float]
    mean_image_entropy: float
    confidence_note: str


class AnalysisArtifactsSchema(BaseModel):
    pre_image_url: str
    post_image_url: str
    mask_url: str | None = None
    overlay_rgba_url: str | None = None
    overlay_blended_url: str | None = None
    entropy_url: str | None = None
    gradcam_pre_url: str | None = None
    gradcam_post_url: str | None = None
    geojson_url: str | None = None
    report_url: str | None = None


class AnalysisResultResponse(BaseModel):
    analysis_id: str
    status: AnalysisStatus
    model_type: ModelType | None = None
    model_status: ModelStatus | None = None
    is_smoke_test: bool = False
    model_warning: str | None = None
    width: int
    height: int
    georeferenced: bool = False
    inference_time_ms: float | None = None
    created_at: str
    completed_at: str | None = None
    error_message: str | None = None
    statistics: DamageStatisticsSchema | None = None
    buildings: list[BuildingPredictionSchema] = []
    geojson: dict[str, Any] | None = None
    artifacts: AnalysisArtifactsSchema
    explainability_target_class: str | None = None
    explainability_disclaimer: str | None = None


class AnalysisListItem(BaseModel):
    analysis_id: str
    status: AnalysisStatus
    model_type: ModelType | None = None
    is_smoke_test: bool = False
    total_buildings: int = 0
    affected_buildings: int = 0
    affected_percentage: float = 0.0
    created_at: str
    completed_at: str | None = None
