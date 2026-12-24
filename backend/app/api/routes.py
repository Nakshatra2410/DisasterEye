"""Modular FastAPI REST endpoints for DisasterEye."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fastapi import APIRouter, BackgroundTasks, Depends, File, HTTPException, Response, UploadFile, status
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse

from backend.app.api.dependencies import (
    AnalysisRepositoryProtocol,
    get_analysis_repository,
    get_database_status,
    get_model_manager,
    get_storage_service,
)
from backend.app.core.config import Settings, get_settings
from backend.app.schemas.analysis import (
    AnalysisArtifactsSchema,
    AnalysisListItem,
    AnalysisResultResponse,
    AnalyzeRequest,
    DamageStatisticsSchema,
    HealthResponse,
    UploadResponse,
)
from backend.app.services.model_manager import ModelManager, ModelUnavailableError
from backend.app.services.report_service import generate_pdf_report
from backend.app.services.storage_service import StorageService

router = APIRouter(prefix="/api", tags=["DisasterEye"])


def _build_artifacts_schema(analysis_id: str, record: dict[str, Any]) -> AnalysisArtifactsSchema:
    files = record.get("artifact_files") or {}

    def _url(fname: str | None) -> str | None:
        return f"/api/files/{analysis_id}/{fname}" if fname else None

    return AnalysisArtifactsSchema(
        pre_image_url=f"/api/files/{analysis_id}/pre.png",
        post_image_url=f"/api/files/{analysis_id}/post.png",
        mask_url=_url(files.get("mask")),
        overlay_rgba_url=_url(files.get("overlay_rgba")),
        overlay_blended_url=_url(files.get("overlay_blended")),
        entropy_url=_url(files.get("entropy")),
        gradcam_pre_url=_url(files.get("gradcam_pre")),
        gradcam_post_url=_url(files.get("gradcam_post")),
        geojson_url=_url(files.get("geojson")),
        report_url=f"/api/report/{analysis_id}" if record.get("status") == "completed" else None,
    )


def _record_to_result_response(record: dict[str, Any]) -> AnalysisResultResponse:
    aid = record["analysis_id"]
    stats_dict = record.get("statistics")
    stats_obj = DamageStatisticsSchema(**stats_dict) if stats_dict else None
    return AnalysisResultResponse(
        analysis_id=aid,
        status=record["status"],
        model_type=record.get("model_type"),
        model_status=record.get("model_status"),
        is_smoke_test=bool(record.get("is_smoke_test", False)),
        model_warning=record.get("model_warning"),
        width=record["width"],
        height=record["height"],
        georeferenced=bool(record.get("georeferenced", False)),
        inference_time_ms=record.get("inference_time_ms"),
        created_at=record["created_at"],
        completed_at=record.get("completed_at"),
        error_message=record.get("error_message"),
        statistics=stats_obj,
        buildings=record.get("buildings", []),
        geojson=record.get("geojson"),
        artifacts=_build_artifacts_schema(aid, record),
        explainability_target_class=record.get("explainability_target_class"),
        explainability_disclaimer=record.get("explainability_disclaimer"),
    )


def _execute_and_persist_analysis(
    analysis_id: str,
    model_type: str,
    include_explainability: bool,
    repo: AnalysisRepositoryProtocol,
    manager: ModelManager,
) -> dict[str, Any]:
    record = repo.get(analysis_id)
    if record is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Analysis '{analysis_id}' not found.")

    try:
        updated = manager.run_analysis(
            record=record,
            model_type=model_type,  # type: ignore[arg-type]
            include_explainability=include_explainability,
        )
        repo.save(updated)
        return updated
    except ModelUnavailableError as exc:
        record["status"] = "failed"
        record["error_message"] = str(exc)
        repo.save(record)
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc
    except Exception as exc:
        record["status"] = "failed"
        record["error_message"] = f"Inference failed: {exc}"
        repo.save(record)
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=f"Inference failed: {exc}") from exc


@router.get("/health", response_model=HealthResponse)
def health_check(
    settings: Settings = Depends(get_settings),
    manager: ModelManager = Depends(get_model_manager),
    db_status: dict[str, Any] = Depends(get_database_status),
) -> HealthResponse:
    """Check API health, database connectivity, and U-Net / Siamese U-Net checkpoint status."""
    unet_avail = manager.get_availability("unet")
    siamese_avail = manager.get_availability("siamese")
    models_ok = unet_avail.status != "unavailable" or siamese_avail.status != "unavailable"
    db_ok = bool(db_status.get("connected", False))
    overall = "ok" if (models_ok and db_ok) else "degraded"
    return HealthResponse(
        status=overall,
        app_name=settings.app_name,
        version=settings.app_version,
        device=str(manager.device),
        database=db_status,
        models={"unet": unet_avail, "siamese": siamese_avail},
    )


@router.post("/upload", response_model=UploadResponse)
async def upload_paired_images(
    pre_image: UploadFile = File(..., description="Pre-disaster aerial/satellite image"),
    post_image: UploadFile = File(..., description="Post-disaster aerial/satellite image"),
    storage: StorageService = Depends(get_storage_service),
    repo: AnalysisRepositoryProtocol = Depends(get_analysis_repository),
) -> UploadResponse:
    """Upload and validate paired pre-disaster and post-disaster imagery."""
    record = await storage.save_uploaded_pair(pre_image, post_image)
    repo.save(record)
    aid = record["analysis_id"]
    return UploadResponse(
        analysis_id=aid,
        status=record["status"],
        pre_filename=record["pre_filename"],
        post_filename=record["post_filename"],
        width=record["width"],
        height=record["height"],
        georeferenced=record["georeferenced"],
        pre_image_url=f"/api/files/{aid}/pre.png",
        post_image_url=f"/api/files/{aid}/post.png",
        created_at=record["created_at"],
    )


@router.post("/analyze", response_model=AnalysisResultResponse)
async def analyze_pair(
    payload: AnalyzeRequest,
    background_tasks: BackgroundTasks,
    response: Response,
    repo: AnalysisRepositoryProtocol = Depends(get_analysis_repository),
    manager: ModelManager = Depends(get_model_manager),
) -> AnalysisResultResponse:
    """Run building damage assessment on a previously uploaded pre/post pair.

    Executes inference in a worker thread (`run_in_threadpool`) or background task
    (`async_mode=True`, returning HTTP 202) so the FastAPI event loop is never blocked.
    """
    record = repo.get(payload.analysis_id)
    if record is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Analysis '{payload.analysis_id}' not found. Upload images first.",
        )

    avail = manager.get_availability(payload.model_type)
    if avail.status == "unavailable":
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Model '{payload.model_type}' is unavailable (no trained checkpoint found).",
        )

    if payload.async_mode:
        record["status"] = "processing"
        record["model_type"] = payload.model_type
        repo.save(record)
        background_tasks.add_task(
            _execute_and_persist_analysis,
            payload.analysis_id,
            payload.model_type,
            payload.include_explainability,
            repo,
            manager,
        )
        response.status_code = status.HTTP_202_ACCEPTED
        return _record_to_result_response(record)

    updated = await run_in_threadpool(
        _execute_and_persist_analysis,
        payload.analysis_id,
        payload.model_type,
        payload.include_explainability,
        repo,
        manager,
    )
    return _record_to_result_response(updated)


@router.get("/results/{analysis_id}", response_model=AnalysisResultResponse)
def get_analysis_results(
    analysis_id: str,
    repo: AnalysisRepositoryProtocol = Depends(get_analysis_repository),
) -> AnalysisResultResponse:
    """Retrieve complete analysis results, building predictions, and artifact URLs."""
    record = repo.get(analysis_id)
    if record is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Analysis '{analysis_id}' not found.")
    return _record_to_result_response(record)


@router.get("/statistics/{analysis_id}", response_model=DamageStatisticsSchema)
def get_analysis_statistics(
    analysis_id: str,
    repo: AnalysisRepositoryProtocol = Depends(get_analysis_repository),
) -> DamageStatisticsSchema:
    """Retrieve damage category counts, percentages, and uncertainty statistics."""
    record = repo.get(analysis_id)
    if record is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Analysis '{analysis_id}' not found.")
    stats = record.get("statistics")
    if not stats:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Analysis '{analysis_id}' has not completed yet (status={record.get('status')}).",
        )
    return DamageStatisticsSchema(**stats)


@router.get("/report/{analysis_id}")
def download_pdf_report(
    analysis_id: str,
    settings: Settings = Depends(get_settings),
    repo: AnalysisRepositoryProtocol = Depends(get_analysis_repository),
) -> FileResponse:
    """Generate and stream a downloadable ReportLab PDF assessment report."""
    record = repo.get(analysis_id)
    if record is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Analysis '{analysis_id}' not found.")
    if record.get("status") != "completed":
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Cannot generate report before analysis completes (status={record.get('status')}).",
        )

    pdf_path = generate_pdf_report(record, settings.analyses_dir, settings.reports_dir)
    repo.save_report(analysis_id, str(pdf_path))
    return FileResponse(
        path=str(pdf_path),
        media_type="application/pdf",
        filename=pdf_path.name,
    )


@router.get("/analyses", response_model=list[AnalysisListItem])
def list_recent_analyses(
    limit: int = 50,
    repo: AnalysisRepositoryProtocol = Depends(get_analysis_repository),
) -> list[AnalysisListItem]:
    """List recent analyses for dashboard and history views."""
    records = repo.list_all(limit=limit)
    items: list[AnalysisListItem] = []
    for r in records:
        stats = r.get("statistics") or {}
        items.append(
            AnalysisListItem(
                analysis_id=r["analysis_id"],
                status=r["status"],
                model_type=r.get("model_type"),
                is_smoke_test=bool(r.get("is_smoke_test", False)),
                total_buildings=int(stats.get("total_buildings", 0)),
                affected_buildings=int(stats.get("affected_buildings", 0)),
                affected_percentage=float(stats.get("affected_percentage", 0.0)),
                created_at=r["created_at"],
                completed_at=r.get("completed_at"),
            )
        )
    return items


@router.get("/files/{analysis_id}/{filename}")
def get_analysis_artifact(
    analysis_id: str,
    filename: str,
    storage: StorageService = Depends(get_storage_service),
) -> FileResponse:
    """Serve stored input images, masks, overlays, Grad-CAMs, or GeoJSON artifacts safely."""
    file_path = storage.safe_artifact_path(analysis_id, filename)
    return FileResponse(path=str(file_path))


@router.get("/evaluation-summary")
def get_evaluation_summary() -> dict[str, Any]:
    """Return Phase 6 held-out test comparison results if generated."""
    eval_path = Path("documentation/phase6_evaluation_results.json")
    if not eval_path.is_file():
        return {"available": False}
    try:
        data = json.loads(eval_path.read_text(encoding="utf-8"))
        return {"available": True, **data}
    except Exception:
        return {"available": False}
