"""Upload validation and local artifact storage service."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from fastapi import HTTPException, UploadFile, status

from backend.app.core.config import Settings
from backend.ml.inference.geospatial import extract_geotransform_from_image, lookup_xview_geotransform


class StorageService:
    """Validates paired image uploads and manages per-analysis file storage."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.settings.analyses_dir.mkdir(parents=True, exist_ok=True)
        self.settings.reports_dir.mkdir(parents=True, exist_ok=True)

    def analysis_folder(self, analysis_id: str) -> Path:
        return self.settings.analyses_dir / analysis_id

    def safe_artifact_path(self, analysis_id: str, filename: str) -> Path:
        """Resolve an artifact path strictly within the analysis directory (blocks traversal)."""
        folder = self.analysis_folder(analysis_id).resolve()
        candidate = (folder / filename).resolve()
        if candidate.parent != folder and folder not in candidate.parents:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid artifact path.")
        if not candidate.is_file():
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Artifact not found.")
        return candidate

    async def _read_and_validate_image(self, upload: UploadFile, role: str) -> tuple[bytes, np.ndarray, str]:
        if not upload.filename:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Missing filename for {role} image.",
            )

        ext = Path(upload.filename).suffix.lower()
        if ext not in self.settings.allowed_extensions:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Unsupported file type '{ext}' for {role} image. Allowed: {self.settings.allowed_extensions}",
            )

        raw_bytes = await upload.read()
        if not raw_bytes:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Uploaded {role} image is empty.",
            )
        if len(raw_bytes) > self.settings.max_upload_bytes:
            raise HTTPException(
                status_code=status.HTTP_413_CONTENT_ENTITY_TOO_LARGE
                if hasattr(status, "HTTP_413_CONTENT_ENTITY_TOO_LARGE")
                else status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                detail=f"{role} image exceeds maximum size of {self.settings.max_upload_bytes // (1024 * 1024)} MB.",
            )

        np_buf = np.frombuffer(raw_bytes, dtype=np.uint8)
        bgr = cv2.imdecode(np_buf, cv2.IMREAD_COLOR)
        if bgr is None or bgr.size == 0:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Corrupt or unreadable {role} image file.",
            )

        return raw_bytes, bgr, Path(upload.filename).name

    async def save_uploaded_pair(
        self,
        pre_file: UploadFile,
        post_file: UploadFile,
    ) -> dict[str, Any]:
        """Validate pre/post image pair, check matching dimensions, and persist originals."""
        pre_bytes, pre_bgr, pre_name = await self._read_and_validate_image(pre_file, "pre-disaster")
        post_bytes, post_bgr, post_name = await self._read_and_validate_image(post_file, "post-disaster")

        pre_h, pre_w = pre_bgr.shape[:2]
        post_h, post_w = post_bgr.shape[:2]
        if (pre_h, pre_w) != (post_h, post_w):
            raise HTTPException(
                status_code=getattr(status, "HTTP_422_UNPROCESSABLE_CONTENT", 422),
                detail=(
                    f"Image dimensions mismatch: pre-disaster is {pre_w}x{pre_h}, "
                    f"but post-disaster is {post_w}x{post_h}."
                ),
            )

        analysis_id = uuid.uuid4().hex[:12]
        folder = self.analysis_folder(analysis_id)
        folder.mkdir(parents=True, exist_ok=True)

        pre_ext = Path(pre_name).suffix.lower() or ".png"
        post_ext = Path(post_name).suffix.lower() or ".png"
        pre_disk = folder / f"pre_original{pre_ext}"
        post_disk = folder / f"post_original{post_ext}"
        pre_disk.write_bytes(pre_bytes)
        post_disk.write_bytes(post_bytes)

        # Normalize to RGB PNGs for uniform frontend & PDF embedding
        pre_png = folder / "pre.png"
        post_png = folder / "post.png"
        cv2.imwrite(str(pre_png), pre_bgr)
        cv2.imwrite(str(post_png), post_bgr)

        # Detect real georeferencing (GeoTIFF metadata or xView2 geotransform filename match)
        geo_info = extract_geotransform_from_image(post_disk)
        if geo_info is None:
            geo_info = lookup_xview_geotransform(post_name, self.settings.geotransforms_json)

        geo_payload = None
        if geo_info is not None:
            affine, crs_str = geo_info
            geo_payload = {"gdal": list(affine.to_gdal()), "crs": crs_str}

        created_at = datetime.now(timezone.utc).isoformat()
        return {
            "analysis_id": analysis_id,
            "status": "uploaded",
            "pre_filename": pre_name,
            "post_filename": post_name,
            "pre_png_path": str(pre_png),
            "post_png_path": str(post_png),
            "width": int(post_w),
            "height": int(post_h),
            "georeferenced": geo_payload is not None,
            "geotransform": geo_payload,
            "created_at": created_at,
        }
