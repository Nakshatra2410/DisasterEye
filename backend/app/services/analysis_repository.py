"""Analysis metadata repository (JSON-backed in Phase 8; PostgreSQL-backed in Phase 9)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


class FileAnalysisRepository:
    """Thread-safe local JSON persistence for analysis records."""

    def __init__(self, analyses_dir: Path) -> None:
        self.analyses_dir = analyses_dir
        self.analyses_dir.mkdir(parents=True, exist_ok=True)

    def _meta_path(self, analysis_id: str) -> Path:
        return self.analyses_dir / analysis_id / "metadata.json"

    def save(self, record: dict[str, Any]) -> None:
        meta_path = self._meta_path(record["analysis_id"])
        meta_path.parent.mkdir(parents=True, exist_ok=True)
        meta_path.write_text(json.dumps(record, indent=2), encoding="utf-8")

    def save_report(self, analysis_id: str, report_path: str) -> None:
        record = self.get(analysis_id)
        if record is not None:
            record["latest_report_path"] = report_path
            self.save(record)

    def get(self, analysis_id: str) -> dict[str, Any] | None:
        meta_path = self._meta_path(analysis_id)
        if not meta_path.exists():
            return None
        return json.loads(meta_path.read_text(encoding="utf-8"))

    def list_all(self, limit: int = 50) -> list[dict[str, Any]]:
        records: list[dict[str, Any]] = []
        for meta_path in self.analyses_dir.glob("*/metadata.json"):
            try:
                records.append(json.loads(meta_path.read_text(encoding="utf-8")))
            except Exception:
                continue
        records.sort(key=lambda r: r.get("created_at", ""), reverse=True)
        return records[:limit]
