"""Schemas for health checks and de-identified analysis history."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Optional

from pydantic import BaseModel


class HealthResponse(BaseModel):
    """Service readiness and component availability summary."""

    status: str
    app_name: str
    environment: str
    imaging_model: str
    imaging_device: str
    ocr_engine: str
    database: Dict[str, Any]


class HistoryRecordItem(BaseModel):
    """Strictly de-identified historical analysis record."""

    id: str
    created_at: datetime
    pipeline: str
    input_format: str
    content_sha256: str
    overall_status: str
    model_or_method: str
    processing_time_ms: float
    summary_payload: Dict[str, Any]


class HistoryResponse(BaseModel):
    """Paginated/recent de-identified analysis history list."""

    count: int
    records: List[HistoryRecordItem]
    database_connected: bool
    note: Optional[str] = None
