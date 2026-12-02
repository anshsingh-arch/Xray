"""De-identified SQLAlchemy ORM models (no PHI stored)."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict

from sqlalchemy import JSON, DateTime, Float, String
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    """Declarative base for XRay Intelligence ORM models."""


class AnalysisRecord(Base):
    """Stores strictly de-identified technical metadata and structured findings summaries.

    Never stores raw uploaded files, original filenames, DICOM patient tags, or raw report prose.
    """

    __tablename__ = "analysis_records"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
        index=True,
    )
    pipeline: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    input_format: Mapped[str] = mapped_column(String(32), nullable=False)
    content_sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    overall_status: Mapped[str] = mapped_column(String(32), nullable=False)
    model_or_method: Mapped[str] = mapped_column(String(64), nullable=False)
    processing_time_ms: Mapped[float] = mapped_column(Float, nullable=False)
    summary_payload: Mapped[Dict[str, Any]] = mapped_column(JSON, nullable=False)
