"""Database engine, session lifecycle, and repository helpers."""

from __future__ import annotations

from typing import Any, Dict, Generator, List, Optional

from sqlalchemy import create_engine, desc, text
from sqlalchemy.engine import Engine
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, sessionmaker

from backend.app.core.config import get_settings
from backend.app.core.logging import get_app_logger
from backend.app.models.analysis_record import AnalysisRecord, Base
from backend.app.schemas.report import RadiologyReportAnalysisResponse
from backend.app.schemas.xray import XRayAnalysisResponse


logger = get_app_logger("xray_intelligence.db")

_engine: Optional[Engine] = None
_SessionLocal: Optional[sessionmaker[Session]] = None


def configure_database(database_url: Optional[str] = None) -> Engine:
    """Create or reconfigure SQLAlchemy engine and session factory."""
    global _engine, _SessionLocal
    url = database_url or get_settings().database_url
    connect_args: Dict[str, Any] = {}
    if url.startswith("sqlite"):
        connect_args["check_same_thread"] = False
    else:
        connect_args["connect_timeout"] = 3

    _engine = create_engine(url, pool_pre_ping=True, connect_args=connect_args)
    _SessionLocal = sessionmaker(bind=_engine, autoflush=False, autocommit=False, expire_on_commit=False)
    return _engine


def get_engine() -> Engine:
    if _engine is None:
        return configure_database()
    return _engine


def get_session_factory() -> sessionmaker[Session]:
    if _SessionLocal is None:
        configure_database()
    assert _SessionLocal is not None
    return _SessionLocal


def init_db() -> bool:
    """Create tables if database is reachable; returns True on success."""
    try:
        engine = get_engine()
        Base.metadata.create_all(bind=engine)
        return True
    except SQLAlchemyError as exc:
        logger.warning("Database initialization skipped/unavailable: %s", type(exc).__name__)
        return False


def check_db_health() -> Dict[str, Any]:
    """Verify PostgreSQL connectivity without leaking credentials."""
    try:
        engine = get_engine()
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        return {"connected": True, "dialect": engine.dialect.name}
    except SQLAlchemyError as exc:
        return {"connected": False, "error": type(exc).__name__}


def get_db() -> Generator[Session, None, None]:
    factory = get_session_factory()
    db = factory()
    try:
        yield db
    finally:
        db.close()


def save_xray_record(
    db: Session,
    result: XRayAnalysisResponse,
    content_sha256: str,
) -> Optional[AnalysisRecord]:
    """Persist de-identified X-ray analysis summary (no image bytes, no filenames, no PHI)."""
    top_findings = [
        {"label": f.label, "score": f.score, "status": f.status}
        for f in result.findings[:5]
    ]
    payload: Dict[str, Any] = {
        "quality_status": result.quality.status,
        "quality_acceptable": result.quality.is_acceptable,
        "dimensions": f"{result.quality.width}x{result.quality.height}",
        "abstention_reasons": result.abstention_reasons,
        "top_findings": top_findings,
        "possible_findings": result.possible_findings,
    }
    record = AnalysisRecord(
        id=result.analysis_id,
        pipeline=result.pipeline,
        input_format=result.input_format,
        content_sha256=content_sha256,
        overall_status=result.overall_status,
        model_or_method=result.model_name,
        processing_time_ms=result.processing_time_ms,
        summary_payload=payload,
    )
    try:
        db.add(record)
        db.commit()
        db.refresh(record)
        return record
    except SQLAlchemyError as exc:
        db.rollback()
        logger.warning("Failed to persist de-identified X-ray record: %s", type(exc).__name__)
        return None


def save_report_record(
    db: Session,
    result: RadiologyReportAnalysisResponse,
    content_sha256: str,
) -> Optional[AnalysisRecord]:
    """Persist strictly de-identified report analysis summary (no raw report text, no filenames, no PHI)."""
    payload: Dict[str, Any] = {
        "ocr_used": result.ocr_metrics.ocr_used,
        "ocr_reliable": result.ocr_metrics.reliable,
        "ocr_mean_confidence": result.ocr_metrics.mean_confidence,
        "section_names": [s.name for s in result.sections],
        "finding_counts": {
            "present": sum(1 for f in result.extracted_findings if f.status == "present"),
            "absent_negated": sum(1 for f in result.extracted_findings if f.status == "absent_negated"),
            "uncertain": sum(1 for f in result.extracted_findings if f.status == "uncertain"),
        },
        "findings_summary": [
            {"term": f.term, "status": f.status, "section": f.section}
            for f in result.extracted_findings
        ],
        "recommendation_count": len(result.recommendations),
    }
    record = AnalysisRecord(
        id=result.analysis_id,
        pipeline=result.pipeline,
        input_format=result.input_format,
        content_sha256=content_sha256,
        overall_status=result.reliability_status,
        model_or_method=result.extraction_method,
        processing_time_ms=result.processing_time_ms,
        summary_payload=payload,
    )
    try:
        db.add(record)
        db.commit()
        db.refresh(record)
        return record
    except SQLAlchemyError as exc:
        db.rollback()
        logger.warning("Failed to persist de-identified report record: %s", type(exc).__name__)
        return None


def list_analysis_records(db: Session, limit: int = 50) -> List[AnalysisRecord]:
    """List recent de-identified analysis records."""
    try:
        return (
            db.query(AnalysisRecord)
            .order_by(desc(AnalysisRecord.created_at))
            .limit(min(max(limit, 1), 200))
            .all()
        )
    except SQLAlchemyError as exc:
        logger.warning("Failed to query analysis history: %s", type(exc).__name__)
        return []
