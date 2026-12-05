"""FastAPI application entrypoint for XRay Intelligence."""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.app.api.multibone_routes import multibone_router
from backend.app.api.routes import router as api_router
from backend.app.core.config import get_settings
from backend.app.database.session import init_db


@asynccontextmanager
async def lifespan(_: FastAPI):
    """Initialize database schema on startup if PostgreSQL is reachable."""
    init_db()
    yield


def create_app() -> FastAPI:
    """Build and configure the FastAPI application instance."""
    settings = get_settings()
    app = FastAPI(
        title=settings.app_name,
        version="0.1.0",
        description=(
            "Research & educational prototype for adult frontal chest X-ray inference "
            "(TorchXRayVision DenseNet121) and radiology report extraction/NLP."
        ),
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origin_list,
        allow_credentials=True,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["*"],
    )

    app.include_router(api_router)
    app.include_router(multibone_router)
    return app


app = create_app()
