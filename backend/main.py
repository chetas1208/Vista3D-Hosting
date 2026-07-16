"""FastAPI application entrypoint.

The API server validates input, stores uploads, and enqueues jobs in the shared
database. It never runs GPU inference itself — that is done by the worker
processes (``python -m backend.worker --gpu N``). This keeps the API responsive
and lets jobs survive an API restart.
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import APIRouter, Depends, FastAPI, HTTPException, Path
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from .database import init_db
from .routes import health as health_routes
from .routes import jobs as jobs_routes
from .routes import segment as segment_routes
from .services.endpoint import endpoint_base_url, ensure_endpoint_secret
from .state import repo, settings
from .utils.logging import configure_logging

logger = logging.getLogger("vista3d.api")


@asynccontextmanager
async def lifespan(app: FastAPI):
    configure_logging(settings.log_level, settings.logs_dir, component="api")
    settings.ensure_directories()
    init_db()
    secret = ensure_endpoint_secret(repo, settings)
    base_url = endpoint_base_url(settings, secret)
    logger.info(
        "api_startup",
        extra={
            "storage_root": str(settings.storage_root),
            "database": settings.resolved_database_url,
            "queue_backend": settings.queue_backend,
        },
    )
    # Print the capability URL once, clearly (shows up in the nohup api.log).
    print(
        "\n========================================================\n"
        "VISTA-3D API is running.\n"
        "Unique API base URL:\n"
        f"{base_url}\n"
        f"(also saved to {settings.storage_root}/active_endpoint.txt)\n"
        "========================================================\n",
        flush=True,
    )
    yield


app = FastAPI(
    title="VISTA-3D Inference API",
    version="0.3.0",
    description="Self-hosted MONAI/NVIDIA VISTA-3D CT segmentation API (no authentication; secret capability URL).",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


def verify_endpoint_secret(endpoint_secret: str = Path(...)) -> str:
    """Reject unknown/disabled secrets with a plain 404 (no information leak)."""
    if not repo.is_secret_active(endpoint_secret):
        raise HTTPException(status_code=404, detail="Not Found")
    return endpoint_secret


# Every route lives under the secret capability prefix: /x/{endpoint_secret}/...
secured = APIRouter(prefix="/x/{endpoint_secret}", dependencies=[Depends(verify_endpoint_secret)])
secured.include_router(health_routes.router)
secured.include_router(segment_routes.router)
secured.include_router(jobs_routes.router)
app.include_router(secured)


@app.exception_handler(Exception)
async def _unhandled(_request, exc: Exception):  # pragma: no cover - safety net
    logger.exception("unhandled_error")
    return JSONResponse(status_code=500, content={"detail": "Internal server error."})
