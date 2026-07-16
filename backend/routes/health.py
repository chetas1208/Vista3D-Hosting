"""Health endpoint."""

from __future__ import annotations

from fastapi import APIRouter

from ..models import JobStatus
from ..schemas import HealthResponse
from ..state import repo, settings
from ..utils.gpu import cuda_available, gpu_info, versions

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    workers = repo.list_workers()
    counts = repo.counts_by_status()
    gpus = gpu_info()

    db_status = "ok"
    try:
        repo.queue_depth()
    except Exception as exc:  # pragma: no cover
        db_status = f"error: {exc}"

    storage_status = "ok"
    try:
        settings.ensure_directories()
        if not settings.storage_root.exists():
            storage_status = "missing"
    except Exception as exc:  # pragma: no cover
        storage_status = f"error: {exc}"

    return HealthResponse(
        status="ok",
        database=db_status,
        storage=storage_status,
        cuda_available=cuda_available(),
        gpu_count=len(gpus),
        gpu_names=[g.get("name", "unknown") for g in gpus],
        gpus=gpus,
        model_loaded=any(w.get("model_loaded") for w in workers),
        workers=workers,
        queue_depth=repo.queue_depth(),
        active_jobs=counts.get(JobStatus.running.value, 0),
        completed_jobs=counts.get(JobStatus.completed.value, 0),
        failed_jobs=counts.get(JobStatus.failed.value, 0),
        job_counts=counts,
        versions=versions(),
    )
