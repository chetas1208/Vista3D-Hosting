"""Job status / result / metadata / preview / delete endpoints."""

from __future__ import annotations

import json
import logging
from pathlib import Path

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse

from ..models import JobStatus
from ..repository import job_prompt_dict
from ..schemas import (
    DeleteResponse,
    JobMetadataResponse,
    JobStatusResponse,
    PreviewResponse,
)
from ..services.storage import delete_job_dirs, job_preview_dir
from ..state import repo, settings
from ..utils.gpu import versions

logger = logging.getLogger("vista3d.api")
router = APIRouter(prefix="/api/v1/jobs", tags=["jobs"])


def _iso(dt) -> str | None:
    return dt.isoformat() if dt is not None else None


@router.get("/{job_id}", response_model=JobStatusResponse)
def job_status(endpoint_secret: str, job_id: str) -> JobStatusResponse:
    job = repo.get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found.")
    prompts = job_prompt_dict(job)
    base = f"/api/v1/jobs/{job_id}"
    completed = job.status == JobStatus.completed.value
    return JobStatusResponse(
        job_id=job.id,
        status=job.status,
        mode=job.mode,
        priority=job.priority or 0,
        gpu=job.gpu,
        worker_id=job.worker_id,
        label_prompt=prompts["label_prompt"],
        runtime_mode=job.model_name,  # model_name now contains runtime mode tag
        runtime_seconds=job.runtime_seconds,
        peak_memory_mb=job.peak_memory_mb,
        peak_gpu_mb=job.peak_memory_mb,
        error_message=job.error_message,
        created_at=_iso(job.created_at),
        started_at=_iso(job.started_at),
        completed_at=_iso(job.finished_at),
        output_available=bool(job.output_path and Path(job.output_path).exists()),
        preview_available=bool(job.preview_dir and Path(job.preview_dir).exists()),
        result_url=settings.url_for(f"{base}/result", secret=endpoint_secret) if completed else None,
        metadata_url=settings.url_for(f"{base}/metadata", secret=endpoint_secret),
        preview_url=settings.url_for(f"{base}/preview", secret=endpoint_secret),
        callback_status=job.callback_status or "none",
        callback_attempts=job.callback_attempts or 0,
        callback_last_status_code=job.callback_last_status_code,
        callback_error=job.callback_error,
    )


@router.get("/{job_id}/result")
def job_result(job_id: str):
    job = repo.get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found.")
    if job.status != JobStatus.completed.value or not job.output_path:
        raise HTTPException(status_code=409, detail=f"Job is '{job.status}', result not available.")
    out = Path(job.output_path)
    if not out.exists():
        raise HTTPException(status_code=410, detail="Result file missing on disk.")
    return FileResponse(path=str(out), media_type="application/gzip",
                        filename=f"{job_id}_segmentation.nii.gz")


@router.get("/{job_id}/metadata", response_model=JobMetadataResponse)
def job_metadata(job_id: str) -> JobMetadataResponse:
    job = repo.get_job_with_relations(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found.")
    prompts = job_prompt_dict(job)

    # Prefer the metadata.json written by the worker (richest detail).
    if job.metadata_path and Path(job.metadata_path).exists():
        try:
            data = json.loads(Path(job.metadata_path).read_text())
            return JobMetadataResponse(**{**_metadata_from_job(job, prompts).model_dump(), **data})
        except Exception:  # pragma: no cover
            pass
    return _metadata_from_job(job, prompts)


def _metadata_from_job(job, prompts) -> JobMetadataResponse:
    input_file = next((f for f in job.input_files if f.kind == "upload"), None)
    run = job.runs[-1] if job.runs else None
    preview_files = []
    if job.preview_dir and Path(job.preview_dir).exists():
        preview_files = [str(p) for p in sorted(Path(job.preview_dir).glob("*.png"))]
    output_files = [job.output_path] if job.output_path and Path(job.output_path).exists() else []

    def _load(v):
        return json.loads(v) if v else None

    output_labels = _load(run.output_labels) if run and run.output_labels else []
    return JobMetadataResponse(
        job_id=job.id,
        status=job.status,
        model_name=job.model_name,
        model_version=job.model_version,
        vista3d_config=str(settings.bundle_root / "configs" / "inference.json"),
        input_filename=job.input_filename,
        input_shape=_load(input_file.shape) if input_file and input_file.shape else (_load(run.input_shape) if run else None),
        input_spacing=_load(input_file.spacing) if input_file and input_file.spacing else (_load(run.input_spacing) if run else None),
        output_shape=_load(run.output_shape) if run and run.output_shape else None,
        output_labels=output_labels or [],
        mode=job.mode,
        label_prompt=prompts["label_prompt"],
        points=prompts["points"],
        point_labels=prompts["point_labels"],
        gpu=job.gpu,
        runtime_mode=job.model_name,
        runtime_seconds=job.runtime_seconds,
        peak_memory_mb=job.peak_memory_mb,
        peak_gpu_mb=job.peak_memory_mb,
        preprocessing={
            "resample_spacing": prompts["resample_spacing"] or settings.default_resample_spacing,
            "orientation": "RAS",
            "intensity_range": [-963.8247715525971, 1053.678477684517],
        },
        postprocessing={
            "roi_size": (run and _load(run.roi_size)) or prompts["roi_size"] or settings.default_roi_size,
            "sw_batch_size": (run.sw_batch_size if run else None) or settings.default_sw_batch_size,
            "overlap": (run.overlap if run else None) or settings.default_overlap,
            "amp_enabled": run.amp_enabled if run else settings.amp_enabled,
            "invert_to_original_space": True,
        },
        output_files=output_files,
        preview_files=preview_files,
        versions=versions(),
        created_at=_iso(job.created_at),
        completed_at=_iso(job.finished_at),
    )


@router.get("/{job_id}/preview", response_model=PreviewResponse)
def job_preview(endpoint_secret: str, job_id: str) -> PreviewResponse:
    job = repo.get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found.")
    pdir = job_preview_dir(settings, job_id)
    previews = []
    if pdir.exists():
        previews = [settings.url_for(f"/api/v1/jobs/{job_id}/preview/{p.name}", secret=endpoint_secret)
                    for p in sorted(pdir.glob("*.png"))]
    return PreviewResponse(job_id=job_id, previews=previews)


@router.get("/{job_id}/preview/{filename}")
def job_preview_image(job_id: str, filename: str):
    if "/" in filename or ".." in filename:
        raise HTTPException(status_code=400, detail="Invalid filename.")
    path = job_preview_dir(settings, job_id) / filename
    if not path.exists():
        raise HTTPException(status_code=404, detail="Preview image not found.")
    return FileResponse(path=str(path), media_type="image/png")


@router.delete("/{job_id}", response_model=DeleteResponse)
def delete_job(job_id: str) -> DeleteResponse:
    job = repo.get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found.")

    if job.status in (JobStatus.queued.value, JobStatus.running.value):
        new_status = repo.cancel_job(job_id)
        logger.info("job_cancelled", extra={"job_id": job_id, "status": new_status})
        return DeleteResponse(job_id=job_id, action="cancelled")

    # Completed/failed/cancelled -> delete files + DB row.
    removed = delete_job_dirs(settings, job_id)
    repo.delete_job(job_id)
    logger.info("job_deleted", extra={"job_id": job_id, "removed": len(removed)})
    return DeleteResponse(job_id=job_id, action="deleted", removed_paths=removed)
