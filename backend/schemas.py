"""Pydantic response schemas."""

from __future__ import annotations

from typing import Any, List, Optional

from pydantic import BaseModel


class SubmitResponse(BaseModel):
    job_id: str
    status: str
    status_url: str
    result_url: str
    metadata_url: str
    preview_url: Optional[str] = None


class JobStatusResponse(BaseModel):
    job_id: str
    status: str
    mode: str
    priority: int = 0
    gpu: Optional[int] = None
    worker_id: Optional[str] = None
    label_prompt: Optional[List[int]] = None
    runtime_mode: Optional[str] = None
    runtime_seconds: Optional[float] = None
    peak_memory_mb: Optional[float] = None
    peak_gpu_mb: Optional[float] = None
    error_message: Optional[str] = None
    created_at: Optional[str] = None
    started_at: Optional[str] = None
    completed_at: Optional[str] = None
    output_available: bool = False
    preview_available: bool = False
    result_url: Optional[str] = None
    metadata_url: Optional[str] = None
    preview_url: Optional[str] = None
    callback_status: str = "none"
    callback_attempts: int = 0
    callback_last_status_code: Optional[int] = None
    callback_error: Optional[str] = None


class JobMetadataResponse(BaseModel):
    job_id: str
    status: str
    model_name: Optional[str] = None
    model_version: Optional[str] = None
    vista3d_config: Optional[str] = None
    input_filename: str
    input_shape: Optional[List[int]] = None
    input_spacing: Optional[List[float]] = None
    output_shape: Optional[List[int]] = None
    output_labels: List[int] = []
    output_label_names: dict[str, str] = {}
    mode: str
    label_prompt: Optional[List[int]] = None
    points: Optional[List[List[int]]] = None
    point_labels: Optional[List[int]] = None
    gpu: Optional[int] = None
    runtime_mode: Optional[str] = None
    runtime_seconds: Optional[float] = None
    peak_memory_mb: Optional[float] = None
    peak_gpu_mb: Optional[float] = None
    timing: dict[str, Any] = {}
    preprocessing: dict[str, Any] = {}
    postprocessing: dict[str, Any] = {}
    output_files: List[str] = []
    preview_files: List[str] = []
    versions: dict[str, Any] = {}
    created_at: Optional[str] = None
    completed_at: Optional[str] = None


class WorkerStatus(BaseModel):
    id: str
    gpu: int
    pid: int
    status: str
    model_loaded: bool
    model_name: Optional[str] = None
    model_version: Optional[str] = None
    current_job_id: Optional[str] = None
    last_seen: Optional[str] = None


class HealthResponse(BaseModel):
    status: str
    database: str
    storage: str
    cuda_available: bool
    gpu_count: int
    gpu_names: List[str] = []
    gpus: List[dict[str, Any]] = []
    model_loaded: bool
    workers: List[WorkerStatus] = []
    queue_depth: int
    active_jobs: int
    completed_jobs: int
    failed_jobs: int
    job_counts: dict[str, int] = {}
    versions: dict[str, Any] = {}


class PreviewResponse(BaseModel):
    job_id: str
    previews: List[str] = []


class DeleteResponse(BaseModel):
    job_id: str
    action: str  # cancelled | deleted | not_found
    removed_paths: List[str] = []
