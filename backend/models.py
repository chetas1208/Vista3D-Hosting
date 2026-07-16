"""SQLAlchemy ORM models.

Column types are portable (String/Text/Integer/Float/Boolean/DateTime) so the
same schema works on SQLite today and Postgres later. Job carries denormalised
convenience fields for fast status reads; richer detail lives in InputFile,
OutputFile, InferenceRun and ErrorLog.
"""

from __future__ import annotations

import enum
from datetime import datetime, timezone

from sqlalchemy import Boolean, DateTime, Float, ForeignKey, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from .database import Base


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class JobStatus(str, enum.Enum):
    queued = "queued"
    running = "running"
    completed = "completed"
    failed = "failed"
    cancelled = "cancelled"


class SegmentationMode(str, enum.Enum):
    automatic = "automatic"
    interactive = "interactive"
    segment_everything = "segment_everything"


class Job(Base):
    __tablename__ = "jobs"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    status: Mapped[str] = mapped_column(String(16), default=JobStatus.queued.value, index=True)
    mode: Mapped[str] = mapped_column(String(24))
    priority: Mapped[int] = mapped_column(Integer, default=0, index=True)

    input_filename: Mapped[str] = mapped_column(String(512))
    input_path: Mapped[str] = mapped_column(Text, default="")
    working_path: Mapped[str | None] = mapped_column(Text, nullable=True)
    output_path: Mapped[str | None] = mapped_column(Text, nullable=True)
    preview_dir: Mapped[str | None] = mapped_column(Text, nullable=True)
    metadata_path: Mapped[str | None] = mapped_column(Text, nullable=True)

    # Prompt parameters (JSON-encoded strings).
    label_prompt: Mapped[str | None] = mapped_column(Text, nullable=True)
    points: Mapped[str | None] = mapped_column(Text, nullable=True)
    point_labels: Mapped[str | None] = mapped_column(Text, nullable=True)
    resample_spacing: Mapped[str | None] = mapped_column(Text, nullable=True)

    # Per-job inference params (override config defaults).
    roi_size: Mapped[str | None] = mapped_column(Text, nullable=True)
    sw_batch_size: Mapped[int | None] = mapped_column(Integer, nullable=True)
    overlap: Mapped[float | None] = mapped_column(Float, nullable=True)
    amp_enabled: Mapped[bool | None] = mapped_column(Boolean, nullable=True)

    generate_preview: Mapped[bool] = mapped_column(Boolean, default=True)
    return_format: Mapped[str] = mapped_column(String(16), default="nii.gz")

    # Webhook callback (optional result delivery).
    callback_url: Mapped[str | None] = mapped_column(Text, nullable=True)
    callback_upload_result: Mapped[bool] = mapped_column(Boolean, default=False)
    callback_include_metadata: Mapped[bool] = mapped_column(Boolean, default=True)
    callback_status: Mapped[str] = mapped_column(String(16), default="none")  # none|pending|delivered|failed
    callback_attempts: Mapped[int] = mapped_column(Integer, default=0)
    callback_last_status_code: Mapped[int | None] = mapped_column(Integer, nullable=True)
    callback_error: Mapped[str | None] = mapped_column(Text, nullable=True)
    callback_delivered_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)

    gpu: Mapped[int | None] = mapped_column(Integer, nullable=True)
    worker_id: Mapped[str | None] = mapped_column(String(96), nullable=True)

    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    model_name: Mapped[str | None] = mapped_column(String(128), nullable=True)
    model_version: Mapped[str | None] = mapped_column(String(128), nullable=True)
    runtime_seconds: Mapped[float | None] = mapped_column(Float, nullable=True)
    peak_memory_mb: Mapped[float | None] = mapped_column(Float, nullable=True)
    retries: Mapped[int] = mapped_column(Integer, default=0)

    # Experimental label-split orchestration.
    parent_job_id: Mapped[str | None] = mapped_column(String(36), nullable=True, index=True)
    is_parent: Mapped[bool] = mapped_column(Boolean, default=False)
    child_total: Mapped[int] = mapped_column(Integer, default=0)

    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow, index=True)
    started_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    heartbeat_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)

    input_files: Mapped[list["InputFile"]] = relationship(
        back_populates="job", cascade="all, delete-orphan"
    )
    output_files: Mapped[list["OutputFile"]] = relationship(
        back_populates="job", cascade="all, delete-orphan"
    )
    runs: Mapped[list["InferenceRun"]] = relationship(
        back_populates="job", cascade="all, delete-orphan"
    )


class InputFile(Base):
    __tablename__ = "input_files"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    job_id: Mapped[str] = mapped_column(ForeignKey("jobs.id", ondelete="CASCADE"), index=True)
    kind: Mapped[str] = mapped_column(String(24), default="upload")  # upload | normalized
    filename: Mapped[str] = mapped_column(String(512))
    path: Mapped[str] = mapped_column(Text)
    suffix: Mapped[str | None] = mapped_column(String(16), nullable=True)
    size_bytes: Mapped[int | None] = mapped_column(Integer, nullable=True)
    shape: Mapped[str | None] = mapped_column(Text, nullable=True)
    spacing: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)

    job: Mapped["Job"] = relationship(back_populates="input_files")


class OutputFile(Base):
    __tablename__ = "output_files"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    job_id: Mapped[str] = mapped_column(ForeignKey("jobs.id", ondelete="CASCADE"), index=True)
    kind: Mapped[str] = mapped_column(String(24))  # segmentation | preview | metadata
    filename: Mapped[str] = mapped_column(String(512))
    path: Mapped[str] = mapped_column(Text)
    size_bytes: Mapped[int | None] = mapped_column(Integer, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)

    job: Mapped["Job"] = relationship(back_populates="output_files")


class Worker(Base):
    __tablename__ = "workers"

    id: Mapped[str] = mapped_column(String(96), primary_key=True)
    gpu: Mapped[int] = mapped_column(Integer)
    pid: Mapped[int] = mapped_column(Integer)
    status: Mapped[str] = mapped_column(String(48), default="starting")
    model_loaded: Mapped[bool] = mapped_column(Boolean, default=False)
    model_name: Mapped[str | None] = mapped_column(String(128), nullable=True)
    model_version: Mapped[str | None] = mapped_column(String(128), nullable=True)
    current_job_id: Mapped[str | None] = mapped_column(String(36), nullable=True)
    last_seen: Mapped[datetime] = mapped_column(DateTime, default=utcnow)
    started_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)


class InferenceRun(Base):
    __tablename__ = "inference_runs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    job_id: Mapped[str] = mapped_column(ForeignKey("jobs.id", ondelete="CASCADE"), index=True)
    gpu: Mapped[int | None] = mapped_column(Integer, nullable=True)
    worker_id: Mapped[str | None] = mapped_column(String(96), nullable=True)
    runtime_seconds: Mapped[float | None] = mapped_column(Float, nullable=True)
    peak_memory_mb: Mapped[float | None] = mapped_column(Float, nullable=True)
    roi_size: Mapped[str | None] = mapped_column(Text, nullable=True)
    sw_batch_size: Mapped[int | None] = mapped_column(Integer, nullable=True)
    overlap: Mapped[float | None] = mapped_column(Float, nullable=True)
    amp_enabled: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    attempts: Mapped[int] = mapped_column(Integer, default=1)
    oom_retries: Mapped[int] = mapped_column(Integer, default=0)
    input_shape: Mapped[str | None] = mapped_column(Text, nullable=True)
    input_spacing: Mapped[str | None] = mapped_column(Text, nullable=True)
    output_shape: Mapped[str | None] = mapped_column(Text, nullable=True)
    output_labels: Mapped[str | None] = mapped_column(Text, nullable=True)
    started_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)

    job: Mapped["Job"] = relationship(back_populates="runs")


class EndpointSecret(Base):
    """Capability-URL secret(s). The active one(s) form the public ``/x/<secret>``
    prefix. Rotation inserts a new active row and disables the previous ones."""

    __tablename__ = "endpoint_secrets"

    secret: Mapped[str] = mapped_column(String(96), primary_key=True)
    active: Mapped[bool] = mapped_column(Boolean, default=True, index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)
    disabled_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)


class ErrorLog(Base):
    __tablename__ = "error_logs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    job_id: Mapped[str | None] = mapped_column(String(36), nullable=True, index=True)
    worker_id: Mapped[str | None] = mapped_column(String(96), nullable=True)
    level: Mapped[str] = mapped_column(String(16), default="ERROR")
    message: Mapped[str] = mapped_column(Text)
    traceback: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow, index=True)
