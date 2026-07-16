"""Data-access layer.

``JobRepository`` is the single persistence abstraction the rest of the app
uses. Backed by SQLAlchemy (SQLite now, Postgres later with no code changes).
All queries live here so the storage backend stays swappable.
"""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any, Iterable

from sqlalchemy import delete as sa_delete
from sqlalchemy import func, select, update
from sqlalchemy.orm import Session, selectinload

from .database import get_session_factory
from .models import (
    EndpointSecret,
    ErrorLog,
    InferenceRun,
    InputFile,
    Job,
    JobStatus,
    OutputFile,
    Worker,
    utcnow,
)


def dump(value: Any) -> str | None:
    return None if value is None else json.dumps(value)


def load(value: str | None) -> Any:
    return None if value is None else json.loads(value)


class JobRepository:
    def __init__(self, session_factory=None):
        self._session_factory = session_factory or get_session_factory()

    def _session(self) -> Session:
        return self._session_factory()

    # ------------------------------------------------------------------ jobs
    def create_job(
        self,
        *,
        mode: str,
        input_filename: str,
        priority: int = 0,
        label_prompt: Any = None,
        points: Any = None,
        point_labels: Any = None,
        resample_spacing: Any = None,
        roi_size: Any = None,
        sw_batch_size: int | None = None,
        overlap: float | None = None,
        amp_enabled: bool | None = None,
        generate_preview: bool = True,
        return_format: str = "nii.gz",
        callback_url: str | None = None,
        callback_upload_result: bool = False,
        callback_include_metadata: bool = True,
        parent_job_id: str | None = None,
        is_parent: bool = False,
        child_total: int = 0,
        status: str = JobStatus.queued.value,
    ) -> Job:
        job = Job(
            id=str(uuid.uuid4()),
            status=status,
            mode=mode,
            priority=priority,
            input_filename=input_filename,
            label_prompt=dump(label_prompt),
            points=dump(points),
            point_labels=dump(point_labels),
            resample_spacing=dump(resample_spacing),
            roi_size=dump(roi_size),
            sw_batch_size=sw_batch_size,
            overlap=overlap,
            amp_enabled=amp_enabled,
            generate_preview=generate_preview,
            return_format=return_format,
            callback_url=callback_url,
            callback_upload_result=callback_upload_result,
            callback_include_metadata=callback_include_metadata,
            callback_status="pending" if callback_url else "none",
            parent_job_id=parent_job_id,
            is_parent=is_parent,
            child_total=child_total,
            created_at=utcnow(),
        )
        with self._session() as s:
            s.add(job)
            s.commit()
            s.refresh(job)
            s.expunge(job)
        return job

    def set_input_path(self, job_id: str, input_path: str) -> None:
        with self._session() as s:
            s.execute(update(Job).where(Job.id == job_id).values(input_path=input_path))
            s.commit()

    def set_working_path(self, job_id: str, working_path: str) -> None:
        with self._session() as s:
            s.execute(update(Job).where(Job.id == job_id).values(working_path=working_path))
            s.commit()

    def get_job(self, job_id: str) -> Job | None:
        with self._session() as s:
            job = s.get(Job, job_id)
            if job is not None:
                s.expunge(job)
            return job

    def get_job_with_relations(self, job_id: str) -> Job | None:
        with self._session() as s:
            job = s.execute(
                select(Job)
                .where(Job.id == job_id)
                .options(
                    selectinload(Job.input_files),
                    selectinload(Job.output_files),
                    selectinload(Job.runs),
                )
            ).scalar_one_or_none()
            if job is not None:
                s.expunge_all()
            return job

    def list_children(self, parent_job_id: str) -> list[Job]:
        with self._session() as s:
            rows = s.execute(
                select(Job).where(Job.parent_job_id == parent_job_id).order_by(Job.created_at.asc())
            ).scalars().all()
            s.expunge_all()
            return list(rows)

    # ------------------------------------------------------------- counts
    def queue_depth(self) -> int:
        with self._session() as s:
            return int(
                s.scalar(
                    select(func.count())
                    .select_from(Job)
                    .where(Job.status == JobStatus.queued.value, Job.is_parent == False)  # noqa: E712
                )
                or 0
            )

    def counts_by_status(self) -> dict[str, int]:
        with self._session() as s:
            rows = s.execute(select(Job.status, func.count()).group_by(Job.status)).all()
        return {status: int(count) for status, count in rows}

    # -------------------------------------------------------------- claim
    def claim_next_job(self, *, worker_id: str, gpu: int) -> Job | None:
        """Atomically claim the highest-priority, oldest queued *leaf* job."""
        with self._session() as s:
            candidate = s.execute(
                select(Job.id)
                .where(Job.status == JobStatus.queued.value, Job.is_parent == False)  # noqa: E712
                .order_by(Job.priority.desc(), Job.created_at.asc())
                .limit(1)
            ).scalar_one_or_none()
            if candidate is None:
                return None
            now = utcnow()
            result = s.execute(
                update(Job)
                .where(Job.id == candidate, Job.status == JobStatus.queued.value)
                .values(
                    status=JobStatus.running.value,
                    worker_id=worker_id,
                    gpu=gpu,
                    started_at=now,
                    heartbeat_at=now,
                )
            )
            s.commit()
            if result.rowcount != 1:
                return None
            job = s.get(Job, candidate)
            s.expunge(job)
            return job

    # ------------------------------------------------------- transitions
    def mark_completed(
        self,
        job_id: str,
        *,
        output_path: str,
        preview_dir: str | None,
        metadata_path: str | None,
        runtime_seconds: float,
        peak_memory_mb: float | None,
        model_name: str | None,
        model_version: str | None,
    ) -> None:
        with self._session() as s:
            s.execute(
                update(Job)
                .where(Job.id == job_id)
                .values(
                    status=JobStatus.completed.value,
                    output_path=output_path,
                    preview_dir=preview_dir,
                    metadata_path=metadata_path,
                    runtime_seconds=runtime_seconds,
                    peak_memory_mb=peak_memory_mb,
                    model_name=model_name,
                    model_version=model_version,
                    finished_at=utcnow(),
                )
            )
            s.commit()

    def mark_failed(self, job_id: str, *, error_message: str, runtime_seconds: float | None = None) -> None:
        with self._session() as s:
            s.execute(
                update(Job)
                .where(Job.id == job_id)
                .values(
                    status=JobStatus.failed.value,
                    error_message=error_message[:4000],
                    runtime_seconds=runtime_seconds,
                    finished_at=utcnow(),
                )
            )
            s.commit()

    def fail_or_requeue(self, job_id: str, *, error_message: str, max_retries: int) -> str:
        with self._session() as s:
            job = s.get(Job, job_id)
            if job is None:
                return "missing"
            if (job.retries or 0) < max_retries:
                job.retries = (job.retries or 0) + 1
                job.status = JobStatus.queued.value
                job.worker_id = None
                job.gpu = None
                job.started_at = None
                job.heartbeat_at = None
                job.error_message = f"retry after error: {error_message[:1000]}"
                s.commit()
                return JobStatus.queued.value
            job.status = JobStatus.failed.value
            job.error_message = error_message[:4000]
            job.finished_at = utcnow()
            s.commit()
            return JobStatus.failed.value

    def update_callback_status(
        self,
        job_id: str,
        *,
        status: str,
        attempts: int | None = None,
        last_status_code: int | None = None,
        error: str | None = None,
        delivered: bool = False,
    ) -> None:
        with self._session() as s:
            values: dict[str, Any] = {"callback_status": status}
            if attempts is not None:
                values["callback_attempts"] = attempts
            if last_status_code is not None:
                values["callback_last_status_code"] = last_status_code
            if error is not None:
                values["callback_error"] = error[:4000]
            if delivered:
                values["callback_delivered_at"] = utcnow()
            s.execute(update(Job).where(Job.id == job_id).values(**values))
            s.commit()

    def heartbeat_job(self, job_id: str) -> None:
        with self._session() as s:
            s.execute(update(Job).where(Job.id == job_id).values(heartbeat_at=utcnow()))
            s.commit()

    def cancel_job(self, job_id: str) -> str:
        """Cancel a queued job (or a running one best-effort). Returns new status."""
        with self._session() as s:
            job = s.get(Job, job_id)
            if job is None:
                return "missing"
            if job.status in (JobStatus.completed.value, JobStatus.failed.value, JobStatus.cancelled.value):
                return job.status
            job.status = JobStatus.cancelled.value
            job.finished_at = utcnow()
            s.commit()
            return JobStatus.cancelled.value

    def delete_job(self, job_id: str) -> bool:
        with self._session() as s:
            job = s.get(Job, job_id)
            if job is None:
                return False
            s.delete(job)
            s.commit()
            return True

    # ------------------------------------------------------------- recovery
    def recover_orphaned_jobs(self, *, worker_id: str, gpu: int, max_retries: int) -> list[str]:
        with self._session() as s:
            rows = s.execute(
                select(Job.id).where(Job.status == JobStatus.running.value, Job.gpu == gpu)
            ).scalars().all()
        for jid in rows:
            self.fail_or_requeue(
                jid, error_message=f"worker on gpu {gpu} restarted; job interrupted", max_retries=max_retries
            )
        return list(rows)

    def recover_stale_jobs(self, *, stale_seconds: float, max_retries: int) -> list[str]:
        cutoff = (datetime.now(timezone.utc) - timedelta(seconds=stale_seconds)).replace(tzinfo=None)
        with self._session() as s:
            rows = s.execute(
                select(Job.id, Job.heartbeat_at, Job.started_at).where(
                    Job.status == JobStatus.running.value
                )
            ).all()
        stale: list[str] = []
        for jid, hb, started in rows:
            ref = hb or started
            if ref is None:
                continue
            ref_naive = ref.replace(tzinfo=None) if ref.tzinfo else ref
            if ref_naive < cutoff:
                stale.append(jid)
        for jid in stale:
            self.fail_or_requeue(
                jid, error_message="stale running job (worker heartbeat timed out)", max_retries=max_retries
            )
        return stale

    # --------------------------------------------------------- child files
    def add_input_file(self, job_id: str, **kwargs) -> None:
        with self._session() as s:
            s.add(InputFile(job_id=job_id, **kwargs))
            s.commit()

    def add_output_file(self, job_id: str, **kwargs) -> None:
        with self._session() as s:
            s.add(OutputFile(job_id=job_id, **kwargs))
            s.commit()

    def add_inference_run(self, job_id: str, **kwargs) -> int:
        with self._session() as s:
            run = InferenceRun(job_id=job_id, **kwargs)
            s.add(run)
            s.commit()
            return run.id

    def log_error(self, *, message: str, job_id: str | None = None, worker_id: str | None = None,
                  level: str = "ERROR", traceback: str | None = None) -> None:
        with self._session() as s:
            s.add(
                ErrorLog(
                    job_id=job_id,
                    worker_id=worker_id,
                    level=level,
                    message=message[:8000],
                    traceback=(traceback or "")[:16000] or None,
                )
            )
            s.commit()

    # -------------------------------------------------------------- workers
    def register_worker(self, *, worker_id: str, gpu: int, pid: int) -> None:
        with self._session() as s:
            worker = s.get(Worker, worker_id)
            now = utcnow()
            if worker is None:
                worker = Worker(id=worker_id, gpu=gpu, pid=pid, status="starting", started_at=now)
                s.add(worker)
            else:
                worker.gpu = gpu
                worker.pid = pid
                worker.status = "starting"
                worker.started_at = now
            worker.last_seen = now
            s.commit()

    def update_worker(
        self,
        *,
        worker_id: str,
        status: str | None = None,
        model_loaded: bool | None = None,
        model_name: str | None = None,
        model_version: str | None = None,
        current_job_id: str | None = ...,  # type: ignore[assignment]
    ) -> None:
        with self._session() as s:
            worker = s.get(Worker, worker_id)
            if worker is None:
                return
            if status is not None:
                worker.status = status
            if model_loaded is not None:
                worker.model_loaded = model_loaded
            if model_name is not None:
                worker.model_name = model_name
            if model_version is not None:
                worker.model_version = model_version
            if current_job_id is not ...:
                worker.current_job_id = current_job_id
            worker.last_seen = utcnow()
            s.commit()

    def list_workers(self) -> list[dict[str, Any]]:
        with self._session() as s:
            workers: Iterable[Worker] = s.execute(select(Worker)).scalars().all()
            return [
                {
                    "id": w.id,
                    "gpu": w.gpu,
                    "pid": w.pid,
                    "status": w.status,
                    "model_loaded": bool(w.model_loaded),
                    "model_name": w.model_name,
                    "model_version": w.model_version,
                    "current_job_id": w.current_job_id,
                    "last_seen": w.last_seen.isoformat() if w.last_seen else None,
                }
                for w in workers
            ]

    # -------------------------------------------------- endpoint secrets
    def get_active_secret(self) -> str | None:
        with self._session() as s:
            row = s.execute(
                select(EndpointSecret)
                .where(EndpointSecret.active.is_(True))
                .order_by(EndpointSecret.created_at.desc())
            ).scalars().first()
            return row.secret if row else None

    def is_secret_active(self, secret: str) -> bool:
        if not secret:
            return False
        with self._session() as s:
            row = s.get(EndpointSecret, secret)
            return bool(row and row.active)

    def create_endpoint_secret(self, secret: str, *, active: bool = True) -> None:
        """Insert a secret. Idempotent: ignores if the secret already exists."""
        with self._session() as s:
            if s.get(EndpointSecret, secret) is not None:
                return
            s.add(EndpointSecret(secret=secret, active=active, created_at=utcnow()))
            s.commit()

    def rotate_endpoint_secret(self, new_secret: str) -> list[str]:
        """Disable all currently-active secrets and insert ``new_secret`` active.

        Returns the list of secrets that were disabled.
        """
        with self._session() as s:
            disabled = [r.secret for r in s.execute(
                select(EndpointSecret).where(EndpointSecret.active.is_(True))
            ).scalars().all()]
            s.execute(
                update(EndpointSecret)
                .where(EndpointSecret.active.is_(True))
                .values(active=False, disabled_at=utcnow())
            )
            if s.get(EndpointSecret, new_secret) is None:
                s.add(EndpointSecret(secret=new_secret, active=True, created_at=utcnow()))
            else:
                s.execute(update(EndpointSecret).where(EndpointSecret.secret == new_secret)
                          .values(active=True, disabled_at=None))
            s.commit()
            return disabled

    def list_endpoint_secrets(self) -> list[dict[str, Any]]:
        with self._session() as s:
            rows = s.execute(select(EndpointSecret).order_by(EndpointSecret.created_at.desc())).scalars().all()
            return [{"secret": r.secret, "active": r.active,
                     "created_at": r.created_at.isoformat() if r.created_at else None,
                     "disabled_at": r.disabled_at.isoformat() if r.disabled_at else None}
                    for r in rows]

    def purge(self) -> None:
        """Delete all job/worker rows (used by tests). Endpoint secrets are kept."""
        with self._session() as s:
            for model in (ErrorLog, InferenceRun, OutputFile, InputFile, Job, Worker):
                s.execute(sa_delete(model))
            s.commit()


def job_prompt_dict(job: Job) -> dict[str, Any]:
    return {
        "label_prompt": load(job.label_prompt),
        "points": load(job.points),
        "point_labels": load(job.point_labels),
        "resample_spacing": load(job.resample_spacing),
        "roi_size": load(job.roi_size),
    }
