"""Queue backends.

The database is always the source of truth (jobs are persisted, so they survive
an API/worker restart). The queue backend only governs *how workers discover*
the next job:

* ``sqlite`` (default): workers poll the DB and atomically claim the next queued
  leaf job. No external services, fully restart-safe. Recommended.
* ``redis``: a Redis list provides fast push/pop ordering; the claim is still
  confirmed in the DB (so persistence/recovery semantics are unchanged). Falls
  back to ``sqlite`` automatically if Redis is unavailable.

A pure ``multiprocessing.Queue`` is intentionally not used as a primary backend
because it is not restart-safe; the SQLite backend supersedes it.
"""

from __future__ import annotations

import logging
from typing import Optional, Protocol

from ..config import Settings
from ..repository import JobRepository

logger = logging.getLogger("vista3d.queue")


class QueueBackend(Protocol):
    def enqueue(self, job_id: str, priority: int = 0) -> None: ...
    def claim_next(self, *, worker_id: str, gpu: int): ...
    def depth(self) -> int: ...


class SqliteQueueBackend:
    """DB-polling queue (default). Robust and restart-safe."""

    name = "sqlite"

    def __init__(self, repo: JobRepository):
        self.repo = repo

    def enqueue(self, job_id: str, priority: int = 0) -> None:
        # Job row already created as 'queued'; nothing else to do.
        return None

    def claim_next(self, *, worker_id: str, gpu: int):
        return self.repo.claim_next_job(worker_id=worker_id, gpu=gpu)

    def depth(self) -> int:
        return self.repo.queue_depth()


class RedisQueueBackend:
    """Redis-list ordering + DB-confirmed claim.

    Uses the DB claim as the authority, so two workers can never double-process
    a job even if Redis and DB momentarily disagree.
    """

    name = "redis"

    def __init__(self, repo: JobRepository, redis_url: str, key: str = "vista3d:queue"):
        import redis  # imported lazily; optional dependency

        self.repo = repo
        self.key = key
        self.client = redis.Redis.from_url(redis_url)
        self.client.ping()

    def enqueue(self, job_id: str, priority: int = 0) -> None:
        # Higher priority -> front of the list.
        if priority > 0:
            self.client.lpush(self.key, job_id)
        else:
            self.client.rpush(self.key, job_id)

    def claim_next(self, *, worker_id: str, gpu: int):
        raw = self.client.lpop(self.key)
        if raw is not None:
            job_id = raw.decode() if isinstance(raw, (bytes, bytearray)) else str(raw)
            job = self.repo.get_job(job_id)
            if job is not None and job.status == "queued":
                claimed = self.repo.claim_next_job(worker_id=worker_id, gpu=gpu)
                return claimed
        # Fallback: claim directly from DB (covers requeued/recovered jobs not in Redis).
        return self.repo.claim_next_job(worker_id=worker_id, gpu=gpu)

    def depth(self) -> int:
        return self.repo.queue_depth()


def build_queue_backend(settings: Settings, repo: JobRepository) -> QueueBackend:
    backend = (settings.queue_backend or "sqlite").lower()
    if backend == "redis":
        try:
            q = RedisQueueBackend(repo, settings.redis_url)
            logger.info("queue_backend_redis", extra={"redis_url": settings.redis_url})
            return q
        except Exception as exc:
            logger.warning("redis_unavailable_falling_back_to_sqlite", extra={"error": str(exc)})
    return SqliteQueueBackend(repo)
