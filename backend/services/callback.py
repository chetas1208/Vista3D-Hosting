"""Webhook callback delivery.

After a job completes, if it has a ``callback_url`` the backend POSTs the result
to that URL. Two payload styles:

* ``callback_upload_result=false`` (default): a small JSON body with
  ``result_url`` / ``metadata_url`` (and inline metadata if requested).
* ``callback_upload_result=true``: a multipart POST containing the metadata JSON
  string and the ``.nii.gz`` segmentation file.

Delivery is retried up to ``CALLBACK_MAX_RETRIES`` times with exponential
backoff. Callback failures never fail the inference job — the result stays
downloadable from ``/result``; only ``callback_status`` is updated.
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger("vista3d.callback")


def _result_urls(settings, job_id: str, secret: str | None) -> dict[str, str]:
    return {
        "result_url": settings.url_for(f"/api/v1/jobs/{job_id}/result", secret=secret),
        "metadata_url": settings.url_for(f"/api/v1/jobs/{job_id}/metadata", secret=secret),
    }


def _load_metadata(job) -> Optional[dict[str, Any]]:
    if job.metadata_path and Path(job.metadata_path).exists():
        try:
            return json.loads(Path(job.metadata_path).read_text())
        except Exception:  # pragma: no cover
            return None
    return None


def build_json_payload(settings, job, secret: str | None = None) -> dict[str, Any]:
    urls = _result_urls(settings, job.id, secret)
    payload: dict[str, Any] = {
        "job_id": job.id,
        "status": job.status,
        "result_url": urls["result_url"],
        "metadata_url": urls["metadata_url"],
        "runtime_seconds": job.runtime_seconds,
        "gpu_used": job.gpu,
    }
    if job.callback_include_metadata:
        meta = _load_metadata(job)
        if meta is not None:
            payload["metadata"] = meta
    return payload


def deliver_for_job(repo, settings, job_id: str) -> str:
    """Deliver the callback for a completed job, with retries. Returns final status.

    Safe to run in a background thread; uses its own DB session via ``repo``.
    """
    if not settings.enable_callbacks:
        return "disabled"

    job = repo.get_job(job_id)
    if job is None or not job.callback_url:
        return "none"

    try:
        import requests
    except ImportError:  # pragma: no cover - requests is a dependency
        repo.update_callback_status(job_id, status="failed", error="requests not installed")
        return "failed"

    secret = repo.get_active_secret()
    max_retries = max(1, int(settings.callback_max_retries))
    timeout = float(settings.callback_timeout_seconds)
    last_error: Optional[str] = None
    last_code: Optional[int] = None

    for attempt in range(1, max_retries + 1):
        try:
            if job.callback_upload_result:
                resp = _post_multipart(requests, settings, job, timeout, secret)
            else:
                resp = requests.post(
                    job.callback_url,
                    json=build_json_payload(settings, job, secret),
                    timeout=timeout,
                    headers={"Content-Type": "application/json"},
                )
            last_code = resp.status_code
            if 200 <= resp.status_code < 300:
                repo.update_callback_status(
                    job_id, status="delivered", attempts=attempt,
                    last_status_code=resp.status_code, delivered=True,
                )
                logger.info("callback_delivered", extra={"job_id": job_id, "code": resp.status_code,
                                                          "attempt": attempt})
                return "delivered"
            last_error = f"HTTP {resp.status_code}: {resp.text[:500]}"
            logger.warning("callback_non2xx", extra={"job_id": job_id, "code": resp.status_code,
                                                     "attempt": attempt})
        except Exception as exc:  # noqa: BLE001
            last_error = f"{type(exc).__name__}: {exc}"
            logger.warning("callback_error", extra={"job_id": job_id, "attempt": attempt, "error": last_error})

        repo.update_callback_status(job_id, status="pending", attempts=attempt,
                                    last_status_code=last_code, error=last_error)
        if attempt < max_retries:
            backoff = min(2 ** attempt, 60)  # 2s, 4s, 8s, ... capped
            time.sleep(backoff)

    repo.update_callback_status(job_id, status="failed", attempts=max_retries,
                               last_status_code=last_code, error=last_error)
    logger.error("callback_failed", extra={"job_id": job_id, "error": last_error})
    return "failed"


def _post_multipart(requests, settings, job, timeout, secret=None):
    seg_path = Path(job.output_path) if job.output_path else None
    if seg_path is None or not seg_path.exists():
        raise FileNotFoundError("segmentation result missing for multipart callback")

    meta = _load_metadata(job) if job.callback_include_metadata else None
    if meta is None:
        meta = {k: v for k, v in build_json_payload(settings, job, secret).items() if k != "metadata"}
    data = {"metadata": json.dumps(meta)}

    with open(seg_path, "rb") as fh:
        files = {"segmentation": (f"{job.id}_vista3d_segmentation.nii.gz", fh, "application/gzip")}
        return requests.post(job.callback_url, data=data, files=files, timeout=timeout)
