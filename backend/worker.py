"""GPU worker process.

Each worker pins itself to a single GPU (via ``CUDA_VISIBLE_DEVICES``), loads
VISTA-3D once (kept warm), then claims jobs from the shared queue and runs the
full pipeline: preprocess -> inference -> postprocess. Run one per GPU:

    CUDA_VISIBLE_DEVICES=0 python -m backend.worker --gpu 0
    CUDA_VISIBLE_DEVICES=1 python -m backend.worker --gpu 1

Reliability: atomic claim, heartbeats, OOM auto-retry with safer settings,
per-job GPU cleanup, peak-memory logging, structured error logs, recovery of
orphaned/stale jobs, and parent finalization for split jobs.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import signal
import socket
import threading
import time
import traceback
from pathlib import Path
from typing import Optional

logger = logging.getLogger("vista3d.worker")


class Worker:
    def __init__(self, gpu: int):
        self.gpu = gpu
        self.worker_id = f"{socket.gethostname()}:gpu{gpu}:{os.getpid()}"
        self._stop = threading.Event()
        self._current_job_id: Optional[str] = None
        self._hb_thread: Optional[threading.Thread] = None

        from .config import get_settings
        from .repository import JobRepository

        self.settings = get_settings()
        self.repo = JobRepository()
        self.service = None
        self.queue = None

    # ------------------------------------------------------------- setup
    def _build_service(self):
        from .services.runtime import build_inference_service

        return build_inference_service(self.settings, gpu_index=self.gpu)

    # --------------------------------------------------------- heartbeat
    def _heartbeat_loop(self):
        interval = max(1.0, self.settings.heartbeat_interval_seconds)
        while not self._stop.is_set():
            try:
                self.repo.update_worker(worker_id=self.worker_id, current_job_id=self._current_job_id)
                if self._current_job_id:
                    self.repo.heartbeat_job(self._current_job_id)
            except Exception as exc:  # pragma: no cover
                logger.warning("heartbeat_error", extra={"error": str(exc)})
            self._stop.wait(interval)

    # -------------------------------------------------------------- run
    def run(self):
        from .database import init_db
        from .services.queue import build_queue_backend
        from .utils.logging import configure_logging

        configure_logging(self.settings.log_level, self.settings.logs_dir, component=f"worker_gpu{self.gpu}")
        self.settings.ensure_directories()
        init_db()
        self.queue = build_queue_backend(self.settings, self.repo)

        self.repo.register_worker(worker_id=self.worker_id, gpu=self.gpu, pid=os.getpid())
        logger.info("worker_starting", extra={"worker_id": self.worker_id, "gpu": self.gpu})

        recovered = self.repo.recover_orphaned_jobs(
            worker_id=self.worker_id, gpu=self.gpu, max_retries=self.settings.max_retries
        )
        if recovered:
            logger.info("recovered_orphaned_jobs", extra={"count": len(recovered)})

        self._install_signal_handlers()
        self._hb_thread = threading.Thread(target=self._heartbeat_loop, daemon=True)
        self._hb_thread.start()

        runtime = self.settings.vista_runtime
        try:
            if runtime in ("direct_python", "monai_bundle"):
                # For direct_python: load warm model.
                # For monai_bundle: still load the model for fallback; it helps us
                # validate the checkpoint exists and keeps warm for OOM fallback.
                self.service = self._build_service()
                self.repo.update_worker(worker_id=self.worker_id, status="loading_model")
                self.service.load()
                self.repo.update_worker(
                    worker_id=self.worker_id,
                    status="idle",
                    model_loaded=True,
                    model_name=f"MONAI VISTA-3D [{runtime}]",
                    model_version=self.service.model_version,
                )
            else:
                # monai_bundle_mgpu_batch: no warm load — spawns subprocess per batch
                self.service = None
                self.repo.update_worker(
                    worker_id=self.worker_id, status="idle", model_loaded=True,
                    model_name=f"MONAI VISTA-3D [{runtime}]", model_version=None,
                )
        except Exception as exc:
            logger.exception("model_load_failed")
            self.repo.log_error(message=f"model load failed: {exc}", worker_id=self.worker_id,
                                traceback=traceback.format_exc())
            self.repo.update_worker(worker_id=self.worker_id, status=f"model_error: {exc}", model_loaded=False)
            self._wait_until_stopped()
            return

        logger.info("worker_ready", extra={"worker_id": self.worker_id})
        self._poll_loop()
        logger.info("worker_stopped", extra={"worker_id": self.worker_id})

    def _poll_loop(self):
        tick = 0
        while not self._stop.is_set():
            try:
                if tick % 10 == 0:
                    self.repo.recover_stale_jobs(
                        stale_seconds=self.settings.stale_running_seconds,
                        max_retries=self.settings.max_retries,
                    )
                job = self.queue.claim_next(worker_id=self.worker_id, gpu=self.gpu)
            except Exception as exc:  # pragma: no cover
                logger.warning("claim_error", extra={"error": str(exc)})
                self._stop.wait(self.settings.poll_interval_seconds)
                continue

            if job is None:
                tick += 1
                self._stop.wait(self.settings.poll_interval_seconds)
                continue
            tick = 0
            self._process_job(job)

    # ---------------------------------------------------------- process
    def _process_job(self, job):
        from .repository import dump, job_prompt_dict
        from .services.preprocess import preprocess_input
        from .services.postprocess import generate_previews, inspect_segmentation, write_metadata
        from .services.runtime import dispatch_infer
        from .services.scheduler import finalize_parent_if_ready
        from .services.storage import (
            job_output_dir,
            job_preview_dir,
            job_working_dir,
            normalized_suffix,
        )
        from .utils.gpu import empty_cache, versions

        self._current_job_id = job.id
        self.repo.update_worker(worker_id=self.worker_id, status="running", current_job_id=job.id)
        prompts = job_prompt_dict(job)
        logger.info("job_started", extra={
            "job_id": job.id, "gpu": self.gpu, "mode": job.mode,
            "runtime": self.settings.vista_runtime,
        })
        job_start = time.perf_counter()

        try:
            # ── Phase 1: Preprocess ──────────────────────────────────────────
            t_pre = time.perf_counter()
            suffix = normalized_suffix(job.input_path or job.input_filename)
            working_dir = job_working_dir(self.settings, job.id)
            pre = preprocess_input(raw_upload=Path(job.input_path), suffix=suffix, working_dir=working_dir)
            preprocess_seconds = time.perf_counter() - t_pre

            self.repo.set_working_path(job.id, str(pre.image_path))
            self.repo.add_input_file(
                job.id, kind="normalized", filename=pre.image_path.name, path=str(pre.image_path),
                suffix=".nii.gz", shape=dump(list(pre.shape)), spacing=dump(list(pre.spacing)),
            )
            logger.info("preprocess_done", extra={
                "job_id": job.id, "preprocess_seconds": round(preprocess_seconds, 3),
                "input_shape": list(pre.shape), "input_spacing": list(pre.spacing),
                "converted_from_dicom": pre.converted_from_dicom,
            })

            # ── Phase 2: Inference ───────────────────────────────────────────
            t_infer = time.perf_counter()
            out_dir = job_output_dir(self.settings, job.id)
            result = dispatch_infer(
                settings=self.settings,
                service=self.service,
                image_path=pre.image_path,
                output_dir=out_dir,
                mode=job.mode,
                label_prompt=prompts["label_prompt"],
                points=prompts["points"],
                point_labels=prompts["point_labels"],
                resample_spacing=prompts["resample_spacing"],
                roi_size=prompts["roi_size"],
                sw_batch_size=job.sw_batch_size,
                overlap=job.overlap,
                amp_enabled=job.amp_enabled,
                gpu_index=self.gpu,
                auto_retry_on_oom=self.settings.auto_retry_on_oom,
            )
            infer_seconds = time.perf_counter() - t_infer
            logger.info("inference_done", extra={
                "job_id": job.id, "infer_seconds": round(infer_seconds, 3),
                "peak_memory_mb": result.peak_memory_mb,
                "oom_retries": result.oom_retries,
                "runtime_mode": self.settings.vista_runtime,
                "model_name": result.model_name,
            })

            # ── Phase 3: Postprocess ─────────────────────────────────────────
            t_post = time.perf_counter()
            out_shape, out_labels = inspect_segmentation(result.output_path)
            preview_dir_str = None
            preview_files: list[Path] = []
            if job.generate_preview and self.settings.generate_previews:
                preview_files = generate_previews(
                    image_path=pre.image_path,
                    segmentation_path=result.output_path,
                    preview_dir=job_preview_dir(self.settings, job.id),
                    max_slices=self.settings.preview_max_slices,
                    overlay=self.settings.preview_overlay,
                )
                if preview_files:
                    preview_dir_str = str(job_preview_dir(self.settings, job.id))
            postprocess_seconds = time.perf_counter() - t_post

            total_seconds = time.perf_counter() - job_start
            logger.info("postprocess_done", extra={
                "job_id": job.id, "postprocess_seconds": round(postprocess_seconds, 3),
                "output_shape": out_shape, "output_labels": out_labels,
                "preview_count": len(preview_files),
            })
            logger.info("job_timing_summary", extra={
                "job_id": job.id, "gpu": self.gpu,
                "preprocess_seconds": round(preprocess_seconds, 3),
                "infer_seconds": round(infer_seconds, 3),
                "postprocess_seconds": round(postprocess_seconds, 3),
                "total_seconds": round(total_seconds, 3),
                "peak_gpu_mb": result.peak_memory_mb,
                "runtime_mode": self.settings.vista_runtime,
            })

            run_id = self.repo.add_inference_run(
                job.id, gpu=self.gpu, worker_id=self.worker_id,
                runtime_seconds=result.runtime_seconds, peak_memory_mb=result.peak_memory_mb,
                roi_size=dump(result.params_used.roi_size), sw_batch_size=result.params_used.sw_batch_size,
                overlap=result.params_used.overlap, amp_enabled=result.params_used.amp_enabled,
                attempts=result.attempts, oom_retries=result.oom_retries,
                input_shape=dump(list(pre.shape)), input_spacing=dump(list(pre.spacing)),
                output_shape=dump(out_shape), output_labels=dump(out_labels),
            )

            metadata = self._build_metadata(
                job, pre, result, out_shape, out_labels, versions(),
                preprocess_seconds=preprocess_seconds,
                infer_seconds=infer_seconds,
                postprocess_seconds=postprocess_seconds,
                total_seconds=total_seconds,
            )
            meta_path = out_dir / "metadata.json"
            write_metadata(meta_path, metadata)

            self.repo.add_output_file(job.id, kind="segmentation", filename=result.output_path.name,
                                      path=str(result.output_path))
            self.repo.add_output_file(job.id, kind="metadata", filename=meta_path.name, path=str(meta_path))
            for pf in preview_files:
                self.repo.add_output_file(job.id, kind="preview", filename=pf.name, path=str(pf))

            self.repo.mark_completed(
                job.id, output_path=str(result.output_path), preview_dir=preview_dir_str,
                metadata_path=str(meta_path), runtime_seconds=total_seconds,
                peak_memory_mb=result.peak_memory_mb, model_name=result.model_name,
                model_version=result.model_version,
            )
            logger.info(
                "job_completed",
                extra={"job_id": job.id, "total_seconds": round(total_seconds, 2),
                       "peak_memory_mb": result.peak_memory_mb, "run_id": run_id},
            )
            if job.callback_url and self.settings.enable_callbacks:
                self._trigger_callback(job.id)
        except Exception as exc:
            logger.exception("job_failed", extra={"job_id": job.id})
            self.repo.log_error(message=f"{type(exc).__name__}: {exc}", job_id=job.id,
                                worker_id=self.worker_id, traceback=traceback.format_exc())
            self.repo.fail_or_requeue(
                job.id, error_message=f"{type(exc).__name__}: {exc}", max_retries=self.settings.max_retries
            )
        finally:
            self._current_job_id = None
            empty_cache()
            self.repo.update_worker(worker_id=self.worker_id, status="idle", current_job_id=None)
            if job.parent_job_id:
                try:
                    finalize_parent_if_ready(self.repo, self.settings, job.parent_job_id)
                except Exception:  # pragma: no cover
                    logger.exception("parent_finalize_failed", extra={"parent_id": job.parent_job_id})

    def _build_metadata(self, job, pre, result, out_shape, out_labels, versions, *,
                        preprocess_seconds=None, infer_seconds=None,
                        postprocess_seconds=None, total_seconds=None) -> dict:
        from .services.postprocess import label_names

        labels_dict = self.service.labels_dict if self.service else {}
        names = label_names(labels_dict, out_labels or [])
        return {
            "job_id": job.id,
            "model_name": result.model_name,
            "model_version": result.model_version,
            "runtime_mode": self.settings.vista_runtime,
            "vista3d_config": str(self.settings.bundle_root / "configs" / "inference.json"),
            "input_filename": job.input_filename,
            "input_shape": list(pre.shape),
            "input_spacing": list(pre.spacing),
            "input_affine": pre.affine,
            "converted_from_dicom": pre.converted_from_dicom,
            "output_shape": out_shape,
            "output_labels": out_labels or [],
            "output_label_names": {str(k): v for k, v in names.items()},
            "mode": job.mode,
            "label_prompt": json.loads(job.label_prompt) if job.label_prompt else None,
            "gpu": self.gpu,
            # Per-phase timing breakdown
            "timing": {
                "preprocess_seconds": round(preprocess_seconds, 3) if preprocess_seconds else None,
                "infer_seconds": round(infer_seconds, 3) if infer_seconds else None,
                "postprocess_seconds": round(postprocess_seconds, 3) if postprocess_seconds else None,
                "total_seconds": round(total_seconds, 3) if total_seconds else None,
            },
            "runtime_seconds": total_seconds or result.runtime_seconds,
            "peak_gpu_mb": result.peak_memory_mb,
            "preprocessing": {
                "resample_spacing": result.params_used.resample_spacing,
                "orientation": "RAS",
                "intensity_range": [-963.8247715525971, 1053.678477684517],
            },
            "postprocessing": {
                "roi_size": result.params_used.roi_size,
                "sw_batch_size": result.params_used.sw_batch_size,
                "overlap": result.params_used.overlap,
                "amp_enabled": result.params_used.amp_enabled,
                "invert_to_original_space": True,
            },
            "attempts": result.attempts,
            "oom_retries": result.oom_retries,
            "versions": versions,
        }

    def _trigger_callback(self, job_id: str) -> None:
        from .services.callback import deliver_for_job

        def _run():
            try:
                deliver_for_job(self.repo, self.settings, job_id)
            except Exception:  # pragma: no cover
                logger.exception("callback_thread_failed", extra={"job_id": job_id})

        threading.Thread(target=_run, daemon=True, name=f"callback-{job_id[:8]}").start()

    # ----------------------------------------------------------- shutdown
    def _install_signal_handlers(self):
        def handler(signum, _frame):
            logger.info("signal_received", extra={"signal": signum})
            self._stop.set()

        signal.signal(signal.SIGINT, handler)
        signal.signal(signal.SIGTERM, handler)

    def _wait_until_stopped(self):
        while not self._stop.is_set():
            self._stop.wait(1.0)


def main():
    parser = argparse.ArgumentParser(description="VISTA-3D GPU inference worker")
    parser.add_argument("--gpu", type=int, required=True, help="Logical GPU id (bookkeeping/logging).")
    parser.add_argument(
        "--set-visible-devices", action="store_true",
        help="Set CUDA_VISIBLE_DEVICES to --gpu if the shell did not.",
    )
    args = parser.parse_args()
    if args.set_visible_devices and "CUDA_VISIBLE_DEVICES" not in os.environ:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    Worker(gpu=args.gpu).run()


if __name__ == "__main__":
    main()
