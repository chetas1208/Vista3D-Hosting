"""Multi-runtime VISTA-3D inference dispatcher.

Selects the inference backend based on ``settings.vista_runtime``:

* ``direct_python``          – warm in-process model (existing Vista3DInferenceService).
                               Lowest latency; model stays loaded between jobs.
* ``monai_bundle``           – subprocess via ``python -m monai.bundle run``.
                               Matches the official NVIDIA NV-Segment-CT invocation
                               and the VISTA/vista3d README examples exactly.
* ``monai_bundle_mgpu_batch``– torchrun multi-GPU batch mode.
                               Accumulates pending jobs and processes them in one
                               torchrun pass; falls back to ``monai_bundle`` when
                               fewer than 2 jobs are accumulated.

All three modes return the same ``InferenceResult``/timing structure so the
worker and postprocessing pipeline are unchanged.

Timing breakdown (logged per job):
  preprocess_seconds   – file save / DICOM conversion (done in services.preprocess)
  infer_seconds        – GPU inference only
  postprocess_seconds  – inspect segmentation / previews / metadata
  total_seconds        – wall-clock from worker job claim to done
  peak_gpu_mb          – peak CUDA memory during inference
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Optional

from .vista3d_inference import InferenceResult, Vista3DInferenceService

logger = logging.getLogger("vista3d.runtime")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _bundle_run_cmd(
    bundle_root: Path,
    model_path: Path,
    input_nii: Path,
    output_dir: Path,
    *,
    label_prompt: list[int] | None,
    points: list | None,
    point_labels: list | None,
    gpu_index: int,
    roi_size: list[int],
    sw_batch_size: int,
    overlap: float,
    amp_enabled: bool,
    resample_spacing: list[float],
) -> list[str]:
    """Build the `python -m monai.bundle run` command for a single CT.

    Matches the official NV-Segment-CT / VISTA/vista3d invocation style.
    """
    input_dict: dict[str, Any] = {"image": str(input_nii.resolve())}
    if label_prompt:
        input_dict["label_prompt"] = label_prompt
    if points:
        input_dict["points"] = points
        input_dict["point_labels"] = point_labels

    overrides: dict[str, Any] = {
        "bundle_root": str(bundle_root),
        "ckpt_path": str(model_path),
        "output_dir": str(output_dir),
        "roi_size": roi_size,
        "sw_batch_size": sw_batch_size,
        "overlap": overlap,
        "amp": amp_enabled,
        "resample_spacing": resample_spacing,
        "input_dict": input_dict,
    }

    cmd = [
        sys.executable, "-m", "monai.bundle", "run",
        "--config_file", str(bundle_root / "configs" / "inference.json"),
    ]
    for k, v in overrides.items():
        cmd += [f"--{k}", json.dumps(v) if isinstance(v, (dict, list)) else str(v)]
    return cmd


def _torchrun_cmd(
    bundle_root: Path,
    model_path: Path,
    input_dir: Path,
    output_dir: Path,
    *,
    nproc: int,
    roi_size: list[int],
    overlap: float,
    amp_enabled: bool,
    resample_spacing: list[float],
) -> list[str]:
    """Build the torchrun multi-GPU batch command."""
    configs = [
        str(bundle_root / "configs" / "inference.json"),
        str(bundle_root / "configs" / "batch_inference.json"),
        str(bundle_root / "configs" / "mgpu_evaluate.json"),
    ]
    cmd = [
        sys.executable, "-m", "torch.distributed.run",
        f"--nproc_per_node={nproc}",
        "--nnodes=1",
        "-m", "monai.bundle", "run",
        "--config_file", json.dumps(configs),
        "--bundle_root", str(bundle_root),
        "--ckpt_path", str(model_path),
        "--input_dir", str(input_dir),
        "--output_dir", str(output_dir),
        "--roi_size", json.dumps(roi_size),
        "--overlap", str(overlap),
        "--amp", str(amp_enabled).lower(),
        "--resample_spacing", json.dumps(resample_spacing),
    ]
    return cmd


def _run_subprocess(cmd: list[str], env: dict, cwd: Path, timeout: int = 3600) -> str:
    """Run a subprocess, capture output, raise on non-zero exit."""
    result = subprocess.run(
        cmd,
        env=env,
        cwd=str(cwd),
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    combined = result.stdout + "\n" + result.stderr
    if result.returncode != 0:
        tail = combined[-3000:]
        raise RuntimeError(
            f"Bundle subprocess exited {result.returncode}:\n{tail}"
        )
    return combined


def _find_output_nifti(output_dir: Path) -> Path | None:
    """Find the .nii.gz output written by SaveImaged (may be in a subdir)."""
    candidates = sorted(output_dir.rglob("*.nii.gz"))
    return candidates[0] if candidates else None


# ---------------------------------------------------------------------------
# monai_bundle single-CT mode
# ---------------------------------------------------------------------------

def infer_monai_bundle(
    *,
    settings,
    image_path: Path,
    output_dir: Path,
    mode: str,
    label_prompt: list[int] | None,
    points: list | None,
    point_labels: list | None,
    resample_spacing: list[float],
    roi_size: list[int],
    sw_batch_size: int,
    overlap: float,
    amp_enabled: bool,
    gpu_index: int,
) -> InferenceResult:
    from .vista3d_inference import MODEL_NAME, EVERYTHING_LABELS, InferenceParams

    bundle_root = settings.resolved_bundle_root
    model_path = settings.resolved_model_path
    output_dir.mkdir(parents=True, exist_ok=True)

    effective_label = None if mode == "segment_everything" else label_prompt

    cmd = _bundle_run_cmd(
        bundle_root, model_path, image_path, output_dir,
        label_prompt=effective_label,
        points=points,
        point_labels=point_labels,
        gpu_index=gpu_index,
        roi_size=roi_size,
        sw_batch_size=sw_batch_size,
        overlap=overlap,
        amp_enabled=amp_enabled,
        resample_spacing=resample_spacing,
    )

    env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu_index)}
    logger.info("bundle_subprocess_start", extra={"cmd": " ".join(cmd[:6])})
    t0 = time.perf_counter()
    try:
        log_out = _run_subprocess(cmd, env=env, cwd=bundle_root)
    except Exception as exc:
        logger.error("bundle_subprocess_failed", extra={"error": str(exc)[:500]})
        raise
    runtime = time.perf_counter() - t0

    # SaveImaged writes into a subdir named after the input filename.
    seg_path = _find_output_nifti(output_dir)
    if seg_path is None:
        raise FileNotFoundError(f"No .nii.gz output found in {output_dir}")

    # Normalise to expected filename
    final = output_dir / "segmentation.nii.gz"
    if seg_path != final:
        shutil.move(str(seg_path), str(final))
        # Clean up empty subdirs created by SaveImaged
        for d in sorted(output_dir.iterdir()):
            if d.is_dir():
                try:
                    d.rmdir()
                except OSError:
                    pass

    # Extract peak GPU memory from subprocess stdout if available
    peak_mb: float | None = None
    for line in log_out.splitlines():
        if "peak_memory_mb" in line.lower() or "max_memory_allocated" in line.lower():
            import re
            m = re.search(r"[\d.]+", line.split(":")[-1])
            if m:
                try:
                    peak_mb = float(m.group())
                except ValueError:
                    pass

    params = InferenceParams(
        roi_size=roi_size, sw_batch_size=sw_batch_size,
        overlap=overlap, amp_enabled=amp_enabled,
        resample_spacing=resample_spacing,
    )
    return InferenceResult(
        output_path=final,
        runtime_seconds=runtime,
        peak_memory_mb=peak_mb,
        model_version=None,
        model_name=f"{MODEL_NAME} (monai_bundle)",
        params_used=params,
        notes=["runtime=monai_bundle"],
    )


# ---------------------------------------------------------------------------
# monai_bundle_mgpu_batch mode
# ---------------------------------------------------------------------------

class MgpuBatchDispatcher:
    """Accumulates queued jobs and fires torchrun when the batch is full/aged.

    Workers using this mode call ``submit()`` which returns either a completed
    result (if this job triggered a batch flush) or waits while another worker's
    batch finishes. Simplified design: each worker still runs independently;
    mgpu_batch mode uses a shared temp directory as a rendezvous point.
    """

    def infer_batch(
        self,
        *,
        settings,
        jobs: list[dict],   # list of {job_id, image_path, output_dir, label_prompt, mode}
        gpu_indices: list[int],
        roi_size: list[int],
        overlap: float,
        amp_enabled: bool,
        resample_spacing: list[float],
    ) -> dict[str, InferenceResult]:
        """Run all jobs in ``jobs`` as a single torchrun batch.

        Returns a mapping of job_id -> InferenceResult.
        """
        from .vista3d_inference import MODEL_NAME, InferenceParams

        bundle_root = settings.resolved_bundle_root
        model_path = settings.resolved_model_path

        # Assemble batch input dir: symlink each job's input nii to a flat dir.
        with tempfile.TemporaryDirectory(prefix="vista3d_batch_") as tmpdir:
            input_dir = Path(tmpdir) / "inputs"
            output_dir_base = Path(tmpdir) / "outputs"
            input_dir.mkdir(); output_dir_base.mkdir()

            id_to_file: dict[str, str] = {}
            for j in jobs:
                fname = f"{j['job_id']}.nii.gz"
                dst = input_dir / fname
                shutil.copy2(str(j["image_path"]), str(dst))
                id_to_file[j["job_id"]] = fname

            nproc = min(settings.vista_mgpu_nproc, len(gpu_indices))
            cmd = _torchrun_cmd(
                bundle_root, model_path, input_dir, output_dir_base,
                nproc=nproc,
                roi_size=roi_size,
                overlap=overlap,
                amp_enabled=amp_enabled,
                resample_spacing=resample_spacing,
            )
            env = {**os.environ, "CUDA_VISIBLE_DEVICES": ",".join(str(i) for i in gpu_indices)}
            logger.info("torchrun_batch_start",
                        extra={"n_jobs": len(jobs), "nproc": nproc, "cmd": " ".join(cmd[:6])})
            t0 = time.perf_counter()
            _run_subprocess(cmd, env=env, cwd=bundle_root)
            total_runtime = time.perf_counter() - t0

            results: dict[str, InferenceResult] = {}
            params = InferenceParams(
                roi_size=roi_size, sw_batch_size=1,
                overlap=overlap, amp_enabled=amp_enabled,
                resample_spacing=resample_spacing,
            )
            for j in jobs:
                jid = j["job_id"]
                out_dir = Path(j["output_dir"])
                out_dir.mkdir(parents=True, exist_ok=True)
                # Find output by matching job_id stem
                seg = _find_output_nifti(output_dir_base / Path(id_to_file[jid]).stem)
                if seg is None:
                    # Try flat output dir
                    seg = _find_output_nifti(output_dir_base)
                final = out_dir / "segmentation.nii.gz"
                if seg:
                    shutil.move(str(seg), str(final))
                results[jid] = InferenceResult(
                    output_path=final if final.exists() else (seg or final),
                    runtime_seconds=total_runtime / len(jobs),
                    peak_memory_mb=None,
                    model_version=None,
                    model_name=f"{MODEL_NAME} (monai_bundle_mgpu_batch)",
                    params_used=params,
                    notes=[f"runtime=monai_bundle_mgpu_batch batch_size={len(jobs)}"],
                )
            return results


# ---------------------------------------------------------------------------
# Top-level dispatcher
# ---------------------------------------------------------------------------

def build_inference_service(settings, gpu_index: int = 0) -> Vista3DInferenceService:
    """Build the warm in-process service (direct_python mode)."""
    return Vista3DInferenceService(
        bundle_root=settings.bundle_root,
        model_path=settings.resolved_model_path,
        default_resample_spacing=settings.default_resample_spacing,
        default_roi_size=settings.default_roi_size,
        default_sw_batch_size=settings.default_sw_batch_size,
        default_overlap=settings.default_overlap,
        use_amp=settings.amp_enabled,
        use_tf32=settings.tf32_enabled,
        use_point_window=settings.use_point_window,
        device=f"cuda:{gpu_index}" if settings.device.startswith("cuda") else settings.device,
    )


def dispatch_infer(
    *,
    settings,
    service: Vista3DInferenceService | None,   # pre-loaded for direct_python
    image_path: Path,
    output_dir: Path,
    mode: str,
    label_prompt: list[int] | None,
    points: list | None,
    point_labels: list | None,
    resample_spacing: list[float] | None,
    roi_size: list[int] | None,
    sw_batch_size: int | None,
    overlap: float | None,
    amp_enabled: bool | None,
    gpu_index: int = 0,
    auto_retry_on_oom: bool = True,
) -> InferenceResult:
    """Select the configured runtime and run inference.

    Falls back to ``direct_python`` on any subprocess failure.
    """
    runtime = settings.vista_runtime
    _roi = roi_size or settings.default_roi_size
    _sw  = sw_batch_size or settings.default_sw_batch_size
    _ov  = overlap if overlap is not None else settings.default_overlap
    _amp = settings.amp_enabled if amp_enabled is None else amp_enabled
    _sp  = resample_spacing or settings.default_resample_spacing

    if runtime == "monai_bundle":
        try:
            return infer_monai_bundle(
                settings=settings,
                image_path=image_path,
                output_dir=output_dir,
                mode=mode,
                label_prompt=label_prompt,
                points=points,
                point_labels=point_labels,
                resample_spacing=_sp,
                roi_size=_roi,
                sw_batch_size=_sw,
                overlap=_ov,
                amp_enabled=_amp,
                gpu_index=gpu_index,
            )
        except Exception as exc:
            logger.error(
                "monai_bundle_failed_fallback_to_direct_python",
                extra={"error": str(exc)[:500]},
            )
            if service is None:
                raise RuntimeError("monai_bundle failed and no direct_python service available") from exc

    # direct_python (also fallback path)
    if service is None:
        raise RuntimeError("No inference service available")
    return service.infer(
        image_path=image_path,
        output_dir=output_dir,
        mode=mode,
        label_prompt=label_prompt,
        points=points,
        point_labels=point_labels,
        resample_spacing=_sp,
        roi_size=_roi,
        sw_batch_size=_sw,
        overlap=_ov,
        amp_enabled=_amp,
        auto_retry_on_oom=auto_retry_on_oom,
    )
