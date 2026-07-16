"""Vista3DInferenceService.

Reproduces the official MONAI VISTA-3D ``configs/inference.json`` pipeline in
process while keeping the network **warm** (loaded once per worker). It reuses
the bundle's own official components and metadata:

* network         -> ``monai.networks.nets.vista3d132``
* pre/post xforms -> ``monai.apps.vista3d.transforms`` (VistaPre/PostTransformd)
* inferer         -> bundle ``scripts.inferer.Vista3dInferer``
* eval loop       -> bundle ``scripts.evaluator.Vista3dEvaluator``
* label IDs       -> ``configs/metadata.json`` (channel_def)

Adds production concerns: configurable ROI/sw_batch/overlap/AMP, TF32, CUDA
``inference_mode``, per-job GPU memory cleanup, peak-memory logging, and
automatic retry on CUDA OOM with progressively safer settings.
"""

from __future__ import annotations

import copy
import json
import logging
import os
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger("vista3d.inference")

# Official subclass mapping from configs/inference.json (do NOT invent).
SUBCLASS = {
    "2": [14, 5],
    "20": [28, 29, 30, 31, 32],
    "21": list(range(33, 57)) + list(range(63, 98)) + [114, 120, 122],
}

# Official everything_labels expression (117 classes).
EVERYTHING_LABELS = sorted(
    set(i + 1 for i in range(132)) - {2, 16, 18, 20, 21, 23, 24, 25, 26, 27, 128, 129, 130, 131, 132}
)

MODEL_NAME = "MONAI VISTA-3D"


@dataclass
class InferenceParams:
    roi_size: list[int]
    sw_batch_size: int
    overlap: float
    amp_enabled: bool
    resample_spacing: list[float]


@dataclass
class InferenceResult:
    output_path: Path
    runtime_seconds: float
    peak_memory_mb: Optional[float]
    model_version: Optional[str]
    model_name: str
    params_used: InferenceParams
    attempts: int = 1
    oom_retries: int = 0
    notes: list[str] = field(default_factory=list)


class Vista3DInferenceService:
    def __init__(
        self,
        *,
        bundle_root: Path,
        model_path: Path,
        default_resample_spacing: list[float],
        default_roi_size: list[int],
        default_sw_batch_size: int = 1,
        default_overlap: float = 0.5,
        use_amp: bool = True,
        use_tf32: bool = True,
        use_point_window: bool = True,
        device: str = "cuda",
    ) -> None:
        self.bundle_root = Path(bundle_root).resolve()
        self.model_path = Path(model_path).resolve()
        self.default_resample_spacing = default_resample_spacing
        self.default_roi_size = default_roi_size
        self.default_sw_batch_size = default_sw_batch_size
        self.default_overlap = default_overlap
        self.use_amp = use_amp
        self.use_tf32 = use_tf32
        self.use_point_window = use_point_window
        self.device_pref = device

        self._loaded = False
        self._network = None
        self._device = None
        self._labels_dict: dict[str, str] = {}
        self._model_version: Optional[str] = None
        self._Vista3dInferer = None
        self._Vista3dEvaluator = None

    # ----------------------------------------------------------- lifecycle
    @property
    def loaded(self) -> bool:
        return self._loaded

    @property
    def model_version(self) -> Optional[str]:
        return self._model_version

    @property
    def labels_dict(self) -> dict[str, str]:
        return self._labels_dict

    def load(self) -> None:
        if self._loaded:
            return
        if not self.bundle_root.exists():
            raise FileNotFoundError(f"Bundle root not found: {self.bundle_root}")
        if not self.model_path.exists():
            raise FileNotFoundError(f"Model checkpoint not found: {self.model_path}")

        if str(self.bundle_root) not in sys.path:
            sys.path.insert(0, str(self.bundle_root))

        import torch
        import monai  # noqa: F401
        from monai.networks.nets import vista3d132

        from ..utils.gpu import enable_performance_flags

        enable_performance_flags(self.use_tf32)

        want_cuda = self.device_pref.startswith("cuda") and torch.cuda.is_available()
        self._device = torch.device("cuda:0" if want_cuda else "cpu")

        from scripts.inferer import Vista3dInferer  # type: ignore
        from scripts.evaluator import Vista3dEvaluator  # type: ignore

        self._Vista3dInferer = Vista3dInferer
        self._Vista3dEvaluator = Vista3dEvaluator

        meta_path = self.bundle_root / "configs" / "metadata.json"
        if meta_path.exists():
            meta = json.loads(meta_path.read_text())
            self._labels_dict = meta["network_data_format"]["outputs"]["pred"]["channel_def"]
            self._model_version = meta.get("version")
        else:
            logger.warning("metadata_missing", extra={"path": str(meta_path)})

        network = vista3d132(in_channels=1).to(self._device)
        self._load_checkpoint(network, torch)
        network.eval()
        self._network = network
        self._loaded = True
        logger.info(
            "model_loaded",
            extra={"device": str(self._device), "model_version": self._model_version},
        )

    def _load_checkpoint(self, network, torch) -> None:
        ckpt = torch.load(str(self.model_path), map_location=self._device, weights_only=False)
        state = ckpt
        if isinstance(ckpt, dict):
            if "model" in ckpt and isinstance(ckpt["model"], dict):
                state = ckpt["model"]
            elif "state_dict" in ckpt and isinstance(ckpt["state_dict"], dict):
                state = ckpt["state_dict"]
        try:
            network.load_state_dict(state, strict=True)
        except Exception as exc:  # pragma: no cover - depends on checkpoint format
            logger.warning("checkpoint_strict_load_failed", extra={"error": str(exc)})
            missing, unexpected = network.load_state_dict(state, strict=False)
            logger.warning(
                "checkpoint_nonstrict_load",
                extra={"missing": len(missing), "unexpected": len(unexpected)},
            )

    def unload(self) -> None:
        from ..utils.gpu import empty_cache

        self._network = None
        self._loaded = False
        empty_cache()

    # ----------------------------------------------------- OOM fallback plan
    def _fallback_params(self, base: InferenceParams) -> list[InferenceParams]:
        """Progressively safer settings to retry after a CUDA OOM."""
        plans = [base]
        # 1) drop sw_batch_size to 1 (if not already).
        if base.sw_batch_size > 1:
            plans.append(InferenceParams(base.roi_size, 1, base.overlap, base.amp_enabled, base.resample_spacing))
        # 2) force AMP on (saves memory) + sw_batch 1.
        if not base.amp_enabled:
            plans.append(InferenceParams(base.roi_size, 1, base.overlap, True, base.resample_spacing))
        # 3) shrink ROI.
        for roi in ([96, 96, 96], [64, 64, 64]):
            if roi != list(base.roi_size):
                plans.append(InferenceParams(roi, 1, min(base.overlap, 0.25), True, base.resample_spacing))
        return plans

    # ------------------------------------------------------------- inference
    def infer(
        self,
        *,
        image_path: Path,
        output_dir: Path,
        mode: str = "automatic",
        label_prompt: Optional[list[int]] = None,
        points: Optional[list[list[int]]] = None,
        point_labels: Optional[list[int]] = None,
        resample_spacing: Optional[list[float]] = None,
        roi_size: Optional[list[int]] = None,
        sw_batch_size: Optional[int] = None,
        overlap: Optional[float] = None,
        amp_enabled: Optional[bool] = None,
        auto_retry_on_oom: bool = True,
    ) -> InferenceResult:
        if not self._loaded:
            self.load()

        base = InferenceParams(
            roi_size=list(roi_size or self.default_roi_size),
            sw_batch_size=int(sw_batch_size or self.default_sw_batch_size),
            overlap=float(overlap if overlap is not None else self.default_overlap),
            amp_enabled=self.use_amp if amp_enabled is None else bool(amp_enabled),
            resample_spacing=list(resample_spacing or self.default_resample_spacing),
        )

        # segment_everything -> no prompt (bundle uses everything_labels internally).
        effective_label_prompt = None if mode == "segment_everything" else label_prompt

        plans = self._fallback_params(base) if auto_retry_on_oom else [base]
        last_exc: Optional[BaseException] = None
        attempts = 0
        oom_retries = 0
        for params in plans:
            attempts += 1
            try:
                runtime, peak = self._run_once(
                    image_path=Path(image_path),
                    output_dir=Path(output_dir),
                    label_prompt=effective_label_prompt,
                    points=points,
                    point_labels=point_labels,
                    params=params,
                )
                out_path = self._finalize_output(Path(output_dir))
                if attempts > 1:
                    logger.info("inference_recovered_after_retry", extra={"attempts": attempts})
                return InferenceResult(
                    output_path=out_path,
                    runtime_seconds=runtime,
                    peak_memory_mb=peak,
                    model_version=self._model_version,
                    model_name=MODEL_NAME,
                    params_used=params,
                    attempts=attempts,
                    oom_retries=oom_retries,
                )
            except BaseException as exc:  # noqa: BLE001 - we re-raise non-OOM
                from ..utils.gpu import empty_cache, is_oom_error

                last_exc = exc
                empty_cache()
                if is_oom_error(exc) and auto_retry_on_oom and params is not plans[-1]:
                    oom_retries += 1
                    logger.warning(
                        "cuda_oom_retrying_safer",
                        extra={"roi": params.roi_size, "sw_batch": params.sw_batch_size},
                    )
                    continue
                raise
        # Should not reach here, but re-raise the last exception defensively.
        assert last_exc is not None
        raise last_exc

    def _run_once(
        self,
        *,
        image_path: Path,
        output_dir: Path,
        label_prompt: Optional[list[int]],
        points: Optional[list[list[int]]],
        point_labels: Optional[list[int]],
        params: InferenceParams,
    ) -> tuple[float, Optional[float]]:
        import numpy as np
        import torch
        from monai.apps.vista3d.transforms import VistaPostTransformd, VistaPreTransformd
        from monai.data import Dataset, ThreadDataLoader
        from monai.transforms import (
            CastToTyped,
            Compose,
            CropForegroundd,
            EnsureChannelFirstd,
            EnsureTyped,
            Invertd,
            Lambdad,
            LoadImaged,
            Orientationd,
            SaveImaged,
            ScaleIntensityRanged,
            Spacingd,
        )

        from ..utils.gpu import empty_cache, peak_memory_mb, reset_peak_memory

        image_key = "image"
        output_dir.mkdir(parents=True, exist_ok=True)

        input_dict: dict[str, Any] = {image_key: str(Path(image_path).resolve())}
        if label_prompt:
            input_dict["label_prompt"] = label_prompt
        if points:
            input_dict["points"] = points
            input_dict["point_labels"] = point_labels

        preprocessing = Compose(
            [
                LoadImaged(keys=image_key, image_only=True),
                EnsureChannelFirstd(keys=image_key),
                EnsureTyped(keys=image_key, device=self._device, track_meta=True),
                Spacingd(keys=image_key, pixdim=params.resample_spacing, mode="bilinear"),
                CropForegroundd(keys=image_key, allow_smaller=True, margin=10, source_key=image_key),
                VistaPreTransformd(keys=image_key, subclass=SUBCLASS, labels_dict=self._labels_dict),
                ScaleIntensityRanged(
                    keys=image_key,
                    a_min=-963.8247715525971,
                    a_max=1053.678477684517,
                    b_min=0,
                    b_max=1,
                    clip=True,
                ),
                Orientationd(keys=image_key, axcodes="RAS"),
                CastToTyped(keys=image_key, dtype=torch.float32),
            ]
        )
        postprocessing = Compose(
            [
                VistaPostTransformd(keys="pred"),
                Invertd(
                    keys="pred",
                    transform=copy.deepcopy(preprocessing),
                    orig_keys=image_key,
                    nearest_interp=True,
                    to_tensor=True,
                ),
                Lambdad(keys="pred", func=lambda x: torch.nan_to_num(x, nan=255)),
                SaveImaged(
                    keys="pred",
                    resample=False,
                    output_dir=str(output_dir),
                    output_ext=".nii.gz",
                    output_dtype=np.float32,
                    output_postfix="seg",
                    separate_folder=False,
                    print_log=False,
                ),
            ]
        )

        dataset = Dataset(data=[input_dict], transform=preprocessing)
        dataloader = ThreadDataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)
        inferer = self._Vista3dInferer(
            roi_size=params.roi_size,
            overlap=params.overlap,
            sw_batch_size=params.sw_batch_size,
            use_point_window=self.use_point_window,
        )
        evaluator = self._Vista3dEvaluator(
            device=self._device,
            val_data_loader=dataloader,
            network=self._network,
            inferer=inferer,
            postprocessing=postprocessing,
            amp=params.amp_enabled,
            hyper_kwargs={"user_prompt": True, "everything_labels": EVERYTHING_LABELS},
        )

        reset_peak_memory()
        start = time.time()
        try:
            with torch.inference_mode():
                evaluator.run()
        finally:
            peak = peak_memory_mb()
            empty_cache()
        runtime = time.time() - start
        logger.info(
            "inference_done",
            extra={
                "runtime_seconds": round(runtime, 2),
                "peak_memory_mb": peak,
                "roi": params.roi_size,
                "sw_batch": params.sw_batch_size,
                "overlap": params.overlap,
                "amp": params.amp_enabled,
            },
        )
        return runtime, peak

    def _finalize_output(self, output_dir: Path) -> Path:
        final = output_dir / "segmentation.nii.gz"
        candidates = sorted(
            p for p in output_dir.rglob("*.nii.gz") if p.resolve() != final.resolve()
        )
        if not candidates:
            if final.exists():
                return final
            raise FileNotFoundError(f"Inference produced no output in {output_dir}")
        produced = max(candidates, key=lambda p: p.stat().st_mtime)
        produced.replace(final)
        return final

    # -------------------------------------------- official bundle CLI (TRT)
    def infer_via_bundle_cli(
        self,
        *,
        image_path: Path,
        output_dir: Path,
        mode: str = "automatic",
        label_prompt: Optional[list[int]] = None,
        points: Optional[list[list[int]]] = None,
        point_labels: Optional[list[int]] = None,
        resample_spacing: Optional[list[float]] = None,
        use_trt: bool = False,
        timeout: int = 7200,
    ) -> InferenceResult:
        """Run the official bundle command in a subprocess with an isolated config."""
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        spacing = list(resample_spacing or self.default_resample_spacing)
        effective_label_prompt = None if mode == "segment_everything" else label_prompt

        input_dict: dict[str, Any] = {"image": str(Path(image_path).resolve())}
        if effective_label_prompt:
            input_dict["label_prompt"] = effective_label_prompt
        if points:
            input_dict["points"] = points
            input_dict["point_labels"] = point_labels

        override = {
            "bundle_root": str(self.bundle_root),
            "input_dict": input_dict,
            "output_dir": str(output_dir),
            "output_postfix": "seg",
            "separate_folder": False,
            "resample_spacing": spacing,
        }
        override_path = output_dir / "job_inference_override.json"
        override_path.write_text(json.dumps(override))

        config_files = [str(self.bundle_root / "configs" / "inference.json")]
        if use_trt:
            config_files.append(str(self.bundle_root / "configs" / "inference_trt.json"))
        config_files.append(str(override_path))

        cmd = [sys.executable, "-m", "monai.bundle", "run", "--config_file", json.dumps(config_files)]
        start = time.time()
        logger.info("bundle_cli_start", extra={"trt": use_trt})
        proc = subprocess.run(
            cmd, cwd=str(self.bundle_root), env=dict(os.environ),
            capture_output=True, text=True, timeout=timeout,
        )
        runtime = time.time() - start
        if proc.returncode != 0:
            raise RuntimeError(f"bundle CLI failed (code {proc.returncode}): {proc.stderr[-3000:]}")
        out_path = self._finalize_output(output_dir)
        return InferenceResult(
            output_path=out_path,
            runtime_seconds=runtime,
            peak_memory_mb=None,
            model_version=self._model_version,
            model_name=MODEL_NAME,
            params_used=InferenceParams(self.default_roi_size, 1, self.default_overlap, True, spacing),
        )
