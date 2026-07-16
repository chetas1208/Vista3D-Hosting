"""GPU/version helpers with guarded imports.

Torch/MONAI are heavy and may be absent in lightweight contexts (e.g. running
the API process on a node without the full ML stack, or during unit tests).
Everything here degrades gracefully when those packages are missing.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any


@lru_cache
def torch_available() -> bool:
    try:
        import torch  # noqa: F401

        return True
    except Exception:
        return False


def cuda_available() -> bool:
    if not torch_available():
        return False
    try:
        import torch

        return torch.cuda.is_available()
    except Exception:
        return False


def gpu_info() -> list[dict[str, Any]]:
    if not cuda_available():
        return []
    import torch

    devices = []
    for i in range(torch.cuda.device_count()):
        try:
            props = torch.cuda.get_device_properties(i)
            free, total = torch.cuda.mem_get_info(i)
            devices.append(
                {
                    "index": i,
                    "name": props.name,
                    "total_memory_mb": round(total / 1024 / 1024),
                    "free_memory_mb": round(free / 1024 / 1024),
                }
            )
        except Exception:
            devices.append({"index": i, "name": "unknown"})
    return devices


def versions() -> dict[str, str | None]:
    info: dict[str, str | None] = {
        "torch": None,
        "cuda": None,
        "cudnn": None,
        "monai": None,
    }
    try:
        import torch

        info["torch"] = torch.__version__
        info["cuda"] = getattr(torch.version, "cuda", None)
        try:
            info["cudnn"] = str(torch.backends.cudnn.version())
        except Exception:
            info["cudnn"] = None
    except Exception:
        pass
    try:
        import monai

        info["monai"] = monai.__version__
    except Exception:
        pass
    return info


def enable_performance_flags(use_tf32: bool = True) -> None:
    """Enable TF32 on Ampere (RTX 3090) and cuDNN autotuning."""
    if not torch_available():
        return
    import torch

    try:
        if use_tf32:
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            # PyTorch 2.x unified knob (best effort).
            try:
                torch.set_float32_matmul_precision("high")
            except Exception:
                pass
        torch.backends.cudnn.benchmark = True
    except Exception:
        pass


def empty_cache() -> None:
    if not cuda_available():
        return
    import torch

    try:
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
    except Exception:
        pass


def reset_peak_memory() -> None:
    if not cuda_available():
        return
    import torch

    try:
        torch.cuda.reset_peak_memory_stats()
    except Exception:
        pass


def peak_memory_mb() -> float | None:
    """Peak allocated GPU memory (MB) since the last reset, for the current device."""
    if not cuda_available():
        return None
    import torch

    try:
        return round(torch.cuda.max_memory_allocated() / 1024 / 1024, 1)
    except Exception:
        return None


def is_oom_error(exc: BaseException) -> bool:
    """True if an exception is (or wraps) a CUDA out-of-memory error."""
    msg = str(exc).lower()
    if "out of memory" in msg or "cuda oom" in msg or "cublas_status_alloc_failed" in msg:
        return True
    try:
        import torch

        if isinstance(exc, torch.cuda.OutOfMemoryError):  # type: ignore[attr-defined]
            return True
    except Exception:
        pass
    return False


def device_name(index: int = 0) -> str | None:
    if not cuda_available():
        return None
    import torch

    try:
        return torch.cuda.get_device_name(index)
    except Exception:
        return None
