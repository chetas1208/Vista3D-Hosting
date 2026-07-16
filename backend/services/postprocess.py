"""Postprocessing: segmentation inspection, preview slices, metadata JSON.

The segmentation volume itself is produced in the bundle pipeline (already
inverted back to the original CT space and saved as ``.nii.gz``). Here we read
that result to capture output geometry/labels, optionally render preview PNGs
(grayscale CT with the mask overlaid), and write the per-job ``metadata.json``.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, List, Optional

logger = logging.getLogger("vista3d.postprocess")

# NaN sentinel used by VISTA-3D for unprocessed regions.
NAN_LABEL = 255


def inspect_segmentation(seg_path: Path) -> tuple[Optional[list[int]], Optional[list[int]]]:
    """Return (output_shape, sorted list of present label IDs) or (None, None)."""
    try:
        import nibabel as nib
        import numpy as np
    except Exception as exc:  # pragma: no cover - optional dep
        logger.warning("inspect_deps_missing", extra={"error": str(exc)})
        return None, None
    try:
        seg = nib.load(str(seg_path))
        data = np.asarray(seg.dataobj)
        shape = [int(x) for x in data.shape]
        uniq = np.unique(data)
        labels = sorted(int(v) for v in uniq if v != 0 and v != NAN_LABEL)
        return shape, labels
    except Exception as exc:
        logger.warning("inspect_failed", extra={"error": str(exc)})
        return None, None


def generate_previews(
    *,
    image_path: Path,
    segmentation_path: Path,
    preview_dir: Path,
    max_slices: int = 3,
    overlay: bool = True,
) -> List[Path]:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import nibabel as nib
        import numpy as np
    except Exception as exc:  # pragma: no cover - optional deps
        logger.warning("preview_deps_missing", extra={"error": str(exc)})
        return []

    try:
        preview_dir.mkdir(parents=True, exist_ok=True)
        img = nib.load(str(image_path))
        seg = nib.load(str(segmentation_path))
        img_data = np.asarray(img.dataobj).astype("float32")
        seg_data = np.asarray(seg.dataobj)
        if img_data.ndim == 4:
            img_data = img_data[..., 0]
        if seg_data.ndim == 4:
            seg_data = seg_data[..., 0]

        fg = (seg_data > 0) & (seg_data != NAN_LABEL)
        z_axis = 2 if img_data.ndim >= 3 else 0
        depth = img_data.shape[z_axis]
        if fg.any():
            zs = np.where(fg.any(axis=(0, 1)))[0]
            center = int(zs[len(zs) // 2])
        else:
            center = depth // 2

        offsets = _slice_offsets(max_slices)
        slice_indices = sorted({min(max(center + int(o * depth), 0), depth - 1) for o in offsets})
        lo, hi = np.percentile(img_data, [1, 99])

        outputs: List[Path] = []
        for idx in slice_indices:
            base = np.clip((np.take(img_data, idx, axis=z_axis) - lo) / max(hi - lo, 1e-5), 0, 1)
            fig, ax = plt.subplots(figsize=(4, 4), dpi=110)
            ax.imshow(np.rot90(base), cmap="gray", interpolation="nearest")
            if overlay:
                mask = np.take(seg_data, idx, axis=z_axis)
                mask = np.ma.masked_where((mask == 0) | (mask == NAN_LABEL), mask)
                ax.imshow(np.rot90(mask), cmap="nipy_spectral", alpha=0.45, interpolation="nearest")
            ax.set_axis_off()
            ax.set_title(f"slice {idx}", fontsize=9)
            out = preview_dir / f"slice_{idx:04d}.png"
            fig.savefig(out, bbox_inches="tight", pad_inches=0.05)
            plt.close(fig)
            outputs.append(out)
        return outputs
    except Exception as exc:  # pragma: no cover - preview is best-effort
        logger.warning("preview_failed", extra={"error": str(exc)})
        return []


def label_names(labels_dict: dict[str, str], label_ids: list[int]) -> dict[int, str]:
    return {lid: labels_dict.get(str(lid), f"class_{lid}") for lid in label_ids}


def write_metadata(path: Path, metadata: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(metadata, indent=2, default=str))


def _slice_offsets(n: int) -> list[float]:
    if n <= 1:
        return [0.0]
    spread = 0.12
    step = (2 * spread) / (n - 1)
    return [(-spread + i * step) for i in range(n)]
