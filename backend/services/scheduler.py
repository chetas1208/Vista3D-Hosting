"""Inference scheduler / GPU strategy.

Default strategy (always on, simple and reliable):
    Two persistent workers, one pinned per GPU, each warm, each processing one
    job at a time. Throughput comes from running two jobs in parallel. This is
    the recommended, correctness-first mode.

Advanced strategy (EXPERIMENTAL, disabled by default via ``ENABLE_LABEL_SPLIT``):
    For a single CT with many requested labels, split the label prompt into
    groups and run them as independent child jobs (one per GPU), then merge the
    resulting masks into one segmentation volume. VISTA-3D segments each label
    prompt independently, so label-wise splitting is well-defined. We never do
    model-parallel sharding (not cleanly supported upstream).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from ..config import Settings
from .vista3d_inference import EVERYTHING_LABELS

logger = logging.getLogger("vista3d.scheduler")


@dataclass
class SubmissionPlan:
    strategy: str  # "single" | "split"
    label_groups: Optional[list[list[int]]] = None


def split_labels(labels: list[int], n: int = 2) -> list[list[int]]:
    """Round-robin split labels into ``n`` balanced, non-empty groups."""
    groups: list[list[int]] = [[] for _ in range(n)]
    for i, lab in enumerate(labels):
        groups[i % n].append(lab)
    return [g for g in groups if g]


def plan_submission(
    settings: Settings,
    *,
    mode: str,
    label_prompt: Optional[list[int]],
    num_gpus: int = 2,
) -> SubmissionPlan:
    """Decide whether to run a job as a single inference or split across GPUs."""
    if not settings.enable_label_split or num_gpus < 2:
        return SubmissionPlan(strategy="single")

    # Interactive (point) inference is single-object only -> never split.
    if mode == "interactive":
        return SubmissionPlan(strategy="single")

    labels = list(label_prompt) if label_prompt else (EVERYTHING_LABELS if mode == "segment_everything" else [])
    if len(labels) < max(2, settings.label_split_min_labels):
        return SubmissionPlan(strategy="single")

    groups = split_labels(labels, n=num_gpus)
    if len(groups) < 2:
        return SubmissionPlan(strategy="single")
    logger.info("split_plan", extra={"groups": [len(g) for g in groups]})
    return SubmissionPlan(strategy="split", label_groups=groups)


def merge_segmentations(seg_paths: list[Path], output_path: Path) -> Path:
    """Merge per-group label volumes into a single segmentation.

    Each child volume contains disjoint label IDs (different label groups), so a
    deterministic 'first non-zero wins' merge reconstructs the full multi-label
    mask. Geometry is taken from the first volume (all share the original CT
    space). The NaN sentinel (255) is treated as background during merge.
    """
    if not seg_paths:
        raise ValueError("No segmentations to merge.")
    import nibabel as nib
    import numpy as np

    base_img = nib.load(str(seg_paths[0]))
    merged = np.asarray(base_img.dataobj).astype(np.float32)
    merged[merged == 255] = 0

    for p in seg_paths[1:]:
        data = np.asarray(nib.load(str(p)).dataobj).astype(np.float32)
        data[data == 255] = 0
        if data.shape != merged.shape:
            raise ValueError(f"Cannot merge segmentations of different shapes: {data.shape} vs {merged.shape}")
        fill = (merged == 0) & (data > 0)
        merged[fill] = data[fill]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    out_img = nib.Nifti1Image(merged.astype(np.float32), base_img.affine, base_img.header)
    nib.save(out_img, str(output_path))
    return output_path


def finalize_parent_if_ready(repo, settings: Settings, parent_id: str) -> Optional[str]:
    """If all children of a parent are done, merge outputs and finalize parent.

    Returns the parent's new status, or ``None`` if still waiting on children.
    """
    from ..models import JobStatus

    children = repo.list_children(parent_id)
    if not children:
        return None
    statuses = {c.status for c in children}
    terminal = {JobStatus.completed.value, JobStatus.failed.value, JobStatus.cancelled.value}
    if not statuses.issubset(terminal):
        return None  # still running/queued

    completed = [c for c in children if c.status == JobStatus.completed.value and c.output_path]
    if not completed:
        repo.mark_failed(parent_id, error_message="all child label-split jobs failed")
        return JobStatus.failed.value

    seg_paths = [Path(c.output_path) for c in completed if Path(c.output_path).exists()]
    parent_out = settings.outputs_dir / parent_id / "segmentation.nii.gz"
    try:
        merge_segmentations(seg_paths, parent_out)
    except Exception as exc:
        repo.log_error(message=f"merge failed: {exc}", job_id=parent_id, level="ERROR")
        repo.mark_failed(parent_id, error_message=f"merge failed: {exc}")
        return JobStatus.failed.value

    runtime = max((c.runtime_seconds or 0.0) for c in completed)
    peak = max((c.peak_memory_mb or 0.0) for c in completed) or None
    repo.mark_completed(
        parent_id,
        output_path=str(parent_out),
        preview_dir=None,
        metadata_path=None,
        runtime_seconds=runtime,
        peak_memory_mb=peak,
        model_name=completed[0].model_name,
        model_version=completed[0].model_version,
    )
    repo.add_output_file(parent_id, kind="segmentation", filename=parent_out.name, path=str(parent_out))
    logger.info("parent_finalized", extra={"parent_id": parent_id, "children": len(completed)})

    # Deliver the parent's webhook callback (if any), non-blocking.
    parent = repo.get_job(parent_id)
    if parent and parent.callback_url and settings.enable_callbacks:
        import threading

        from .callback import deliver_for_job

        threading.Thread(
            target=lambda: deliver_for_job(repo, settings, parent_id),
            daemon=True, name=f"callback-{parent_id[:8]}",
        ).start()
    return JobStatus.completed.value
