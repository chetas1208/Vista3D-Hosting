"""Local filesystem storage layout + upload handling.

Layout (configurable via ``STORAGE_ROOT``):

    <root>/uploads/{job_id}/      raw uploaded file
    <root>/working/{job_id}/      normalized internal NIfTI copy + scratch
    <root>/outputs/{job_id}/      segmentation.nii.gz + metadata.json
    <root>/previews/{job_id}/     preview PNGs
    <root>/logs/
"""

from __future__ import annotations

import shutil
import zipfile
from pathlib import Path

from ..config import Settings

ALLOWED_IMAGE_EXTS = (".nii", ".nii.gz")
ALLOWED_ARCHIVE_EXTS = (".zip",)


class ValidationError(Exception):
    """Raised when an uploaded file fails validation."""


def normalized_suffix(filename: str) -> str:
    name = filename.lower()
    if name.endswith(".nii.gz"):
        return ".nii.gz"
    if name.endswith(".nii"):
        return ".nii"
    if name.endswith(".zip"):
        return ".zip"
    return Path(name).suffix


def validate_filename(filename: str) -> str:
    if not filename:
        raise ValidationError("Missing filename.")
    suffix = normalized_suffix(filename)
    if suffix not in ALLOWED_IMAGE_EXTS + ALLOWED_ARCHIVE_EXTS:
        raise ValidationError(
            f"Unsupported file type '{suffix}'. Allowed: .nii, .nii.gz, .zip (DICOM series)."
        )
    return suffix


def job_upload_dir(settings: Settings, job_id: str) -> Path:
    return settings.uploads_dir / job_id


def job_working_dir(settings: Settings, job_id: str) -> Path:
    return settings.working_dir / job_id


def job_output_dir(settings: Settings, job_id: str) -> Path:
    return settings.outputs_dir / job_id


def job_preview_dir(settings: Settings, job_id: str) -> Path:
    return settings.previews_dir / job_id


def output_segmentation_path(settings: Settings, job_id: str) -> Path:
    return job_output_dir(settings, job_id) / "segmentation.nii.gz"


def metadata_path(settings: Settings, job_id: str) -> Path:
    return job_output_dir(settings, job_id) / "metadata.json"


def save_upload_stream(dest: Path, file_obj, max_bytes: int) -> int:
    """Stream an upload to disk, enforcing the size limit while writing."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    chunk_size = 1024 * 1024
    try:
        with open(dest, "wb") as out:
            while True:
                chunk = file_obj.read(chunk_size)
                if not chunk:
                    break
                written += len(chunk)
                if written > max_bytes:
                    raise ValidationError(
                        f"Upload exceeds max size of {max_bytes // (1024 * 1024)} MB."
                    )
                out.write(chunk)
    except ValidationError:
        dest.unlink(missing_ok=True)
        raise
    if written == 0:
        dest.unlink(missing_ok=True)
        raise ValidationError("Uploaded file is empty.")
    return written


def extract_dicom_zip(zip_path: Path, dest_dir: Path) -> Path:
    """Safely extract a DICOM zip; returns the directory containing the series."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as zf:
        for member in zf.namelist():
            target = (dest_dir / member).resolve()
            if not str(target).startswith(str(dest_dir.resolve())):
                raise ValidationError("Zip archive contains unsafe paths.")
        zf.extractall(dest_dir)
    return dest_dir


def delete_job_dirs(settings: Settings, job_id: str) -> list[str]:
    """Remove all on-disk artifacts for a job. Returns removed paths."""
    removed = []
    for d in (
        job_upload_dir(settings, job_id),
        job_working_dir(settings, job_id),
        job_output_dir(settings, job_id),
        job_preview_dir(settings, job_id),
    ):
        if d.exists():
            shutil.rmtree(d, ignore_errors=True)
            removed.append(str(d))
    return removed
