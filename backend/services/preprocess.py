"""CT preprocessing + input validation.

This stage prepares a clean NIfTI for the model and records geometry. The
*model-specific* preprocessing (resample to the bundle spacing, CT intensity
scaling, RAS reorientation) is performed inside the VISTA-3D bundle pipeline at
inference time and inverted afterwards, which is what preserves alignment with
the original scan. Here we only:

* convert a zipped DICOM series to NIfTI (preserving geometry),
* validate dimensions / spacing / non-emptiness,
* write a normalized internal copy into the job working dir,
* capture shape/spacing/affine for the metadata + postprocessing.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from .storage import (
    ALLOWED_IMAGE_EXTS,
    ValidationError,
    extract_dicom_zip,
)

logger = logging.getLogger("vista3d.preprocess")


@dataclass
class PreprocessResult:
    image_path: Path
    shape: tuple[int, ...]
    spacing: tuple[float, ...]
    affine: Optional[list[list[float]]] = None
    converted_from_dicom: bool = False
    notes: list[str] = field(default_factory=list)


def preprocess_input(
    *,
    raw_upload: Path,
    suffix: str,
    working_dir: Path,
) -> PreprocessResult:
    working_dir.mkdir(parents=True, exist_ok=True)
    if suffix in ALLOWED_IMAGE_EXTS:
        image_path = working_dir / "input.nii.gz"
        _copy_or_convert_nifti(raw_upload, image_path)
        converted = False
    elif suffix == ".zip":
        image_path = _convert_dicom_zip_to_nifti(raw_upload, working_dir)
        converted = True
    else:
        raise ValidationError(f"Cannot preprocess input with suffix {suffix}.")

    shape, spacing, affine = _inspect_and_validate(image_path)
    return PreprocessResult(
        image_path=image_path,
        shape=shape,
        spacing=spacing,
        affine=affine,
        converted_from_dicom=converted,
    )


def _copy_or_convert_nifti(src: Path, dst: Path) -> None:
    """Write a normalized .nii.gz copy. Prefer nibabel to re-save compressed."""
    try:
        import nibabel as nib

        img = nib.load(str(src))
        nib.save(img, str(dst))
        return
    except Exception as exc:
        logger.warning("nibabel_resave_failed_falling_back_to_copy", extra={"error": str(exc)})
    # Fallback: byte copy (keeps .nii.gz; .nii will still load fine downstream).
    import shutil

    shutil.copy2(src, dst)


def _convert_dicom_zip_to_nifti(zip_path: Path, working_dir: Path) -> Path:
    try:
        import SimpleITK as sitk
    except ImportError as exc:  # pragma: no cover - optional dep
        raise ValidationError(
            "DICOM (.zip) support requires SimpleITK. Install it or upload .nii/.nii.gz."
        ) from exc

    extract_dir = extract_dicom_zip(zip_path, working_dir / "dicom")
    reader = sitk.ImageSeriesReader()
    series_dir = _find_dicom_series_dir(extract_dir, reader)
    series_ids = reader.GetGDCMSeriesIDs(str(series_dir))
    if not series_ids:
        raise ValidationError("No DICOM series found in the uploaded zip.")
    if len(series_ids) > 1:
        logger.warning("multiple_dicom_series", extra={"count": len(series_ids)})
    file_names = reader.GetGDCMSeriesFileNames(str(series_dir), series_ids[0])
    if not file_names:
        raise ValidationError("DICOM series has no readable slices.")
    reader.SetFileNames(file_names)
    image = reader.Execute()
    out_path = working_dir / "input.nii.gz"
    sitk.WriteImage(image, str(out_path))
    return out_path


def _find_dicom_series_dir(root: Path, reader) -> Path:
    if reader.GetGDCMSeriesIDs(str(root)):
        return root
    for sub in sorted(p for p in root.rglob("*") if p.is_dir()):
        if reader.GetGDCMSeriesIDs(str(sub)):
            return sub
    return root


def _inspect_and_validate(image_path: Path) -> tuple[tuple[int, ...], tuple[float, ...], Optional[list]]:
    try:
        import nibabel as nib
        import numpy as np
    except ImportError as exc:  # pragma: no cover
        raise ValidationError("nibabel is required to read NIfTI images.") from exc

    try:
        img = nib.load(str(image_path))
    except Exception as exc:
        raise ValidationError(f"Could not read image as NIfTI: {exc}") from exc

    shape = tuple(int(x) for x in img.shape)
    if len(shape) < 3:
        raise ValidationError(f"Expected a 3D volume, got shape {shape}.")
    spatial = shape[:3]
    if any(d < 2 for d in spatial):
        raise ValidationError(f"Image spatial dimensions too small: {spatial}.")

    zooms = img.header.get_zooms()[:3]
    spacing = tuple(float(z) for z in zooms)
    if any((not (s > 0)) for s in spacing):
        raise ValidationError(f"Invalid (non-positive) voxel spacing: {spacing}.")

    # Cheap corruption / emptiness check on a downsampled view.
    try:
        proxy = np.asarray(img.dataobj[..., 0] if len(shape) == 4 else img.dataobj)
        if not np.isfinite(proxy).any():
            raise ValidationError("Image contains no finite values (corrupt/empty scan).")
        if float(np.nanmax(proxy) - np.nanmin(proxy)) == 0.0:
            raise ValidationError("Image has zero intensity range (empty scan).")
    except ValidationError:
        raise
    except Exception as exc:
        logger.warning("emptiness_check_skipped", extra={"error": str(exc)})

    affine = img.affine.tolist() if img.affine is not None else None
    return shape, spacing, affine
