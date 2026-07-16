"""Job submission endpoint."""

from __future__ import annotations

import logging

from fastapi import APIRouter, File, Form, HTTPException, UploadFile

from ..schemas import SubmitResponse
from ..services.scheduler import plan_submission
from ..services.storage import (
    ValidationError,
    job_upload_dir,
    save_upload_stream,
    validate_filename,
)
from ..state import repo, settings
from ..validation import (
    PromptValidationError,
    parse_json_field,
    validate_callback_url,
    validate_prompts,
)

logger = logging.getLogger("vista3d.api")
router = APIRouter(prefix="/api/v1", tags=["segment"])


def _parse_bool(value: str | None, default: bool = True) -> bool:
    if value is None:
        return default
    return str(value).strip().lower() in ("1", "true", "yes", "on")


def _urls(job_id: str, secret: str) -> dict[str, str]:
    base = f"/api/v1/jobs/{job_id}"
    return {
        "status_url": settings.url_for(base, secret=secret),
        "result_url": settings.url_for(f"{base}/result", secret=secret),
        "metadata_url": settings.url_for(f"{base}/metadata", secret=secret),
        "preview_url": settings.url_for(f"{base}/preview", secret=secret),
    }


@router.post("/segment", response_model=SubmitResponse, status_code=202)
async def segment(
    endpoint_secret: str,
    image: UploadFile = File(...),
    mode: str = Form("automatic"),
    label_prompt: str | None = Form(None),
    points: str | None = Form(None),
    point_labels: str | None = Form(None),
    resample_spacing: str | None = Form(None),
    roi_size: str | None = Form(None),
    sw_batch_size: int | None = Form(None),
    overlap: float | None = Form(None),
    amp_enabled: str | None = Form(None),
    priority: int = Form(0),
    generate_preview: str | None = Form(None),
    return_format: str = Form("nii.gz"),
    callback_url: str | None = Form(None),
    callback_upload_result: str | None = Form(None),
    callback_include_metadata: str | None = Form(None),
) -> SubmitResponse:
    # 1) Validate filename + parse/validate prompt JSON before persisting.
    try:
        suffix = validate_filename(image.filename or "")
    except ValidationError as exc:
        raise HTTPException(status_code=422, detail=str(exc))

    try:
        parsed_label = parse_json_field("label_prompt", label_prompt)
        parsed_points = parse_json_field("points", points)
        parsed_point_labels = parse_json_field("point_labels", point_labels)
        parsed_spacing = parse_json_field("resample_spacing", resample_spacing)
        parsed_roi = parse_json_field("roi_size", roi_size)
        validate_prompts(
            mode=mode,
            label_prompt=parsed_label,
            points=parsed_points,
            point_labels=parsed_point_labels,
            resample_spacing=parsed_spacing,
        )
    except PromptValidationError as exc:
        raise HTTPException(status_code=422, detail=str(exc))

    if return_format not in ("nii.gz",):
        raise HTTPException(status_code=422, detail="return_format currently only supports 'nii.gz'.")

    want_preview = _parse_bool(generate_preview, settings.generate_previews)
    want_amp = None if amp_enabled is None else _parse_bool(amp_enabled, settings.amp_enabled)

    # Validate optional webhook callback.
    cb_url: str | None = None
    if callback_url and callback_url.strip():
        if not settings.enable_callbacks:
            raise HTTPException(status_code=422, detail="Webhook callbacks are disabled (ENABLE_CALLBACKS=false).")
        try:
            cb_url = validate_callback_url(
                callback_url, allow_private_hosts=settings.callback_allow_private_hosts
            )
        except PromptValidationError as exc:
            raise HTTPException(status_code=422, detail=str(exc))
    cb_upload = _parse_bool(callback_upload_result, False)
    cb_include_meta = _parse_bool(callback_include_metadata, True)

    # 2) Decide GPU strategy (split is experimental + off by default).
    plan = plan_submission(settings, mode=mode, label_prompt=parsed_label)

    if plan.strategy == "split" and plan.label_groups:
        return _submit_split(
            image=image,
            suffix=suffix,
            mode=mode,
            groups=plan.label_groups,
            parsed_spacing=parsed_spacing,
            parsed_roi=parsed_roi,
            sw_batch_size=sw_batch_size,
            overlap=overlap,
            want_amp=want_amp,
            want_preview=want_preview,
            priority=priority,
            return_format=return_format,
            cb_url=cb_url,
            cb_upload=cb_upload,
            cb_include_meta=cb_include_meta,
            secret=endpoint_secret,
        )

    return await _submit_single(
        image=image,
        suffix=suffix,
        mode=mode,
        parsed_label=parsed_label,
        parsed_points=parsed_points,
        parsed_point_labels=parsed_point_labels,
        parsed_spacing=parsed_spacing,
        parsed_roi=parsed_roi,
        sw_batch_size=sw_batch_size,
        overlap=overlap,
        want_amp=want_amp,
        want_preview=want_preview,
        priority=priority,
        return_format=return_format,
        cb_url=cb_url,
        cb_upload=cb_upload,
        cb_include_meta=cb_include_meta,
        secret=endpoint_secret,
    )


async def _submit_single(*, image, suffix, mode, parsed_label, parsed_points, parsed_point_labels,
                         parsed_spacing, parsed_roi, sw_batch_size, overlap, want_amp,
                         want_preview, priority, return_format,
                         cb_url, cb_upload, cb_include_meta, secret) -> SubmitResponse:
    job = repo.create_job(
        mode=mode,
        input_filename=image.filename,
        priority=priority,
        label_prompt=parsed_label,
        points=parsed_points,
        point_labels=parsed_point_labels,
        resample_spacing=parsed_spacing,
        roi_size=parsed_roi,
        sw_batch_size=sw_batch_size,
        overlap=overlap,
        amp_enabled=want_amp,
        generate_preview=want_preview,
        return_format=return_format,
        callback_url=cb_url,
        callback_upload_result=cb_upload,
        callback_include_metadata=cb_include_meta,
    )
    raw_path = job_upload_dir(settings, job.id) / f"upload{suffix}"
    try:
        size = save_upload_stream(raw_path, image.file, settings.max_upload_bytes)
    except ValidationError as exc:
        repo.mark_failed(job.id, error_message=str(exc))
        raise HTTPException(status_code=422, detail=str(exc))
    finally:
        await image.close()

    repo.set_input_path(job.id, str(raw_path))
    repo.add_input_file(job.id, kind="upload", filename=image.filename, path=str(raw_path),
                        suffix=suffix, size_bytes=size)
    logger.info("job_submitted", extra={"job_id": job.id, "mode": mode, "bytes": size})

    urls = _urls(job.id, secret)
    return SubmitResponse(job_id=job.id, status=job.status, **urls)


def _submit_split(*, image, suffix, mode, groups, parsed_spacing, parsed_roi, sw_batch_size,
                  overlap, want_amp, want_preview, priority, return_format,
                  cb_url, cb_upload, cb_include_meta, secret) -> SubmitResponse:
    # Parent holds the result; children do the work (one label group each).
    parent = repo.create_job(
        mode=mode,
        input_filename=image.filename,
        priority=priority,
        resample_spacing=parsed_spacing,
        roi_size=parsed_roi,
        generate_preview=want_preview,
        return_format=return_format,
        callback_url=cb_url,
        callback_upload_result=cb_upload,
        callback_include_metadata=cb_include_meta,
        is_parent=True,
        child_total=len(groups),
        status="running",  # parent is not queued/claimed; it waits on children
    )
    raw_path = job_upload_dir(settings, parent.id) / f"upload{suffix}"
    try:
        size = save_upload_stream(raw_path, image.file, settings.max_upload_bytes)
    except ValidationError as exc:
        repo.mark_failed(parent.id, error_message=str(exc))
        raise HTTPException(status_code=422, detail=str(exc))
    finally:
        # NOTE: synchronous context; file closed by caller-less flow.
        try:
            image.file.close()
        except Exception:
            pass

    repo.set_input_path(parent.id, str(raw_path))
    repo.add_input_file(parent.id, kind="upload", filename=image.filename, path=str(raw_path),
                        suffix=suffix, size_bytes=size)

    for group in groups:
        child = repo.create_job(
            mode="automatic",
            input_filename=image.filename,
            priority=priority,
            label_prompt=group,
            resample_spacing=parsed_spacing,
            roi_size=parsed_roi,
            sw_batch_size=sw_batch_size,
            overlap=overlap,
            amp_enabled=want_amp,
            generate_preview=False,
            return_format=return_format,
            parent_job_id=parent.id,
        )
        repo.set_input_path(child.id, str(raw_path))

    logger.info("job_submitted_split", extra={"parent_id": parent.id, "children": len(groups)})
    urls = _urls(parent.id, secret)
    return SubmitResponse(job_id=parent.id, status=parent.status, **urls)
