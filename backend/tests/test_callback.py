"""Tests for webhook callback validation + delivery (no GPU / network required)."""

from __future__ import annotations

from pathlib import Path

import pytest

from .conftest import make_nifti_upload


def _submit(client, **form):
    files = {"image": make_nifti_upload(form.pop("name", "sample.nii.gz"))}
    return client.post("/api/v1/segment", files=files, data=form)


# ---- URL validation -------------------------------------------------------
def test_validate_callback_url_schemes():
    from backend.validation import PromptValidationError, validate_callback_url

    assert validate_callback_url("http://example.com/cb") == "http://example.com/cb"
    assert validate_callback_url("https://example.com/cb") == "https://example.com/cb"
    for bad in ("ftp://example.com", "file:///etc/passwd", "gopher://x", "not-a-url"):
        with pytest.raises(PromptValidationError):
            validate_callback_url(bad)


def test_validate_callback_url_blocks_private_when_disabled():
    from backend.validation import PromptValidationError, validate_callback_url

    with pytest.raises(PromptValidationError):
        validate_callback_url("http://127.0.0.1:9000/cb", allow_private_hosts=False)
    with pytest.raises(PromptValidationError):
        validate_callback_url("http://localhost:9000/cb", allow_private_hosts=False)
    # Allowed when private hosts are permitted (default).
    assert validate_callback_url("http://127.0.0.1:9000/cb", allow_private_hosts=True)


# ---- submission -----------------------------------------------------------
def test_submit_with_invalid_callback_rejected(client):
    resp = _submit(client, mode="automatic", label_prompt="[1]", callback_url="ftp://evil/cb")
    assert resp.status_code == 422


def test_submit_with_callback_sets_pending(client):
    resp = _submit(client, mode="automatic", label_prompt="[1]",
                   callback_url="http://example.com/cb", callback_upload_result="false")
    assert resp.status_code == 202
    job_id = resp.json()["job_id"]
    status = client.get(f"/api/v1/jobs/{job_id}").json()
    assert status["callback_status"] == "pending"


# ---- delivery -------------------------------------------------------------
class _FakeResp:
    def __init__(self, code, text="ok"):
        self.status_code = code
        self.text = text


def _make_completed_job(client, repo, settings, **cb):
    job_id = _submit(client, mode="automatic", label_prompt="[1]",
                     callback_url="http://example.com/cb", **cb).json()["job_id"]
    repo.claim_next_job(worker_id="w", gpu=0)
    out_dir = Path(settings.outputs_dir) / job_id
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "segmentation.nii.gz"
    out_file.write_bytes(b"\x1f\x8b\x08\x00seg")
    repo.mark_completed(job_id, output_path=str(out_file), preview_dir=None, metadata_path=None,
                        runtime_seconds=10.0, peak_memory_mb=1000.0, model_name="MONAI VISTA-3D",
                        model_version="0.5.11")
    return job_id


def test_callback_delivered_json(client, repo, monkeypatch):
    from backend.config import get_settings
    from backend.services import callback as cb

    settings = get_settings()
    job_id = _make_completed_job(client, repo, settings)

    captured = {}

    def fake_post(url, **kwargs):
        captured["url"] = url
        captured["json"] = kwargs.get("json")
        return _FakeResp(200)

    monkeypatch.setattr("requests.post", fake_post)
    result = cb.deliver_for_job(repo, settings, job_id)
    assert result == "delivered"
    assert captured["url"] == "http://example.com/cb"
    assert captured["json"]["job_id"] == job_id
    assert captured["json"]["result_url"].endswith(f"/jobs/{job_id}/result")

    job = repo.get_job(job_id)
    assert job.callback_status == "delivered"
    assert job.status == "completed"  # job stays completed regardless


def test_callback_retries_then_fails(client, repo, monkeypatch):
    from backend.config import get_settings
    from backend.services import callback as cb

    settings = get_settings()
    monkeypatch.setattr(settings, "callback_max_retries", 3)
    monkeypatch.setattr("backend.services.callback.time.sleep", lambda *a, **k: None)

    job_id = _make_completed_job(client, repo, settings)

    calls = {"n": 0}

    def fake_post(url, **kwargs):
        calls["n"] += 1
        return _FakeResp(500, "server error")

    monkeypatch.setattr("requests.post", fake_post)
    result = cb.deliver_for_job(repo, settings, job_id)
    assert result == "failed"
    assert calls["n"] == 3  # retried up to max

    job = repo.get_job(job_id)
    assert job.callback_status == "failed"
    assert job.status == "completed"  # inference NOT marked failed
    assert job.callback_last_status_code == 500


def test_callback_multipart_uploads_file(client, repo, monkeypatch):
    from backend.config import get_settings
    from backend.services import callback as cb

    settings = get_settings()
    job_id = _make_completed_job(client, repo, settings, callback_upload_result="true")

    captured = {}

    def fake_post(url, **kwargs):
        captured["files"] = kwargs.get("files")
        captured["data"] = kwargs.get("data")
        return _FakeResp(204)

    monkeypatch.setattr("requests.post", fake_post)
    result = cb.deliver_for_job(repo, settings, job_id)
    assert result == "delivered"
    assert "segmentation" in captured["files"]
    assert "metadata" in captured["data"]
