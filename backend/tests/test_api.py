"""API route + queue behaviour tests (no GPU / torch / MONAI required)."""

from __future__ import annotations

from pathlib import Path

from .conftest import make_nifti_upload


def _submit(client, **form):
    files = {"image": make_nifti_upload(form.pop("name", "sample.nii.gz"))}
    return client.post("/api/v1/segment", files=files, data=form)


def test_health_ok(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["database"] == "ok"
    assert "storage" in body
    assert "gpu_count" in body
    assert "active_jobs" in body and "completed_jobs" in body and "failed_jobs" in body
    assert isinstance(body["workers"], list)


def test_submit_automatic_creates_queued_job(client):
    resp = _submit(client, mode="automatic", label_prompt="[1]")
    assert resp.status_code == 202, resp.text
    body = resp.json()
    assert body["status"] == "queued"
    assert body["status_url"].endswith(body["job_id"])
    assert body["result_url"].endswith("/result")
    assert body["metadata_url"].endswith("/metadata")

    status = client.get(f"/api/v1/jobs/{body['job_id']}")
    assert status.status_code == 200
    assert status.json()["status"] == "queued"
    assert status.json()["mode"] == "automatic"
    assert status.json()["label_prompt"] == [1]


def test_segment_everything_mode(client):
    resp = _submit(client, mode="segment_everything")
    assert resp.status_code == 202, resp.text
    assert resp.json()["status"] == "queued"


def test_segment_everything_rejects_label_prompt(client):
    resp = _submit(client, mode="segment_everything", label_prompt="[1]")
    assert resp.status_code == 422


def test_invalid_mode_rejected(client):
    assert _submit(client, mode="banana").status_code == 422


def test_invalid_label_prompt_json_rejected(client):
    resp = _submit(client, mode="automatic", label_prompt="not-json")
    assert resp.status_code == 422
    assert "valid JSON" in resp.json()["detail"]


def test_interactive_requires_points(client):
    resp = _submit(client, mode="interactive", label_prompt="[3]")
    assert resp.status_code == 422


def test_interactive_points_and_labels_ok(client):
    resp = _submit(client, mode="interactive", points="[[138,245,18],[271,343,27]]", point_labels="[1,0]")
    assert resp.status_code == 202, resp.text


def test_point_labels_length_mismatch_rejected(client):
    resp = _submit(client, mode="interactive", points="[[1,2,3],[4,5,6]]", point_labels="[1]")
    assert resp.status_code == 422


def test_priority_and_preview_flags_accepted(client):
    resp = _submit(client, mode="automatic", label_prompt="[1]", priority="5", generate_preview="false")
    assert resp.status_code == 202, resp.text


def test_unsupported_extension_rejected(client):
    files = {"image": ("scan.txt", b"hello", "text/plain")}
    resp = client.post("/api/v1/segment", files=files, data={"mode": "automatic"})
    assert resp.status_code == 422


def test_unknown_job_404(client):
    assert client.get("/api/v1/jobs/nope").status_code == 404
    assert client.get("/api/v1/jobs/nope/result").status_code == 404
    assert client.get("/api/v1/jobs/nope/metadata").status_code == 404
    assert client.delete("/api/v1/jobs/nope").status_code == 404


def test_result_conflict_when_not_completed(client):
    job_id = _submit(client, mode="automatic", label_prompt="[1]").json()["job_id"]
    assert client.get(f"/api/v1/jobs/{job_id}/result").status_code == 409


def test_atomic_claim_only_one_worker_wins(client, repo):
    job_id = _submit(client, mode="automatic", label_prompt="[1]").json()["job_id"]
    a = repo.claim_next_job(worker_id="w-a", gpu=0)
    b = repo.claim_next_job(worker_id="w-b", gpu=1)
    assert a is not None and a.id == job_id
    assert b is None
    assert repo.get_job(job_id).status == "running"


def test_priority_ordering_in_claim(client, repo):
    low = _submit(client, mode="automatic", label_prompt="[1]", priority="0").json()["job_id"]
    high = _submit(client, mode="automatic", label_prompt="[2]", priority="10").json()["job_id"]
    first = repo.claim_next_job(worker_id="w", gpu=0)
    assert first.id == high
    second = repo.claim_next_job(worker_id="w", gpu=0)
    assert second.id == low


def _complete(repo, settings, job_id):
    out_dir = Path(settings.outputs_dir) / job_id
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "segmentation.nii.gz"
    out_file.write_bytes(b"\x1f\x8b\x08\x00seg")
    repo.mark_completed(
        job_id, output_path=str(out_file), preview_dir=None, metadata_path=None,
        runtime_seconds=12.5, peak_memory_mb=8123.4, model_name="MONAI VISTA-3D", model_version="0.5.11",
    )
    return out_file


def test_full_lifecycle_completion_and_download(client, repo):
    from backend.config import get_settings

    settings = get_settings()
    job_id = _submit(client, mode="automatic", label_prompt="[1]").json()["job_id"]
    claimed = repo.claim_next_job(worker_id="w-a", gpu=0)
    assert claimed.id == job_id
    _complete(repo, settings, job_id)

    status = client.get(f"/api/v1/jobs/{job_id}").json()
    assert status["status"] == "completed"
    assert status["output_available"] is True
    assert status["runtime_seconds"] == 12.5
    assert status["peak_memory_mb"] == 8123.4

    meta = client.get(f"/api/v1/jobs/{job_id}/metadata").json()
    assert meta["model_version"] == "0.5.11"
    assert meta["label_prompt"] == [1]
    assert meta["postprocessing"]["invert_to_original_space"] is True

    result = client.get(f"/api/v1/jobs/{job_id}/result")
    assert result.status_code == 200
    assert result.content.startswith(b"\x1f\x8b")


def test_delete_cancels_queued_job(client, repo):
    job_id = _submit(client, mode="automatic", label_prompt="[1]").json()["job_id"]
    resp = client.delete(f"/api/v1/jobs/{job_id}")
    assert resp.status_code == 200
    assert resp.json()["action"] == "cancelled"
    assert repo.get_job(job_id).status == "cancelled"


def test_delete_removes_completed_job(client, repo):
    from backend.config import get_settings

    settings = get_settings()
    job_id = _submit(client, mode="automatic", label_prompt="[1]").json()["job_id"]
    repo.claim_next_job(worker_id="w", gpu=0)
    _complete(repo, settings, job_id)
    resp = client.delete(f"/api/v1/jobs/{job_id}")
    assert resp.status_code == 200
    assert resp.json()["action"] == "deleted"
    assert repo.get_job(job_id) is None


def test_failure_then_retry_then_fail(client, repo):
    from backend.config import get_settings

    settings = get_settings()
    job_id = _submit(client, mode="automatic", label_prompt="[1]").json()["job_id"]
    repo.claim_next_job(worker_id="w", gpu=0)
    assert repo.fail_or_requeue(job_id, error_message="boom", max_retries=settings.max_retries) == "queued"
    repo.claim_next_job(worker_id="w", gpu=0)
    assert repo.fail_or_requeue(job_id, error_message="boom2", max_retries=settings.max_retries) == "failed"


def test_orphan_recovery_requeues_running_job(client, repo):
    job_id = _submit(client, mode="automatic", label_prompt="[1]").json()["job_id"]
    repo.claim_next_job(worker_id="w", gpu=0)
    recovered = repo.recover_orphaned_jobs(worker_id="w", gpu=0, max_retries=5)
    assert job_id in recovered
    assert repo.get_job(job_id).status == "queued"
