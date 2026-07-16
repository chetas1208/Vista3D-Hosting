"""Tests for the secret capability-URL system."""

from __future__ import annotations

import pytest

from .conftest import make_nifti_upload


def _secret():
    from backend.repository import JobRepository

    return JobRepository().get_active_secret()


def test_secret_exists_and_prefixed(client):
    s = _secret()
    assert s and s.startswith("v3d_")
    # Correct prefix works.
    assert client.get("/health").status_code == 200


def test_wrong_secret_returns_404(client):
    raw = client.raw
    r = raw.get("/x/v3d_totally_wrong_secret/health")
    assert r.status_code == 404
    assert r.json()["detail"] == "Not Found"


def test_unprefixed_routes_are_404(client):
    raw = client.raw
    # Without the capability prefix, routes do not exist at all.
    assert raw.get("/health").status_code == 404
    assert raw.post("/api/v1/segment").status_code == 404


def test_submit_returns_prefixed_urls(client):
    s = _secret()
    files = {"image": make_nifti_upload()}
    r = client.post("/api/v1/segment", files=files, data={"mode": "automatic", "label_prompt": "[1]"})
    assert r.status_code == 202
    body = r.json()
    assert f"/x/{s}/api/v1/jobs/" in body["status_url"]
    assert body["metadata_url"].startswith("http")
    assert f"/x/{s}/" in body["metadata_url"]


def test_rotation_disables_old_secret(client):
    from backend.config import get_settings
    from backend.repository import JobRepository
    from backend.services.endpoint import rotate_endpoint_secret

    repo = JobRepository()
    settings = get_settings()
    old = _secret()

    new, disabled = rotate_endpoint_secret(repo, settings)
    assert new != old and new.startswith("v3d_")
    assert old in disabled
    assert repo.is_secret_active(new) is True
    assert repo.is_secret_active(old) is False

    raw = client.raw
    assert raw.get(f"/x/{old}/health").status_code == 404
    assert raw.get(f"/x/{new}/health").status_code == 200
    # Other tests re-fetch the active secret in their own client fixture, so the
    # rotation here does not affect them.
