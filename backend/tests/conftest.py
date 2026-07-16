"""Test fixtures.

Environment variables are set *before* importing the app so the cached
``Settings`` point at an isolated temp storage root + SQLite database. Tests
exercise the API + queue + scheduler without torch/MONAI/GPU.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import pytest

_TMP = Path(tempfile.mkdtemp(prefix="vista3d-test-"))
os.environ["STORAGE_ROOT"] = str(_TMP)
os.environ["DATABASE_URL"] = f"sqlite:///{_TMP / 'test.db'}"
os.environ["GENERATE_PREVIEWS"] = "false"
os.environ["CORS_ORIGINS"] = "*"
os.environ["QUEUE_BACKEND"] = "sqlite"
os.environ["PUBLIC_BASE_URL"] = "http://testserver"


@pytest.fixture(autouse=True)
def _clean_db():
    from backend.database import init_db
    from backend.repository import JobRepository

    init_db()
    JobRepository().purge()
    yield


class _PrefixClient:
    """Wraps TestClient so tests can use unprefixed paths; the secret capability
    prefix (/x/<secret>) is injected automatically."""

    def __init__(self, client, prefix: str):
        self._c = client
        self._prefix = prefix

    def _u(self, url):
        if isinstance(url, str) and url.startswith("/"):
            return f"{self._prefix}{url}"
        return url

    def get(self, url, **kw):
        return self._c.get(self._u(url), **kw)

    def post(self, url, **kw):
        return self._c.post(self._u(url), **kw)

    def delete(self, url, **kw):
        return self._c.delete(self._u(url), **kw)

    def put(self, url, **kw):
        return self._c.put(self._u(url), **kw)

    @property
    def raw(self):
        return self._c

    def __getattr__(self, name):
        return getattr(self._c, name)


@pytest.fixture()
def client():
    from fastapi.testclient import TestClient

    from backend import main
    from backend.repository import JobRepository

    with TestClient(main.app) as c:
        secret = JobRepository().get_active_secret()
        yield _PrefixClient(c, f"/x/{secret}")


@pytest.fixture()
def repo():
    from backend.database import init_db
    from backend.repository import JobRepository

    init_db()
    return JobRepository()


def make_nifti_upload(name: str = "sample.nii.gz") -> tuple[str, bytes, str]:
    return (name, b"\x1f\x8b\x08\x00fake-nifti-bytes", "application/gzip")
