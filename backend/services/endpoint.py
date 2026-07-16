"""Capability-URL endpoint secret management.

The whole API is mounted under ``/x/{endpoint_secret}/``. The secret is a long,
unguessable token (``v3d_`` + ``secrets.token_urlsafe(32)``). It is generated
once and persisted so it survives ``nohup`` restarts:

* SQLite ``endpoint_secrets`` table (source of truth, supports rotation/disable)
* ``$STORAGE_ROOT/endpoint_secret.txt`` (plain mirror of the active secret)
* ``$STORAGE_ROOT/active_endpoint.txt`` (the full base URL, for convenience)

This is NOT authentication — it is a secret capability URL. Anyone who knows the
URL can use it; a wrong secret returns a plain 404 (indistinguishable from an
unknown route) so it does not leak that a secret route exists.
"""

from __future__ import annotations

import os
import secrets
from pathlib import Path

SECRET_PREFIX = "v3d_"


def generate_secret() -> str:
    return SECRET_PREFIX + secrets.token_urlsafe(32)


def secret_file(settings) -> Path:
    return Path(settings.storage_root) / "endpoint_secret.txt"


def active_url_file(settings) -> Path:
    return Path(settings.storage_root) / "active_endpoint.txt"


def endpoint_base_url(settings, secret: str) -> str:
    return f"{settings.public_base_url.rstrip('/')}/x/{secret}"


def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def _read_or_create_file_secret(path: Path) -> str:
    """Race-safe: the first caller creates the file (O_EXCL); others read it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(str(path), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError:
        return path.read_text().strip()
    try:
        secret = generate_secret()
        os.write(fd, secret.encode())
        return secret
    finally:
        os.close(fd)


def ensure_endpoint_secret(repo, settings) -> str:
    """Return the active endpoint secret, generating/persisting it once.

    Safe to call concurrently from the API and both workers on a fresh install.
    Precedence: DB active secret > existing file secret > newly generated.
    """
    db_secret = repo.get_active_secret()
    if db_secret:
        secret = db_secret
    else:
        # No active secret in DB yet. Use the file as the cross-process anchor so
        # the API + 2 workers converge on a single value, then record it in DB.
        secret = _read_or_create_file_secret(secret_file(settings))
        repo.create_endpoint_secret(secret)

    # Mirror to disk (active secret + full URL) for convenience / tooling.
    try:
        _atomic_write(secret_file(settings), secret)
        _atomic_write(active_url_file(settings), endpoint_base_url(settings, secret) + "\n")
    except OSError:
        pass
    return secret


def rotate_endpoint_secret(repo, settings) -> tuple[str, list[str]]:
    """Generate a new active secret and disable the previous one(s)."""
    new_secret = generate_secret()
    disabled = repo.rotate_endpoint_secret(new_secret)
    try:
        _atomic_write(secret_file(settings), new_secret)
        _atomic_write(active_url_file(settings), endpoint_base_url(settings, new_secret) + "\n")
    except OSError:
        pass
    return new_secret, disabled
