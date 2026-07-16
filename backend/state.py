"""Shared singletons for the API process (settings + repository)."""

from __future__ import annotations

from .config import get_settings
from .repository import JobRepository

settings = get_settings()
repo = JobRepository()
