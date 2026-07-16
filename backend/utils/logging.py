"""Structured (JSON line) logging setup shared by the API and workers."""

from __future__ import annotations

import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional


class JsonFormatter(logging.Formatter):
    """Emit one JSON object per log line for easy ingestion/grepping."""

    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        # Attach structured extras (anything not part of the standard record).
        for key, value in getattr(record, "__dict__", {}).items():
            if key in _STANDARD_ATTRS or key.startswith("_"):
                continue
            if key in payload:
                continue
            try:
                json.dumps(value)
                payload[key] = value
            except (TypeError, ValueError):
                payload[key] = repr(value)
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False)


_STANDARD_ATTRS = set(
    vars(logging.LogRecord("", 0, "", 0, "", None, None)).keys()
) | {"message", "asctime", "taskName"}


_configured = False


def configure_logging(
    level: str = "INFO",
    log_dir: Optional[Path] = None,
    component: str = "app",
) -> None:
    """Configure root logging once. Safe to call multiple times."""
    global _configured
    if _configured:
        return

    root = logging.getLogger()
    root.setLevel(level.upper())
    # Clear pre-existing handlers (uvicorn may add its own).
    for handler in list(root.handlers):
        root.removeHandler(handler)

    formatter = JsonFormatter()

    stream = logging.StreamHandler(sys.stdout)
    stream.setFormatter(formatter)
    root.addHandler(stream)

    if log_dir is not None:
        try:
            log_dir.mkdir(parents=True, exist_ok=True)
            file_handler = logging.FileHandler(log_dir / f"{component}.log")
            file_handler.setFormatter(formatter)
            root.addHandler(file_handler)
        except OSError:
            # Disk/permission issues should not crash the service; stdout still works.
            root.warning("could_not_open_log_file", extra={"log_dir": str(log_dir)})

    _configured = True
