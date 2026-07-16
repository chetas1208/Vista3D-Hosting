"""Validation of segmentation prompt parameters.

Mirrors the constraints enforced by the official bundle's
``Vista3dEvaluator.check_prompts_format`` so we can fail fast with a clear HTTP
error instead of crashing inside a worker.
"""

from __future__ import annotations

import json
import ipaddress
from typing import Any, Optional
from urllib.parse import urlparse

# Classes the bundle does not support for automatic label prompts.
_UNSUPPORTED_AUTO = {16, 18, 129, 130, 131}
_SUPPORTED_AUTO = sorted(set(range(1, 133)) - _UNSUPPORTED_AUTO)


class PromptValidationError(ValueError):
    pass


def parse_json_field(name: str, raw: Optional[str]) -> Any:
    if raw is None or raw == "":
        return None
    try:
        return json.loads(raw)
    except json.JSONDecodeError as exc:
        raise PromptValidationError(f"'{name}' must be valid JSON: {exc}")


def validate_prompts(
    *,
    mode: str,
    label_prompt: Any,
    points: Any,
    point_labels: Any,
    resample_spacing: Any,
) -> None:
    if mode not in ("automatic", "interactive", "segment_everything"):
        raise PromptValidationError("mode must be 'automatic', 'interactive', or 'segment_everything'.")

    if mode == "segment_everything":
        if points is not None or label_prompt is not None:
            raise PromptValidationError(
                "segment_everything mode does not accept label_prompt or points (it segments all supported classes)."
            )
        if resample_spacing is not None:
            _validate_spacing(resample_spacing)
        return

    if label_prompt is not None:
        if not isinstance(label_prompt, list) or not all(isinstance(x, int) for x in label_prompt):
            raise PromptValidationError("label_prompt must be a JSON list of integers, e.g. [1] or [2,3,4].")
        if 0 in label_prompt:
            raise PromptValidationError("label_prompt must not include 0 (background) for automatic segmentation.")
        if any(x >= 255 for x in label_prompt):
            raise PromptValidationError("label_prompt values must be < 255.")
        if points is None:
            bad = [x for x in label_prompt if x not in _SUPPORTED_AUTO and not (133 <= x <= 254)]
            if bad:
                raise PromptValidationError(
                    f"Unsupported label_prompt {bad} for automatic mode. "
                    "Provide point prompts for zero-shot (133-254) or sub-classes."
                )

    if points is not None:
        if not isinstance(points, list) or not all(
            isinstance(p, list) and len(p) == 3 and all(isinstance(c, int) for c in p) for p in points
        ):
            raise PromptValidationError("points must be a JSON list of [x,y,z] integer coordinates.")
        if point_labels is None:
            raise PromptValidationError("point_labels must be provided together with points.")
        if not isinstance(point_labels, list) or len(point_labels) != len(points):
            raise PromptValidationError("point_labels must be a list matching the number of points.")
        if any(pl not in (-1, 0, 1, 2, 3) for pl in point_labels):
            raise PromptValidationError("point_labels values must be one of -1, 0, 1, 2, 3.")

    if point_labels is not None and points is None:
        raise PromptValidationError("points must be provided if point_labels are given.")

    if label_prompt is not None and points is not None and len(label_prompt) != 1:
        raise PromptValidationError(
            "When points and label_prompt are combined, label_prompt must contain exactly one class."
        )

    if mode == "interactive" and points is None:
        raise PromptValidationError("interactive mode requires points and point_labels.")

    if mode == "automatic" and label_prompt is None and points is not None:
        raise PromptValidationError("automatic mode does not accept points; use mode='interactive'.")

    if resample_spacing is not None:
        _validate_spacing(resample_spacing)


def validate_callback_url(url: str, *, allow_private_hosts: bool = True) -> str:
    """Validate a webhook callback URL. Only http/https are permitted."""
    if not url or not isinstance(url, str):
        raise PromptValidationError("callback_url must be a non-empty string.")
    parsed = urlparse(url.strip())
    if parsed.scheme not in ("http", "https"):
        raise PromptValidationError("callback_url must use http or https.")
    if not parsed.hostname:
        raise PromptValidationError("callback_url must include a host.")
    if not allow_private_hosts:
        host = parsed.hostname
        ip = None
        try:
            ip = ipaddress.ip_address(host)
        except ValueError:
            ip = None  # host is a name, not a literal IP
        if ip is not None:
            if ip.is_loopback or ip.is_private or ip.is_link_local or ip.is_reserved:
                raise PromptValidationError("callback_url targets a private/loopback address (disallowed).")
        elif host.lower() in ("localhost",) or host.lower().endswith(".local"):
            raise PromptValidationError("callback_url targets a local hostname (disallowed).")
    return url.strip()


def _validate_spacing(resample_spacing: Any) -> None:
    if not (
        isinstance(resample_spacing, list)
        and len(resample_spacing) == 3
        and all(isinstance(x, (int, float)) for x in resample_spacing)
    ):
        raise PromptValidationError("resample_spacing must be a JSON list of 3 numbers, e.g. [1.5,1.5,1.5].")
