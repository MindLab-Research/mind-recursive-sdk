"""Request correlation and diagnostic metadata for training endpoints."""

from __future__ import annotations

from datetime import UTC, datetime
from urllib.parse import urlsplit

import httpx

from ._config import Config
from ._errors import MindRecursiveError


def training_request(config: Config, base: str, path: str) -> tuple[str, bool]:
    is_training = base in (
        config.train_base_url,
        config.service_train_base_url,
        config.session_base_url,
        config.sample_base_url,
        config.service_sample_base_url,
    ) or (base == config.service_base_url and path == "/retrieve_future")
    if not is_training:
        return path, False
    if base == config.session_base_url and path.endswith(("/heartbeat", "/finish")):
        return "/{session_id}/" + path.rsplit("/", 1)[-1], True
    return path.split("?", 1)[0], True


def annotate(
    error: Exception,
    response: httpx.Response | None,
    *,
    base: str = "",
    path: str = "",
    headers: dict[str, str] | None = None,
    future: str | None = None,
    operation: str | None = None,
    include_status: bool = True,
) -> None:
    sent = httpx.Headers(headers)
    received = httpx.Headers()
    if response is not None:
        received = response.headers
        try:
            request = response.request
        except RuntimeError:
            pass
        else:
            sent = request.headers
            base = str(request.url)
            path = path or request.url.path

    op = operation or path.split("?", 1)[0].rsplit("/", 1)[-1] or "unknown"
    gateway = (received.get("X-Gateway-Request-ID") or "").strip() or None
    trace_id = (received.get("X-Trace-Id") or "").strip() or None
    if trace_id is None:
        parts = (sent.get("traceparent") or "").strip().split("-")
        if len(parts) == 4 and len(parts[1]) == 32 and parts[1] != "0" * 32:
            try:
                int(parts[1], 16)
            except ValueError:
                pass
            else:
                trace_id = parts[1].lower()

    status = (
        response.status_code
        if include_status and response is not None
        else None
    )
    summary: dict[str, str | int | None] = {
        "site": urlsplit(base).hostname,
        "timestamp": datetime.now(UTC).isoformat(timespec="seconds"),
        "operation": op,
        "status": status,
        "future_id": future,
    }
    vars(error).update(
        summary,
        gateway_request_id=gateway,
        trace_id=trace_id,
    )
    if gateway:
        summary["gateway_request_id"] = gateway
    elif trace_id:
        summary["trace_id"] = trace_id
    details = " ".join(f"{k}={v}" for k, v in summary.items() if v is not None)
    if isinstance(error, MindRecursiveError):
        error.diagnostic_details = details
    else:
        error.add_note(details)
