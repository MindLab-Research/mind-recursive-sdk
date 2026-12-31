"""HTTP transport: auth headers, retries, error mapping, connection pools.

Three things here are load-bearing:

**Auth.** The Mind Recursive API key goes into ``X-API-Key`` verbatim. No prefix check, no
disguise. The stock Tinker SDK validates ``tml-``/``eyJ`` locally in
Tinker's auth token provider, which forced callers to
subclass ``str`` and override ``startswith`` to smuggle a ``sk-`` key past it.
Owning the transport is what makes that patch unnecessary.

**Connection pools.** Upstream separates training traffic from everything else
(``ClientConnectionPoolType.TRAIN``). We do the same: a long-lived pool for
training, a separate one for control and metadata calls, so a stalled
``forward_backward`` cannot starve a heartbeat.

**Byte fidelity.** ``forward_backward`` sends protobuf and its future resolves
to protobuf, so bodies are passed as raw bytes and responses are never
re-encoded. Decompression is disabled for the same reason the relay's own
proxy disables it: a response may be binary and must arrive byte-exact.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import random
import secrets
import socket
import threading
import time
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager, contextmanager
from typing import Any, Callable, Mapping

import httpx

from ._config import Config
from ._diagnostics import annotate, training_request
from ._errors import (
    APIConnectionError,
    APIError,
    APITimeoutError,
    RateLimitError,
    status_to_error,
)
from ._version import SDK_VERSION

__all__ = ["Transport", "AsyncTransport", "JSON_CONTENT_TYPE", "PROTO_CONTENT_TYPE"]

log = logging.getLogger("mind_recursive.transport")

JSON_CONTENT_TYPE = "application/json"
PROTO_CONTENT_TYPE = "application/x-protobuf"

#: Retry on transport faults, 429, and 5xx. Never on 4xx (other than 429):
#: replaying a rejected request only burns quota.
_RETRY_STATUSES = frozenset({408, 429, 500, 502, 503, 504, 507, 509})

_BACKOFF_BASE = 0.5
_BACKOFF_CAP = 30.0

_STREAM_POOL_LIMITS = httpx.Limits(
    max_connections=128,
    max_keepalive_connections=128,
    keepalive_expiry=60.0,
)

#: OS-level TCP keepalive probes (~60s dead-peer detection on Linux/macOS) so a
#: silently dropped cross-border or NAT flow cannot stall in ESTAB until timeout.
_TCP_KEEPIDLE_SECONDS = 30
_TCP_KEEPINTVL_SECONDS = 10
_TCP_KEEPCNT = 3


def _tcp_keepalive_socket_options() -> list[tuple[int, int, int]]:
    """Build cross-platform ``SO_KEEPALIVE`` options for httpx/httpcore sockets."""
    options: list[tuple[int, int, int]] = [(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)]
    keepidle = getattr(socket, "TCP_KEEPIDLE", None)
    if keepidle is None:
        keepidle = getattr(socket, "TCP_KEEPALIVE", None)
    if keepidle is not None:
        options.append((socket.IPPROTO_TCP, keepidle, _TCP_KEEPIDLE_SECONDS))
    if hasattr(socket, "TCP_KEEPINTVL"):
        options.append((socket.IPPROTO_TCP, socket.TCP_KEEPINTVL, _TCP_KEEPINTVL_SECONDS))
    if hasattr(socket, "TCP_KEEPCNT"):
        options.append((socket.IPPROTO_TCP, socket.TCP_KEEPCNT, _TCP_KEEPCNT))
    return options


def _encode_json(body: Any) -> bytes:
    try:
        return json.dumps(body, separators=(",", ":")).encode("utf-8")
    except (TypeError, ValueError, RecursionError) as error:
        # Mark only errors before sending. Decoding an acknowledgement can
        # raise the same exception types after a task has already been queued.
        vars(error)["_mind_recursive_unsent"] = True
        raise


def _new_traceparent() -> str:
    """生成标准 W3C traceparent（版本 00，sampled=01），不引入客户端 OTel Exporter。"""
    return f"00-{secrets.token_hex(16)}-{secrets.token_hex(8)}-01"


def _ensure_trace_headers(headers: dict[str, str]) -> str:
    """为单次逻辑请求补齐 W3C traceparent（保留调用方已有值）与可选 execution_id。"""
    existing = next(
        (v for k, v in headers.items() if k.lower() == "traceparent" and v.strip()),
        None,
    )
    if existing is None:
        existing = _new_traceparent()
        headers["traceparent"] = existing
    execution_id = os.environ.get("MINTRACKER_EXECUTION_ID", "").strip()
    if execution_id and not any(k.lower() == "x-mint-execution-id" for k in headers):
        headers["X-Mint-Execution-Id"] = execution_id
    return existing


def _backoff_delay(attempt: int, retry_after: float | None = None) -> float:
    """Exponential backoff with full jitter; ``Retry-After`` wins when sent."""
    if retry_after is not None and retry_after >= 0:
        return min(retry_after, _BACKOFF_CAP)
    ceiling = min(_BACKOFF_BASE * (2**attempt), _BACKOFF_CAP)
    return random.uniform(0, ceiling)


def _parse_retry_after(value: str | None) -> float | None:
    if not value:
        return None
    try:
        return float(value)
    except ValueError:
        return None  # HTTP-date form; fall back to our own backoff


class Transport:
    """Synchronous HTTP transport against one relay origin.

    Not thread-safe for configuration changes, but safe for concurrent
    requests: ``httpx.Client`` is, and we keep no per-request state.
    """

    def __init__(self, config: Config, *, user_agent: str | None = None) -> None:
        self._config = config
        self._user_agent = user_agent or SDK_VERSION
        self._clients: dict[str, httpx.Client] = {}
        self._clients_lock = threading.Lock()
        self._closed = False
        #: Called just before a retry sleeps. Reporting uses this to record
        #: ``upstream.retrying``; the hook is best-effort by construction, so a
        #: hook that raises never changes the request's outcome.
        self.on_retry: Callable[..., None] | None = None

    def _notify_retry(
        self,
        method: str,
        path: str,
        attempt: int,
        max_attempts: int,
        reason: str,
        delay: float,
    ) -> None:
        """Tell a caller-supplied hook that this request is about to retry."""
        callback = self.on_retry
        if callback is None:
            return
        try:
            callback(
                method=method,
                path=path,
                attempt=attempt,
                max_attempts=max_attempts,
                reason=reason,
                delay=delay,
            )
        except Exception:  # noqa: BLE001 - reporting must not break a request
            log.debug("retry hook failed (ignored)", exc_info=True)

    # -- headers --------------------------------------------------------------
    def _base_headers(self) -> dict[str, str]:
        """Headers on every request.

        ``X-API-Key`` carries the raw key. We deliberately do not also send
        ``Authorization: Bearer``: the relay accepts either, and sending one
        credential by one name keeps 401s unambiguous.
        """
        return {
            "X-API-Key": self._config.api_key,
            "User-Agent": self._user_agent,
            "Accept": JSON_CONTENT_TYPE,
        }

    # -- client pools ---------------------------------------------------------
    @staticmethod
    def _pool_limits(pool: str) -> httpx.Limits:
        if pool == "sample-stream":
            return _STREAM_POOL_LIMITS
        if pool in ("train", "sample"):
            return httpx.Limits(max_connections=128, max_keepalive_connections=64)
        if pool == "heartbeat":
            return httpx.Limits(max_connections=4, max_keepalive_connections=2)
        if pool == "report":
            return httpx.Limits(max_connections=8, max_keepalive_connections=4)
        return httpx.Limits(max_connections=64, max_keepalive_connections=16)

    @staticmethod
    def _resolve_http2(enabled: bool) -> bool:
        if not enabled:
            return False
        try:
            import h2  # noqa: F401
        except ImportError:
            log.warning(
                "http2=True requested but 'h2' is not installed; falling back to HTTP/1.1"
            )
            return False
        return True

    def _client_options(self, pool: str, *, asynchronous: bool = False) -> dict[str, Any]:
        config = self._config
        stream = pool == "sample-stream"
        keepalive = stream or pool == "heartbeat"
        options: dict[str, Any] = {
            "limits": self._pool_limits(pool),
            "http2": self._resolve_http2(config.http2),
            "trust_env": config.trust_env,
        }
        # An explicit HTTPX transport disables environment proxy discovery.
        if keepalive and not config.trust_env:
            transport = httpx.AsyncHTTPTransport if asynchronous else httpx.HTTPTransport
            options["transport"] = transport(
                **options, socket_options=_tcp_keepalive_socket_options()
            )
        options["timeout"] = httpx.Timeout(
            config.timeout,
            connect=config.connect_timeout,
            read=config.stream_read_timeout if stream else config.timeout,
        )
        return options

    def _client(self, pool: str, base_url: str) -> httpx.Client:
        """Keep training, heartbeat, reporting, streams, and control in separate pools."""
        key = f"{pool}:{base_url}"
        with self._clients_lock:
            if self._closed:
                raise RuntimeError("transport is closed")
            client = self._clients.get(key)
            if client is None:
                client = httpx.Client(
                    base_url=base_url,
                    **self._client_options(pool),
                    follow_redirects=False,
                    headers={"Accept-Encoding": "identity"},
                )
                self._clients[key] = client
            return client

    # -- requests -------------------------------------------------------------
    def request(
        self,
        method: str,
        path: str,
        *,
        base_url: str,
        pool: str = "control",
        json_body: Any | None = None,
        content: bytes | None = None,
        content_type: str | None = None,
        params: Mapping[str, Any] | None = None,
        accept: str = JSON_CONTENT_TYPE,
        extra_headers: Mapping[str, str] | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
        allow_statuses: frozenset[int] | None = None,
    ) -> httpx.Response:
        """Issue a request, retrying retryable failures.

        Exactly one of ``json_body`` or ``content`` may be given. ``content``
        is sent verbatim, which is what the protobuf path needs. ``params``
        becomes the query string; the relay appends it to the upstream URL
        unchanged.

        ``allow_statuses`` returns those HTTP statuses to the caller instead of
        treating them as errors. ``retrieve_future`` needs this for 408: there,
        408 is the normal "still pending" signal, not a retryable failure.

        Returns:
            The successful response.

        Raises:
            APIError: a non-retryable status, or the retry budget ran out.
            APIConnectionError: the request never produced a response.
        """
        if self._closed:
            raise RuntimeError("transport is closed")
        if json_body is not None and content is not None:
            raise ValueError("pass json_body or content, not both")

        headers = self._base_headers()
        headers["Accept"] = accept
        if content is not None:
            headers["Content-Type"] = content_type or PROTO_CONTENT_TYPE
            body = content
        elif json_body is not None:
            headers["Content-Type"] = JSON_CONTENT_TYPE
            # separators: compact, and stable for any fingerprinting upstream.
            body = _encode_json(json_body)
        else:
            body = None
        if extra_headers:
            headers.update(extra_headers)
        _ensure_trace_headers(headers)

        log_path, training = training_request(self._config, base_url, path)
        future = json_body.get("request_id") if path == "/retrieve_future" and isinstance(json_body, dict) else None
        budget = self._config.max_retries if max_retries is None else max_retries
        client = self._client(pool, base_url)
        request_timeout = (
            httpx.Timeout(timeout, connect=min(self._config.connect_timeout, timeout))
            if timeout is not None
            else httpx.USE_CLIENT_DEFAULT
        )

        ambiguous_response = False
        last_error: Exception | None = None
        for attempt in range(budget + 1):
            try:
                response = client.request(
                    method,
                    path,
                    content=body,
                    params=params,
                    headers=headers,
                    timeout=request_timeout,
                )
            except httpx.TimeoutException as exc:
                last_error = APITimeoutError(f"{method} {path} timed out", path=path)
                if attempt >= budget:
                    if training or future is not None:
                        annotate(
                            last_error, None, base=base_url, path=log_path,
                            headers=headers, future=future,
                        )
                    raise last_error from exc
            except httpx.HTTPError as exc:
                last_error = APIConnectionError(
                    f"{method} {path} failed to reach the relay: {exc}", path=path
                )
                if attempt >= budget:
                    if training or future is not None:
                        annotate(
                            last_error, None, base=base_url, path=log_path,
                            headers=headers, future=future,
                        )
                    raise last_error from exc
            else:
                if response.status_code < 400 or (
                    allow_statuses and response.status_code in allow_statuses
                ):
                    return response
                if response.status_code in _RETRY_STATUSES and attempt < budget:
                    # Of the retryable HTTP statuses, only 429 is a clear rejection.
                    if response.status_code != 429:
                        ambiguous_response = True
                    retry_after = _parse_retry_after(response.headers.get("Retry-After"))
                    delay = _backoff_delay(attempt, retry_after)
                    log.debug(
                        "retrying %s %s after status %s in %.2fs (attempt %d/%d)",
                        method, log_path, response.status_code, delay, attempt + 1, budget,
                    )
                    if pool != "report":
                        self._notify_retry(
                            method, log_path, attempt + 1, budget,
                            f"HTTP {response.status_code}", delay,
                        )
                    response.close()
                    time.sleep(delay)
                    continue
                error = self._to_error(response, method, path)
                error._ambiguous_retry = ambiguous_response or last_error is not None
                if training or future is not None:
                    annotate(error, response, path=log_path, future=future)
                raise error

            # Transport fault with budget remaining.
            delay = _backoff_delay(attempt)
            if pool != "report":
                self._notify_retry(
                    method, log_path, attempt + 1, budget,
                    type(last_error).__name__ if last_error else "transport error",
                    delay,
                )
            time.sleep(delay)

        raise last_error or APIError(f"{method} {path} exhausted its retry budget", path=path)

    def _generate_headers(self, sampler: str) -> dict[str, str]:
        headers = {
            **self._base_headers(),
            "Accept": "text/event-stream",
            "X-MR-Sampling-Session-ID": sampler,
        }
        _ensure_trace_headers(headers)
        return headers

    @contextmanager
    def _stream_errors(self, response: httpx.Response | None = None) -> Iterator[None]:
        request_id = response.headers.get("X-Sampling-Request-ID") if response else None
        try:
            yield
        except httpx.TimeoutException as exc:
            raise APITimeoutError(
                "generation stream timed out", path="/generate", request_id=request_id
            ) from exc
        except httpx.HTTPError as exc:
            raise APIConnectionError(
                "generation stream failed", path="/generate", request_id=request_id
            ) from exc

    @contextmanager
    def generate(
        self, base_url: str, sampler: str, body: dict[str, Any]
    ) -> Iterator[httpx.Response]:
        # Generation is not idempotent. Bypass the transport retry loop.
        with self._stream_errors(), self._client("sample-stream", base_url).stream(
            "POST", "/generate", headers=self._generate_headers(sampler), json=body
        ) as response:
            with self._stream_errors(response):
                if not response.is_success:
                    response.read()
                    raise self._generate_error(response)
                yield response

    def _generate_error(self, response: httpx.Response) -> APIError:
        error = self._to_error(response, "POST", "/generate")
        error.request_id = response.headers.get("X-Sampling-Request-ID")
        annotate(error, response, path="/generate")
        return error

    def _to_error(self, response: httpx.Response, method: str, path: str) -> APIError:
        """Turn an error response into the right exception.

        Two envelope shapes exist on these endpoints: the Tinker-style shape
        ``{"error": ..., "category": ...}`` and the relay's ``{"message": ...}``.
        We read both so the message is never swallowed.
        """
        raw = b""
        try:
            raw = response.content
        except Exception:  # pragma: no cover - body already consumed/aborted
            pass

        message = ""
        category: str | None = None
        try:
            payload = json.loads(raw.decode("utf-8"))
        except (ValueError, UnicodeDecodeError):
            payload = None
        if isinstance(payload, dict):
            for key in ("error", "message", "detail"):
                value = payload.get(key)
                if isinstance(value, dict):
                    value = value.get("message")
                if isinstance(value, str) and value.strip():
                    message = value.strip()
                    break
            raw_category = payload.get("category")
            if isinstance(raw_category, str):
                category = raw_category
        if not message:
            snippet = raw[:200].decode("utf-8", "replace").strip()
            message = snippet or f"HTTP {response.status_code}"

        status = response.status_code
        if status == 404 and category is None:
            # The single most common unrouted 404 is a base URL carrying an old
            # plane suffix or full endpoint rather than an absent resource.
            message = (
                f"{message} -- check the base URL is the relay origin; the SDK "
                f"appends the fixed /api/mindrsi/v1 root itself "
                f"(requested {base_hint(response)})"
            )
        if status == 429:
            return RateLimitError(
                message,
                status=status,
                category=category,
                path=path,
                body=raw,
                retry_after=_parse_retry_after(response.headers.get("Retry-After")),
            )
        error_type = (
            APITimeoutError if path == "/generate" and status == 408 else status_to_error(status)
        )
        return error_type(
            message, status=status, category=category, path=path, body=raw
        )

    # -- lifecycle ------------------------------------------------------------
    def close(self) -> None:
        with self._clients_lock:
            self._closed = True
            clients = list(self._clients.values())
            self._clients.clear()
        for client in clients:
            client.close()

    def __enter__(self) -> Transport:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()


class AsyncTransport(Transport):
    """Async twin of :class:`Transport`, using ``httpx.AsyncClient``.

    Same headers, pools, retry budget and error mapping as the sync transport;
    only the waiting is different. The backend sees identical requests.
    """

    def __init__(self, config: Config, *, user_agent: str | None = None) -> None:
        super().__init__(config, user_agent=user_agent)
        self._clients = {}

    def _client(self, pool: str, base_url: str) -> httpx.AsyncClient:
        if self._closed:
            raise RuntimeError("transport is closed")
        key = f"{pool}:{base_url}"
        client = self._clients.get(key)
        if client is None:
            client = httpx.AsyncClient(
                base_url=base_url,
                **self._client_options(pool, asynchronous=True),
                follow_redirects=False,
                headers={"Accept-Encoding": "identity"},
            )
            self._clients[key] = client
        return client

    @asynccontextmanager
    async def generate_async(
        self, base_url: str, sampler: str, body: dict[str, Any]
    ) -> AsyncIterator[httpx.Response]:
        with self._stream_errors():
            async with self._client("sample-stream", base_url).stream(
                "POST", "/generate", headers=self._generate_headers(sampler), json=body
            ) as response:
                with self._stream_errors(response):
                    if not response.is_success:
                        await response.aread()
                        raise self._generate_error(response)
                    yield response

    async def request(  # type: ignore[override]
        self,
        method: str,
        path: str,
        *,
        base_url: str,
        pool: str = "control",
        json_body: Any | None = None,
        content: bytes | None = None,
        content_type: str | None = None,
        params: Mapping[str, Any] | None = None,
        accept: str = JSON_CONTENT_TYPE,
        extra_headers: Mapping[str, str] | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
        allow_statuses: frozenset[int] | None = None,
    ) -> httpx.Response:
        if self._closed:
            raise RuntimeError("transport is closed")
        if json_body is not None and content is not None:
            raise ValueError("pass json_body or content, not both")

        headers = self._base_headers()
        headers["Accept"] = accept
        if content is not None:
            headers["Content-Type"] = content_type or PROTO_CONTENT_TYPE
            body = content
        elif json_body is not None:
            headers["Content-Type"] = JSON_CONTENT_TYPE
            body = _encode_json(json_body)
        else:
            body = None
        if extra_headers:
            headers.update(extra_headers)
        _ensure_trace_headers(headers)

        log_path, training = training_request(self._config, base_url, path)
        future = json_body.get("request_id") if path == "/retrieve_future" and isinstance(json_body, dict) else None
        budget = self._config.max_retries if max_retries is None else max_retries
        client = self._client(pool, base_url)
        request_timeout = (
            httpx.Timeout(timeout, connect=min(self._config.connect_timeout, timeout))
            if timeout is not None
            else httpx.USE_CLIENT_DEFAULT
        )

        ambiguous_response = False
        last_error: Exception | None = None
        for attempt in range(budget + 1):
            try:
                response = await client.request(
                    method,
                    path,
                    content=body,
                    params=params,
                    headers=headers,
                    timeout=request_timeout,
                )
            except httpx.TimeoutException as exc:
                last_error = APITimeoutError(f"{method} {path} timed out", path=path)
                if attempt >= budget:
                    if training or future is not None:
                        annotate(
                            last_error, None, base=base_url, path=log_path,
                            headers=headers, future=future,
                        )
                    raise last_error from exc
            except httpx.HTTPError as exc:
                last_error = APIConnectionError(
                    f"{method} {path} failed to reach the relay: {exc}", path=path
                )
                if attempt >= budget:
                    if training or future is not None:
                        annotate(
                            last_error, None, base=base_url, path=log_path,
                            headers=headers, future=future,
                        )
                    raise last_error from exc
            else:
                if response.status_code < 400 or (
                    allow_statuses and response.status_code in allow_statuses
                ):
                    return response
                if response.status_code in _RETRY_STATUSES and attempt < budget:
                    if response.status_code != 429:
                        ambiguous_response = True
                    retry_after = _parse_retry_after(response.headers.get("Retry-After"))
                    delay = _backoff_delay(attempt, retry_after)
                    log.debug(
                        "retrying %s %s after status %s in %.2fs (attempt %d/%d)",
                        method, log_path, response.status_code, delay, attempt + 1, budget,
                    )
                    if pool != "report":
                        self._notify_retry(
                            method, log_path, attempt + 1, budget,
                            f"HTTP {response.status_code}", delay,
                        )
                    await response.aclose()
                    await asyncio.sleep(delay)
                    continue
                error = self._to_error(response, method, path)
                error._ambiguous_retry = ambiguous_response or last_error is not None
                if training or future is not None:
                    annotate(error, response, path=log_path, future=future)
                raise error

            delay = _backoff_delay(attempt)
            if pool != "report":
                self._notify_retry(
                    method, log_path, attempt + 1, budget,
                    type(last_error).__name__ if last_error else "transport error",
                    delay,
                )
            await asyncio.sleep(delay)

        raise last_error or APIError(f"{method} {path} exhausted its retry budget", path=path)

    async def aclose(self) -> None:
        for client in self._clients.values():
            await client.aclose()
        self._clients.clear()
        self._closed = True

    def close(self) -> None:  # pragma: no cover - async callers use aclose()
        raise RuntimeError("AsyncTransport must be closed with await aclose()")


def base_hint(response: httpx.Response) -> str:
    """The absolute URL a response came from, for error messages."""
    try:
        return str(response.request.url)
    except Exception:  # pragma: no cover
        return "unknown URL"
