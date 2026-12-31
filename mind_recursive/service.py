"""``ServiceClient``: one training session, created and owned.

Constructing one opens the session -- ``POST client/config`` followed by
``POST create_session`` -- and that is the class's whole definition: it exists
to create a session and hold it. There is no read-only mode. The trainer and
sampler are handles onto resources inside the session, not clients; a client
may create several trainers, each adding a model under the same session.
Reporting is not a handle either: a session has exactly one writer, so
``log`` / ``event`` / ``metric`` / ``artifact`` / ``summary`` live on the
client itself.

Anything that does not need a session is not here. Capabilities, health and
(when the platform serves them) ``whoami`` / ``list_sessions`` / billing live
on :class:`~mind_recursive.user.UserClient`, which creates nothing. Splitting them
means a connectivity check no longer leaves a session record behind, and this
class's arguments -- ``heartbeat_seconds``, ``tags`` -- are all about the
session it is opening, with no mode in which they mean nothing.
"""

from __future__ import annotations

import asyncio
import logging
import threading
import warnings
from concurrent.futures import Future
from typing import Any, Callable, Coroutine, Mapping

import httpx

from . import _protocol as P
from ._config import Config, build_config, web_session_url
from ._console import emit
from ._diagnostics import annotate
from ._errors import ConfigurationError, GoneError, SessionClosedError
from ._futures import APIFuture, AsyncFutureResolver, FutureResolver, _zstd_available
from ._session import DEFAULT_HEARTBEAT_SECONDS, ClientConfig, Heartbeat
from ._transport import AsyncTransport, JSON_CONTENT_TYPE, Transport
from .reporter import Reporter
from .types import LoraConfig, ModelInfo, SamplerKind, ServerCapabilities

__all__ = ["ServiceClient", "SDK_VERSION"]

from mind_recursive._version import SDK_VERSION as _SDK_VERSION

log = logging.getLogger("mind_recursive.service")

#: Re-exported from ``mind_recursive._version`` so the literal lives in exactly one
#: place; the server reads it to resolve version-gated flags.
SDK_VERSION = _SDK_VERSION


def _trainer_lifecycle(
    model_id: str, body: Mapping[str, Any]
) -> tuple[str, str, dict[str, Any]]:
    """Build the lifecycle event for a resolved trainer create."""
    state_path = body.get("state_path")
    load_optimizer = body.get("load_optimizer")
    details: dict[str, Any] = {
        "model_id": model_id,
        "base_model": body.get("base_model"),
    }
    if state_path:
        details["state_path"] = state_path
        summary = f"trainer resumed from checkpoint: {model_id}"
        event_type = "trainer.resumed"
        if load_optimizer is not None:
            details["load_optimizer"] = load_optimizer
    else:
        summary = f"trainer created: {model_id}"
        event_type = "trainer.created"
    if "training_mode" in body:
        details["training_mode"] = body["training_mode"]
    lora = body.get("lora_config")
    if isinstance(lora, Mapping) and lora.get("rank") is not None:
        details["rank"] = lora["rank"]
    return event_type, summary, details


def _sampler_lifecycle(
    sampling_session_id: str,
    *,
    kind: SamplerKind,
    base_model: str | None = None,
    model_path: str | None = None,
    model_id: str | None = None,
) -> tuple[str, str, dict[str, Any]]:
    """Build the lifecycle event for a resolved sampler create."""
    details: dict[str, Any] = {
        "sampling_session_id": sampling_session_id,
        "kind": kind,
    }
    if base_model:
        details["base_model"] = base_model
    if model_path:
        details["model_path"] = model_path
    if model_id:
        details["model_id"] = model_id
    return (
        "sampler.created",
        f"sampler created ({kind}): {sampling_session_id}",
        details,
    )


def _closing_lifecycle(
    session_id: str, status: str | None, detail: str | None
) -> tuple[str, str, dict[str, Any]]:
    """Build the lifecycle event for a session that is closing."""
    data: dict[str, Any] = {"session_id": session_id}
    if status:
        data["status"] = status
    if detail:
        data["detail"] = detail
    note = f" ({status})" if status else ""
    return "session.closing", f"session closing{note}", data


def _warn_checkpoint_api_change(method: str) -> None:
    warnings.warn(
        f"{method} will be removed in 0.4.0. Switch to create_trainer_from_state.",
        FutureWarning,
        stacklevel=3,
    )


class CheckpointClient:
    """Checkpoint creation shared by service sessions and managed training transports."""

    def require_session(self) -> str:
        raise NotImplementedError

    def next_model_seq(self) -> int:
        raise NotImplementedError

    def _create_trainer(
        self, path: str, body: dict[str, Any], config: LoraConfig | None = None, *, lora_only: bool = False
    ) -> Any:
        raise NotImplementedError

    def create_trainer_from_state(
        self,
        path: str,
        *,
        base_model: str | None = None,
        load_optimizer: bool | None = False,
        lora_config: Mapping[str, Any] | LoraConfig | None = None,
        user_metadata: dict[str, Any] | None = None,
        weights_access_token: str | None = None,
        optimizer: Any | None = None,
    ) -> Any:
        """Create a new trainer from a save_state checkpoint.

        Omit base_model and lora_config to inherit the model and training mode.
        For LoRA, pass a mapping of rank, train_mlp and/or train_attn.
        By default only weights are loaded. True restores the saved optimizer,
        and None delegates to the server default for legacy LoRA calls.
        """
        body, config = self._checkpoint_request(
            path, base_model, user_metadata, weights_access_token, optimizer,
            load_optimizer=load_optimizer, lora_config=lora_config,
        )
        return self._create_trainer(
            P.PATH_CREATE_MODEL_FROM_STATE, body, config, lora_only=lora_config is not None
        )

    def create_training_client_from_state(
        self,
        path: str,
        base_model: str | None = None,
        user_metadata: dict[str, str] | None = None,
        weights_access_token: str | None = None,
        optimizer: Any | None = None,
    ) -> Any:
        """Initialize a new full or LoRA trainer from checkpoint weights only.

        Use create_trainer_from_state. This method will be removed in 0.4.0.

        The checkpoint supplies the model and training mode. MinT checks compatibility
        when a target ``base_model`` is supplied. Use a ``save_state`` path, not a sampler export.
        """
        _warn_checkpoint_api_change("create_training_client_from_state")
        return self.create_trainer_from_state(
            path, base_model=base_model, user_metadata=user_metadata,
            weights_access_token=weights_access_token, optimizer=optimizer,
        )

    def create_training_client_from_state_with_optimizer(
        self,
        path: str,
        base_model: str | None = None,
        user_metadata: dict[str, str] | None = None,
        weights_access_token: str | None = None,
    ) -> Any:
        """Resume a full or LoRA trainer with the saved optimizer state.

        Use create_trainer_from_state. This method will be removed in 0.4.0.

        For Jev, use the same number of training ranks as when saving.
        """
        _warn_checkpoint_api_change("create_training_client_from_state_with_optimizer")
        return self.create_trainer_from_state(
            path, base_model=base_model, user_metadata=user_metadata,
            weights_access_token=weights_access_token, load_optimizer=True,
        )

    def _checkpoint_request(
        self,
        path: str,
        base_model: str | None,
        user_metadata: dict[str, str] | None,
        weights_access_token: str | None,
        optimizer: Any | None,
        *,
        load_optimizer: bool | None,
        lora_config: Mapping[str, Any] | LoraConfig | None,
    ) -> tuple[dict[str, Any], LoraConfig | None]:
        if not isinstance(path, str) or not path.strip():
            raise ConfigurationError("path must be a non-empty checkpoint path")
        if base_model is not None and (not isinstance(base_model, str) or not base_model.strip()):
            raise ConfigurationError("base_model must be a non-empty string")
        if weights_access_token is not None:
            raise ConfigurationError(
                "weights_access_token is not supported by this relay"
            )
        if optimizer is not None:
            opt_type = (
                optimizer.get("type")
                if isinstance(optimizer, Mapping)
                else getattr(optimizer, "type", None)
            )
            if opt_type not in (None, "adamw"):
                raise ConfigurationError(
                    f"only the AdamW optimizer is supported, got {opt_type!r}"
                )
        if isinstance(lora_config, LoraConfig):
            if lora_config.seed is not None or lora_config.train_unembed:
                raise ConfigurationError("checkpoint restore does not support seed or train_unembed")
            lora_config = {
                "rank": lora_config.rank,
                "train_mlp": lora_config.train_mlp,
                "train_attn": lora_config.train_attn,
            }
        if lora_config is None:
            lora_config = {}
        if not isinstance(lora_config, Mapping) or set(lora_config) - {"rank", "train_mlp", "train_attn"}:
            raise ConfigurationError("lora_config must specify only rank, train_mlp and train_attn")
        rank = lora_config.get("rank")
        train_mlp = lora_config.get("train_mlp")
        train_attn = lora_config.get("train_attn")
        if rank is not None and (
            isinstance(rank, bool) or not isinstance(rank, int) or rank <= 0
        ):
            raise ConfigurationError(
                f"rank must be a positive integer or None, got {rank!r}"
            )
        for name, value in (
            ("train_mlp", train_mlp),
            ("train_attn", train_attn),
            ("load_optimizer", load_optimizer),
        ):
            if value is not None and not isinstance(value, bool):
                raise ConfigurationError(f"{name} must be a bool or None, got {value!r}")

        # Only what the caller actually asked for goes on the wire; an absent
        # key is how this API says "let the artifact decide".
        lora: dict[str, Any] = {}
        if rank is not None:
            lora["rank"] = rank
        if train_mlp is not None:
            lora["train_mlp"] = train_mlp
        if train_attn is not None:
            lora["train_attn"] = train_attn

        body: dict[str, Any] = {
            "type": "create_model_from_state",
            "session_id": self.require_session(),
            "model_seq_id": self.next_model_seq(),
            "state_path": path,
        }
        if load_optimizer is not None:
            body["load_optimizer"] = load_optimizer
        if base_model is not None:
            body["base_model"] = base_model
        if user_metadata:
            body["user_metadata"] = dict(user_metadata)
        if lora:
            body["lora_config"] = lora
        config = (
            LoraConfig(rank=rank, train_mlp=train_mlp, train_attn=train_attn)
            if rank is not None and train_mlp is not None and train_attn is not None
            else None
        )
        return body, config


class _SamplingLoop:
    """Run sync fan-out without a worker thread per sample.

    When a limit is configured, async callers also submit here so all samplers
    share one semaphore. The HTTP client belongs only to this loop.
    """

    def __init__(self, config: Config, on_retry: Callable[..., None]) -> None:
        self.transport = AsyncTransport(config)
        self.transport.on_retry = on_retry
        self.loop = asyncio.new_event_loop()
        self.thread = threading.Thread(target=self._run, name="mr-sampling", daemon=True)
        self.thread.start()

    def _run(self) -> None:
        with asyncio.Runner(loop_factory=lambda: self.loop):
            try:
                self.loop.run_forever()
            finally:
                pending = asyncio.all_tasks(self.loop)
                for task in pending:
                    task.cancel()
                if pending:
                    self.loop.run_until_complete(asyncio.gather(*pending, return_exceptions=True))
                self.loop.run_until_complete(self.transport.aclose())

    def close(self) -> None:
        self.loop.call_soon_threadsafe(self.loop.stop)
        self.thread.join()


class ServiceClient(CheckpointClient):
    """One training session on the Mind Recursive platform, opened on construction.

    In 0.4.0, create_lora_training_client and create_sampling_client (including
    async variants) move to mind_recursive.tinker. Use create_lora_trainer
    and create_sampler. Session checks, sequence allocation, future resolvers
    and protobuf submission become private; read session_id for the session ID.

    Trainers, samplers and the reporter are all created from here and none
    hold a connection of their own. This client owns the transport, the
    session and the billing identity, so closing it is the only cleanup a
    caller has to perform.

    Constructing one creates a server-side session, which is a billable
    record. For questions that need no session -- which models are served, is
    the backend up -- use :class:`~mind_recursive.user.UserClient` instead.

    Args:
        api_key: user key (``sk-...``). Falls back to ``MIND_RECURSIVE_API_KEY``.
        base_url: platform origin, with or without the fixed ``/api/mindrsi/v1``
            suffix. Falls back to ``MIND_RECURSIVE_BASE_URL``, then the
            production default.
        timeout: per-request timeout in seconds for the data plane.
        stream_read_timeout: seconds to wait for the next response bytes in
            sample_stream and sample_stream_async, including the first read.
            Defaults to min(timeout, 180). Fleet heartbeats reset this timer.
        max_retries: retries for retryable failures (transport, 429, 5xx).
        max_sampling_concurrency: optional positive limit on in-flight samples
            across this client's samplers, shared by sample and sample_async.
            Defaults to None (no SDK sampling limit). Streams are independent.
        heartbeat_seconds: session keep-alive interval.
        name: human-readable name for this session, shown as the title of
            the run in the web console. Optional and free-form; it
            is a label, not an id -- several sessions may share one.
        client_id: opaque id correlating every session this process opens, so
            the platform can group them. Recorded as a field on the session,
            sent in ``create_session``. It is neither a credential nor a
            routing key, so it is not a request header; free-form business
            labels belong in ``tags`` or ``user_metadata`` on the same call.
        tags: session tags, sent in ``create_session``.
        user_metadata: session metadata, sent in ``create_session``.

    Example::

        import mind_recursive

        sc = mind_recursive.ServiceClient(name="GRPO on GSM8K", client_id="grpo-exp-20261118")
        trainer = sc.create_lora_trainer(base_model="Qwen/Qwen3.8-27B", rank=32)
        sc.log("training starts")
    """

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout: float = 600.0,
        connect_timeout: float = 30.0,
        stream_read_timeout: float | None = None,
        max_retries: int = 3,
        max_sampling_concurrency: int | None = None,
        heartbeat_seconds: float = DEFAULT_HEARTBEAT_SECONDS,
        name: str | None = None,
        client_id: str | None = None,
        trust_env: bool = False,
        http2: bool | None = None,
        config: Config | None = None,
        tags: list[str] | None = None,
        user_metadata: dict[str, Any] | None = None,
    ) -> None:
        if max_sampling_concurrency is not None and (
            not isinstance(max_sampling_concurrency, int)
            or isinstance(max_sampling_concurrency, bool)
            or max_sampling_concurrency < 1
        ):
            raise ValueError("max_sampling_concurrency must be a positive integer or None")
        self._config = config or build_config(
            api_key=api_key,
            base_url=base_url,
            timeout=timeout,
            connect_timeout=connect_timeout,
            stream_read_timeout=stream_read_timeout,
            max_retries=max_retries,
            trust_env=trust_env,
            http2=http2,
        )
        self._transport = Transport(self._config)
        # Retry diagnostics are reported as events, best-effort. The callback
        # is set before the session exists; _on_retry stays silent until there
        # is a session to address.
        self._transport.on_retry = self._on_retry
        self._heartbeat_seconds = heartbeat_seconds
        self._name = name
        self._async_transport: AsyncTransport | None = None
        self._async_loop: asyncio.AbstractEventLoop | None = None
        self._async_lock = threading.Lock()
        self._client_id = client_id

        self._lock = threading.RLock()
        self._session_id: str | None = None
        self._client_config: ClientConfig | None = None
        self._heartbeat: Heartbeat | None = None
        self._closed = False
        # Staged here, then copied into the create_session body below.
        self._pending_tags = list(tags or [])
        self._pending_metadata: dict[str, Any] = dict(user_metadata or {})
        self._model_seq = 0
        self._sampling_seq = 0
        self._sampling_loop: _SamplingLoop | None = None
        self._sampling_slots = (
            None if max_sampling_concurrency is None else asyncio.Semaphore(max_sampling_concurrency)
        )
        #: Set by the first close path to report ``session.closing``, so a
        #: second close -- sequential or concurrent -- does not report again.
        self._closing_reported = False
        #: One reporter per client, and it lives on the client: a session has
        #: exactly one writer, so there is nothing to create or disambiguate.
        self._reporter = Reporter(service=self)

        # Constructing this class *is* creating the session; there is no mode
        # in which it holds none. A failure here leaves nothing behind.
        try:
            self._open_session()
        except Exception:
            self._reporter.close(timeout=0.0)
            self._transport.close()
            raise

    # -- introspection --------------------------------------------------------
    @property
    def config(self) -> Config:
        return self._config

    @property
    def session_id(self) -> str | None:
        """The upstream session id.

        Set from construction onwards -- there is no window in which a live
        client has no session -- and cleared by :meth:`close`.
        """
        return self._session_id

    @property
    def name(self) -> str | None:
        """The session's display name, as passed to the constructor."""
        return self._name

    @property
    def client_id(self) -> str | None:
        """The process-correlation id recorded on this session, if any."""
        return self._client_id

    def _headers(self, extra: Mapping[str, str] | None = None) -> dict[str, str]:
        """Per-request headers on top of the transport's own.

        The SDK sends no custom headers, so this is empty unless a caller
        passes something. ``client_id`` is not one: it is neither a credential
        nor a routing key -- just a label saying which sessions came from one
        process -- so it belongs on the session resource, and
        ``create_session`` records it. Neither Tinker nor Fireworks declares
        an attribution header either.
        """
        return dict(extra or {})

    # -- session --------------------------------------------------------------
    def require_session(self) -> str:
        """The session id, for the trainer / sampler / reporter to address.

        The session exists from construction, so this only has to rule out a
        client that has since been closed.
        """
        with self._lock:
            if self._closed or self._session_id is None:
                raise SessionClosedError("this ServiceClient has been closed")
            return self._session_id

    @property
    def client_config(self) -> ClientConfig:
        """Server-negotiated flags, fetched on first access."""
        with self._lock:
            if self._client_config is None:
                self._client_config = self._negotiate_config()
            return self._client_config

    def _negotiate_config(self) -> ClientConfig:
        """``POST client/config``.

        A failure here is not fatal: we fall back to documented defaults rather
        than refusing to train, but we say so, because the defaults are a guess
        at someone else's policy.
        """
        try:
            payload = self._post_json(
                P.PATH_CLIENT_CONFIG,
                {"sdk_version": SDK_VERSION},
                base_url=self._config.service_base_url,
            )
        except Exception as exc:  # noqa: BLE001
            log.warning(
                "client/config negotiation failed (%s); falling back to defaults", exc
            )
            return ClientConfig()
        return ClientConfig.from_wire(payload)

    def _open_session(self) -> None:
        """``POST create_session`` and start the heartbeat.

        Caller must hold ``self._lock``. Config is negotiated first because the
        response governs how subsequent requests must behave.
        """
        if self._client_config is None:
            self._client_config = self._negotiate_config()

        body: dict[str, Any] = {
            "tags": list(self._pending_tags),
            "sdk_version": SDK_VERSION,
        }
        # A field on the session, not a header: it identifies the process that
        # opened the session, which is a property of the session.
        if self._name:
            body["name"] = self._name
        if self._client_id:
            body["client_id"] = self._client_id
        if self._pending_metadata:
            body["user_metadata"] = dict(self._pending_metadata)

        payload = self._post_json(
            P.PATH_CREATE_SESSION,
            body,
            base_url=self._config.session_base_url,
        )
        session_id = payload.get("session_id")
        if not session_id:
            raise ConfigurationError(
                f"create_session returned no session_id: {payload!r}"
            )
        self._session_id = str(session_id)

        for level, key in (("warning", "warning_message"), ("info", "info_message")):
            message = payload.get(key)
            if message:
                getattr(log, level)("create_session: %s", message)

        # The session is the thing the caller wants to look at in the browser,
        # so hand them the link instead of making them assemble it from an id.
        # Terminal only: a billing/console URL is not a training report.
        emit(f"Session created: {self._session_id}")
        emit(f"Web console: {web_session_url(self._config.web_url, self._session_id)}")

        # Terminal already shows the two lines above, so report the event
        # without echoing it a third time.
        session_details: dict[str, Any] = {
            "session_id": self._session_id,
            "sdk_version": SDK_VERSION,
        }
        if self._client_id:
            session_details["client_id"] = self._client_id
        if self._name:
            session_details["name"] = self._name
        if self._pending_tags:
            session_details["tags"] = list(self._pending_tags)
        self._reporter.event(
            "session.created",
            message=f"session created: {self._session_id}",
            data=session_details,
        )

        self._heartbeat = Heartbeat(
            self._send_heartbeat,
            interval=self._heartbeat_seconds,
            # 410 means the server reclaimed the session. Retrying a beat for a
            # resource that is gone only adds noise; the contract says stop.
            stop_on=(GoneError,),
            on_failure=self._on_heartbeat_failure,
        )
        self._heartbeat.start()
        log.debug("opened session %s", self._session_id)

    def _send_heartbeat(self) -> None:
        session_id = self._session_id
        if session_id is None:
            return
        self._post_json(
            P.PATH_HEARTBEAT.format(session_id=session_id),
            {"session_id": session_id},
            # A heartbeat that outlives its own interval is worthless.
            timeout=min(self._heartbeat_seconds, 10.0),
            max_retries=2,
            pool="heartbeat",
            base_url=self._config.session_base_url,
        )

    def next_model_seq(self) -> int:
        """Allocate the next model sequence number within this session."""
        with self._lock:
            seq = self._model_seq
            self._model_seq += 1
            return seq

    def next_sampling_seq(self) -> int:
        with self._lock:
            seq = self._sampling_seq
            self._sampling_seq += 1
            return seq

    # -- trainer --------------------------------------------------------------
    def _full_trainer_request(
        self, base_model: str, user_metadata: dict[str, Any] | None
    ) -> dict[str, Any]:
        if not isinstance(base_model, str) or not base_model.strip():
            raise ConfigurationError("create_full_trainer requires a non-empty base_model")
        body: dict[str, Any] = {
            "session_id": self.require_session(),
            "model_seq_id": self.next_model_seq(),
            "base_model": base_model,
            "training_mode": "full",
            "type": "create_model",
        }
        if user_metadata:
            body["user_metadata"] = dict(user_metadata)
        return body

    def create_full_trainer(
        self, base_model: str, *, user_metadata: dict[str, Any] | None = None
    ) -> Any:
        """Train all parameters of a served model with full training enabled.

        Use ``cross_entropy`` for language model SFT or ``jev_cross_entropy``
        for Jev. Save with ``save_state`` and resume in a new session with
        ``create_training_client_from_state_with_optimizer(path)``.
        """
        return self._create_trainer(
            P.PATH_CREATE_MODEL, self._full_trainer_request(base_model, user_metadata)
        )

    def create_lora_trainer(
        self,
        base_model: str,
        rank: int = 32,
        seed: int | None = None,
        train_mlp: bool = True,
        train_attn: bool = True,
        train_unembed: bool = False,
        user_metadata: dict[str, Any] | None = None,
        optimizer: Any | None = None,
    ) -> Any:
        """Create a LoRA training client.

        The parameter order matches upstream, so ported positional calls land
        on the right fields. ``train_unembed`` defaults to ``False``, unlike
        the stock SDK's ``True``: training the LM head yields weights that fail
        to deploy, so the safe value is the default here.

        ``optimizer`` accepts the AdamW configuration only; a non-Adam family
        cannot be expressed on this wire and is rejected locally.

        Returns:
            A :class:`~mind_recursive.trainer.LoraTrainer`.
        """
        if optimizer is not None:
            opt_type = (
                optimizer.get("type")
                if isinstance(optimizer, Mapping)
                else getattr(optimizer, "type", None)
            )
            if opt_type not in (None, "adamw"):
                raise ConfigurationError(
                    f"only the AdamW optimizer is supported, got {opt_type!r}"
                )

        lora = LoraConfig(
            rank=rank,
            seed=seed,
            train_unembed=train_unembed,
            train_mlp=train_mlp,
            train_attn=train_attn,
        )
        session_id = self.require_session()
        model_seq = self.next_model_seq()
        body: dict[str, Any] = {
            "session_id": session_id,
            "model_seq_id": model_seq,
            "base_model": base_model,
            "lora_config": lora.to_wire(),
            "optimizer_config": {"type": "adamw"},
            "type": "create_model",
        }
        if user_metadata:
            body["user_metadata"] = user_metadata

        return self._create_trainer(P.PATH_CREATE_MODEL, body, lora)

    def create_lora_trainer_from_state(
        self,
        path: str,
        *,
        base_model: str | None = None,
        rank: int | None = None,
        train_mlp: bool | None = None,
        train_attn: bool | None = None,
        load_optimizer: bool | None = None,
        user_metadata: dict[str, Any] | None = None,
    ) -> Any:
        """Create a LoRA training client from a saved training state.

        Use create_trainer_from_state. This method will be removed in 0.4.0.

        One submission does what ``create_lora_trainer`` + ``load_weights``
        does in two: the server creates the model and loads the checkpoint
        together, so a freshly initialized adapter is never produced only to
        be overwritten.

        Args:
            path: a training-state checkpoint path returned by
                ``save_state`` (``mint://.../checkpoints/...``).
                Weights-only sampler exports (``adapters/...``) are not
                training states; the server rejects them.
            base_model: optional target model. Omit to inherit the checkpoint base.
            rank / train_mlp / train_attn: leave ``None`` to use what the
                checkpoint was saved with. Only the values you pass are sent;
                the rest are the server's to resolve.
            load_optimizer: leave ``None`` to follow the checkpoint (restore
                the optimizer state when it has one). ``False`` forces a
                weights-only resume; ``True`` on a weights-only checkpoint is
                rejected by the server.
            user_metadata: free-form labels recorded on the resource.

        Returns:
            A :class:`~mind_recursive.LoraTrainer`. ``trainer.lora_config`` is
            ``None`` unless ``rank``, ``train_mlp`` and ``train_attn`` were all
            passed: the effective structure lives on the server and this
            release has no read-back for it. ``get_info()`` is not that
            read-back either -- it echoes the LoRA fields this call actually
            sent, so a resume that omits ``rank`` reports
            ``is_lora=False, lora_rank=None`` however the checkpoint was
            saved. The server still trains with the checkpoint's own
            structure; only the report is blank. Pass ``rank`` explicitly if
            you need either field to be meaningful.
        """
        _warn_checkpoint_api_change("create_lora_trainer_from_state")
        return self.create_trainer_from_state(
            path, base_model=base_model, user_metadata=user_metadata,
            load_optimizer=load_optimizer,
            lora_config={"rank": rank, "train_mlp": train_mlp, "train_attn": train_attn},
        )

    def _trainer_handle(
        self,
        model_id: str,
        body: dict[str, Any],
        config: LoraConfig | None,
        info: ModelInfo | None,
        *,
        lora_only: bool = False,
    ) -> Any:
        from .trainer import LoraTrainer

        if info is not None:
            # The development gateway only returns the nested model name.
            model_name = info.model_name or (info.model_data or {}).get("model_name")
            if not isinstance(model_name, str) or not model_name.strip():
                raise ConfigurationError("get_info returned no base model for the restored trainer")
            body["base_model"] = model_name
            if not lora_only and info.is_lora is not None:
                body["training_mode"] = "lora" if info.is_lora else "full"
        return LoraTrainer(
            service=self,
            model_id=model_id,
            base_model=body["base_model"],
            lora_config=config,
            full_training=body.get("training_mode") == "full",
        )

    def create_sampler(
        self,
        model_path: str | None = None,
        *,
        base_model: str | None = None,
        model_id: str | None = None,
        kind: SamplerKind = "snapshot",
        record_stability_info: bool = False,
        deploy_base_model: str | None = None,
        training_model_id: str | None = None,
    ) -> Any:
        """Create a token-level sampling client.

        Args:
            base_model: sample the base model, or specify the target catalog
                base model when deploying ``model_path`` (optional when
                ``model_path`` is given; the server resolves the base model
                from checkpoint metadata when omitted).
            model_path: a ``mint://`` path to sample trained weights.
            model_id: a live training model to sample from, required by
                ``kind="inflight"`` and ignored otherwise.
            kind: ``"snapshot"`` samples fixed weights -- a saved path or a base
                model -- and is what evaluation wants. ``"inflight"`` samples
                the training model's *current* weights, which move as training
                steps, so an on-policy loop does not have to save a checkpoint
                per step.
            record_stability_info: record per-sequence stability information
                for every sample from this client, referenced from training
                requests by ``sequence_id`` (``stable_reinforce``). The
                per-call parameter on :meth:`mind_recursive.Sampler.sample` sets it
                for one request instead.
            deploy_base_model: deprecated; removed in 0.4.0. Omit to let the
                server infer the base model from ``model_path`` metadata, or
                pass ``base_model`` explicitly.
            training_model_id: deprecated; removed in 0.4.0. Temporary
                deployment cleanup is handled automatically by the platform.

        Returns:
            A :class:`~mind_recursive.sampler.Sampler`.
        """
        from .sampler import Sampler

        if kind not in P.SAMPLER_KINDS:
            raise ValueError(f"kind must be one of {P.SAMPLER_KINDS}")
        if kind == "inflight":
            if not model_id:
                raise ValueError(
                    "kind='inflight' samples a live training model, so it needs "
                    "model_id -- use LoraTrainer.create_sampler() to pass it"
                )
            if base_model or model_path:
                raise ValueError(
                    "kind='inflight' takes its weights from model_id; "
                    "base_model and model_path describe fixed weights"
                )
        elif not base_model and not model_path:
            raise ValueError("pass base_model or model_path")

        session_id = self.require_session()
        body: dict[str, Any] = {
            "session_id": session_id,
            "sampling_session_seq_id": self.next_sampling_seq(),
            "type": "create_sampling_session",
        }
        if kind != "snapshot":
            body["kind"] = kind
        if model_id:
            body["model_id"] = model_id
        if record_stability_info:
            body["record_stability_info"] = True
        if base_model:
            body["base_model"] = base_model
        if model_path:
            body["model_path"] = model_path

        # The platform service provisions a deployment for both base and
        # trained weights. Its future returns the sampler and the Fleet model
        # needed by native generation. Older services only return the sampler.
        if model_path or kind == "inflight":
            # Deploying trained weights needs the base they were trained from.
            if deploy_base_model and "base_model" not in body:
                body["base_model"] = deploy_base_model
            if training_model_id:
                body["training_model_id"] = training_model_id
        request_id = self._submit_on(
            P.PATH_SERVICE_CREATE_SAMPLING_SESSION,
            body,
            base_url=self._config.service_sample_base_url,
        )
        sampling_session_id, fleet_model_id, server_base_model = APIFuture(
            request_id,
            self.resolver(
                base_url=self._config.service_base_url,
                operation="create_sampling_session",
            ),
            P.parse_sampler_binding,
        ).result()
        resolved_base_model = server_base_model or base_model or deploy_base_model
        # Only a resolved sampler is reported, so a deployment that never came
        # up leaves no "created" claim behind it.
        event_type, summary, sampler_details = _sampler_lifecycle(
            sampling_session_id,
            kind=kind,
            base_model=resolved_base_model,
            model_path=model_path,
            model_id=model_id,
        )
        self._reporter.lifecycle(event_type, summary, data=sampler_details)
        return Sampler(
            service=self,
            sampling_session_id=sampling_session_id,
            fleet_model_id=fleet_model_id,
            base_model=resolved_base_model,
            model_path=model_path,
            kind=kind,
            record_stability_info=record_stability_info,
        )

    #: Deprecated on native clients; use create_lora_trainer before 0.4.0.
    #: Still available on mind_recursive.tinker.ServiceClient.
    create_lora_training_client = create_lora_trainer

    def create_sampling_client(
        self,
        model_path: str | None = None,
        base_model: str | None = None,
        retry_config: object | None = None,
        record_stability_info: bool = False,
        *,
        model_id: str | None = None,
        kind: SamplerKind = "snapshot",
    ) -> Any:
        """Deprecated on native clients; use create_sampler before 0.4.0.

        The first four parameters are positional, matching upstream.
        ``retry_config`` is rejected rather than ignored: retry policy lives on
        this client's ``max_retries`` argument, and silently dropping it would
        change failure behaviour.
        """
        if retry_config is not None:
            raise TypeError(
                "retry_config is not supported; set max_retries on ServiceClient"
            )
        return self.create_sampler(
            model_path=model_path,
            base_model=base_model,
            model_id=model_id,
            kind=kind,
            record_stability_info=record_stability_info,
        )

    # -- async creation -------------------------------------------------------
    async def create_full_trainer_async(
        self, base_model: str, *, user_metadata: dict[str, Any] | None = None
    ) -> Any:
        """Async twin of :meth:`create_full_trainer`."""
        return await self._create_trainer_async(
            P.PATH_CREATE_MODEL, self._full_trainer_request(base_model, user_metadata)
        )

    async def create_lora_trainer_async(
        self,
        base_model: str,
        rank: int = 32,
        seed: int | None = None,
        train_mlp: bool = True,
        train_attn: bool = True,
        train_unembed: bool = False,
        user_metadata: dict[str, Any] | None = None,
        optimizer: Any | None = None,
    ) -> Any:
        """Async twin of :meth:`create_lora_trainer`."""
        if optimizer is not None:
            opt_type = (
                optimizer.get("type")
                if isinstance(optimizer, Mapping)
                else getattr(optimizer, "type", None)
            )
            if opt_type not in (None, "adamw"):
                raise ConfigurationError(
                    f"only the AdamW optimizer is supported, got {opt_type!r}"
                )

        lora = LoraConfig(
            rank=rank,
            seed=seed,
            train_unembed=train_unembed,
            train_mlp=train_mlp,
            train_attn=train_attn,
        )
        body: dict[str, Any] = {
            "session_id": self.require_session(),
            "model_seq_id": self.next_model_seq(),
            "base_model": base_model,
            "lora_config": lora.to_wire(),
            "optimizer_config": {"type": "adamw"},
            "type": "create_model",
        }
        if user_metadata:
            body["user_metadata"] = user_metadata
        return await self._create_trainer_async(P.PATH_CREATE_MODEL, body, lora)

    #: Deprecated on native clients; use create_lora_trainer_async before 0.4.0.
    create_lora_training_client_async = create_lora_trainer_async

    async def create_trainer_from_state_async(
        self,
        path: str,
        *,
        base_model: str | None = None,
        load_optimizer: bool | None = False,
        lora_config: Mapping[str, Any] | LoraConfig | None = None,
        user_metadata: dict[str, Any] | None = None,
        weights_access_token: str | None = None,
        optimizer: Any | None = None,
    ) -> Any:
        """Async counterpart of create_trainer_from_state."""
        body, config = self._checkpoint_request(
            path, base_model, user_metadata, weights_access_token, optimizer,
            load_optimizer=load_optimizer, lora_config=lora_config,
        )
        return await self._create_trainer_async(
            P.PATH_CREATE_MODEL_FROM_STATE, body, config, lora_only=lora_config is not None
        )

    async def create_lora_trainer_from_state_async(
        self,
        path: str,
        *,
        base_model: str | None = None,
        rank: int | None = None,
        train_mlp: bool | None = None,
        train_attn: bool | None = None,
        load_optimizer: bool | None = None,
        user_metadata: dict[str, Any] | None = None,
    ) -> Any:
        """Async twin of :meth:`create_lora_trainer_from_state`.

        Use create_trainer_from_state. This method will be removed in 0.4.0.
        """
        _warn_checkpoint_api_change("create_lora_trainer_from_state_async")
        return await self.create_trainer_from_state_async(
            path, base_model=base_model, user_metadata=user_metadata,
            load_optimizer=load_optimizer,
            lora_config={"rank": rank, "train_mlp": train_mlp, "train_attn": train_attn},
        )

    async def create_training_client_from_state_async(
        self,
        path: str,
        base_model: str | None = None,
        user_metadata: dict[str, str] | None = None,
        weights_access_token: str | None = None,
        optimizer: Any | None = None,
    ) -> Any:
        """Async twin of :meth:`create_training_client_from_state`.

        Use create_trainer_from_state. This method will be removed in 0.4.0.
        """
        _warn_checkpoint_api_change("create_training_client_from_state_async")
        return await self.create_trainer_from_state_async(
            path, base_model=base_model, user_metadata=user_metadata,
            weights_access_token=weights_access_token, optimizer=optimizer,
        )

    async def create_training_client_from_state_with_optimizer_async(
        self,
        path: str,
        base_model: str | None = None,
        user_metadata: dict[str, str] | None = None,
        weights_access_token: str | None = None,
    ) -> Any:
        """Async twin of :meth:`create_training_client_from_state_with_optimizer`.

        Use create_trainer_from_state. This method will be removed in 0.4.0.
        """
        _warn_checkpoint_api_change("create_training_client_from_state_with_optimizer_async")
        return await self.create_trainer_from_state_async(
            path, base_model=base_model, user_metadata=user_metadata,
            weights_access_token=weights_access_token, load_optimizer=True,
        )

    async def create_sampler_async(
        self,
        model_path: str | None = None,
        *,
        base_model: str | None = None,
        model_id: str | None = None,
        kind: SamplerKind = "snapshot",
        record_stability_info: bool = False,
        deploy_base_model: str | None = None,
        training_model_id: str | None = None,
    ) -> Any:
        """Async twin of :meth:`create_sampler`.

        ``deploy_base_model`` and ``training_model_id`` are deprecated and
        removed in 0.4.0.
        """
        from .sampler import Sampler

        if kind not in P.SAMPLER_KINDS:
            raise ValueError(f"kind must be one of {P.SAMPLER_KINDS}")
        if kind == "inflight":
            if not model_id:
                raise ValueError(
                    "kind='inflight' samples a live training model, so it needs "
                    "model_id -- use LoraTrainer.create_sampler() to pass it"
                )
            if base_model or model_path:
                raise ValueError(
                    "kind='inflight' takes its weights from model_id; "
                    "base_model and model_path describe fixed weights"
                )
        elif not base_model and not model_path:
            raise ValueError("pass base_model or model_path")

        body: dict[str, Any] = {
            "session_id": self.require_session(),
            "sampling_session_seq_id": self.next_sampling_seq(),
            "type": "create_sampling_session",
        }
        if kind != "snapshot":
            body["kind"] = kind
        if model_id:
            body["model_id"] = model_id
        if record_stability_info:
            body["record_stability_info"] = True
        if base_model:
            body["base_model"] = base_model
        if model_path:
            body["model_path"] = model_path
        if model_path or kind == "inflight":
            if deploy_base_model and "base_model" not in body:
                body["base_model"] = deploy_base_model
            if training_model_id:
                body["training_model_id"] = training_model_id
        request_id = await self._asubmit_on(
            P.PATH_SERVICE_CREATE_SAMPLING_SESSION,
            body,
            base_url=self._config.service_sample_base_url,
        )
        sampling_session_id, fleet_model_id, server_base_model = await self.async_resolver(
            base_url=self._config.service_base_url,
            operation="create_sampling_session",
        ).resolve(request_id, timeout=None, parse=P.parse_sampler_binding)
        resolved_base_model = server_base_model or base_model or deploy_base_model
        await self._report_lifecycle_async(
            _sampler_lifecycle(
                sampling_session_id,
                kind=kind,
                base_model=resolved_base_model,
                model_path=model_path,
                model_id=model_id,
            )
        )
        return Sampler(
            service=self,
            sampling_session_id=sampling_session_id,
            fleet_model_id=fleet_model_id,
            base_model=resolved_base_model,
            model_path=model_path,
            kind=kind,
            record_stability_info=record_stability_info,
        )

    async def create_sampling_client_async(
        self,
        model_path: str | None = None,
        base_model: str | None = None,
        retry_config: object | None = None,
        record_stability_info: bool = False,
        *,
        model_id: str | None = None,
        kind: SamplerKind = "snapshot",
    ) -> Any:
        """Deprecated on native clients; use create_sampler_async before 0.4.0."""
        if retry_config is not None:
            raise TypeError(
                "retry_config is not supported; set max_retries on ServiceClient"
            )
        return await self.create_sampler_async(
            model_path=model_path,
            base_model=base_model,
            model_id=model_id,
            kind=kind,
            record_stability_info=record_stability_info,
        )

    # -- reporting ------------------------------------------------------------
    # -- reporting ------------------------------------------------------------
    # One reporter per client, and it lives here: a session has exactly one
    # writer, and every metric, log and artifact belongs to the client that
    # owns the session. The five methods POST through the client's own
    # transport (:mod:`mind_recursive.reporter`), are best-effort, and never raise --
    # reporting must not break training.

    def log(
        self,
        message: str,
        *,
        level: str = "info",
        step: int | None = None,
    ) -> None:
        """Record one runtime log line. Sugar over :meth:`event` with ``type="log"``.

        **Use this instead of ``print`` once a session exists.** It writes the
        web console *and* the terminal (via ``logging``, to stderr), so the two
        never disagree; a ``print`` beside it only duplicates the terminal half
        and leaves the console blank. Same for :meth:`metric` (numbers) and
        :meth:`artifact` (paths you produced). ``print`` is still right before
        there is a session -- a ``UserClient`` connectivity check -- and for
        dumping raw sampled tokens.

        Args:
            message: human-readable text.
            level: ``debug`` | ``info`` | ``warning`` | ``error``.
            step: optional step number, to line the log up with metrics.
        """
        self._reporter.log(message, level=level, step=step)

    def event(
        self,
        type: str,  # noqa: A002 - the contract field is named "type"
        *,
        level: str = "info",
        code: str | None = None,
        message: str | None = None,
        data: dict[str, Any] | None = None,
        step: int | None = None,
    ) -> None:
        """Record a structured timeline event.

        ``log`` is a special case: ``log(text)`` is ``event("log", message=text)``.

        Args:
            type: dotted open-set name, e.g. ``upstream.retrying``. Upstream
                requires ``^[a-z0-9_.]+$``, at most 128 bytes.
            level: ``debug`` | ``info`` | ``warning`` | ``error``.
            code: machine-readable reason code, e.g. ``429``.
            message: human-readable text.
            data: structured extras (must be a JSON object, not a list).
            step: optional step number, to line the event up with metrics.
        """
        self._reporter.event(
            type, level=level, code=code, message=message, data=data, step=step
        )

    def metric(
        self,
        metrics: dict[str, Any],
        *,
        step: int,
        stage: str | None = None,
        total: int | None = None,
        timings: dict[str, float] | None = None,
        counters: dict[str, int] | None = None,
    ) -> None:
        """Record one step's metrics. Values follow the server's metric types.

        This is the numeric counterpart to :meth:`log`: use it rather than
        printing a loss, and the value reaches both the web console and the
        terminal. See :meth:`log` on when ``print`` is still appropriate.

        Args:
            metrics: this step's values. ``None`` values are dropped rather
                than sent, since a null would occupy a key without locking it.
            step: the step number. Points are upserted by step.
            stage: optional label such as ``training`` or ``evaling``.
            total: revised total step count, for progress display.
            timings: named durations for this step, emitted as
                ``sys.step_seconds``.
            counters: named counters for this step, emitted as ``sys.<name>``.
        """
        self._reporter.metric(
            metrics, step=step, stage=stage, total=total,
            timings=timings, counters=counters,
        )

    def artifact(
        self,
        uri: str,
        *,
        type: str,  # noqa: A002 - the contract field is named "type"
        name: str | None = None,
        version: str | None = None,
        description: str | None = None,
        metadata: dict[str, Any] | None = None,
        training_model_id: str | None = None,
        base_model: str | None = None,
        ttl_seconds: int | None = None,
    ) -> None:
        """Record a produced artefact by reference. Append-only.

        Only the pointer is kept; the bytes are never fetched. ``uri`` must
        carry a scheme -- ``mint://``, ``oss://``, ``hf://``, ``https://``.

        Use this rather than printing a path you just produced, so the console
        records it too. ``save_weights_only`` and ``save_state`` already
        register their own result, so there is no need to re-register those.

        ``training_model_id`` and ``base_model`` name the trainer that produced
        the artefact. Pass both for a ``checkpoint`` or ``sampler_weights`` you
        register yourself: the console offers resume and deploy only for
        artefacts that carry them. Trainer saves fill them in.

        ``ttl_seconds`` is the lifetime given to MinT when the weights were
        saved; the console shows the expiry and stops offering resume and
        deploy once it passes. Trainer saves fill it in.
        """
        self._reporter.artifact(
            uri, type=type, name=name, version=version,
            description=description, metadata=metadata,
            training_model_id=training_model_id, base_model=base_model,
            ttl_seconds=ttl_seconds,
        )

    def summary(self, mapping: dict[str, Any] | None = None, /, **kwargs: Any) -> None:
        """Record terminal scalars. Merged by key, last write wins.

        ``sc.summary(final_loss=0.4)`` and ``sc.summary({"final_loss": 0.4})``
        are equivalent and may be mixed.
        """
        self._reporter.summary(mapping, **kwargs)

    # -- plumbing used by the client classes ----------------------------------
    def _poll_headers(self) -> dict[str, str]:
        headers = self._headers()
        if _zstd_available():
            headers["Accept-Encoding"] = "zstd"
        return headers

    def resolver(
        self,
        *,
        base_url: str | None = None,
        accept: str = JSON_CONTENT_TYPE,
        operation: str | None = None,
    ) -> FutureResolver:
        """A resolver bound to one plane's ``retrieve_future``.

        Training calls default to the train plane. A sampling call passes the
        sample base so its future is polled on the plane that produced it; the
        wire path is the same, the base is the distinction. Binary result
        operations pass ``accept=PROTO_CONTENT_TYPE``; control operations keep
        the JSON default.
        """
        base = base_url or self._config.train_base_url
        if base == self._config.sample_base_url:
            path = P.PATH_SAMPLE_RETRIEVE_FUTURE
        elif base == self._config.service_base_url:
            path = P.PATH_SERVICE_RETRIEVE_FUTURE
        else:
            path = P.PATH_RETRIEVE_FUTURE
        return FutureResolver(
            lambda request_id: self._poll_future(
                request_id, base_url=base, path=path, accept=accept
            ),
            operation=operation,
        )

    def _poll_future(
        self,
        request_id: str,
        *,
        base_url: str,
        path: str,
        accept: str = JSON_CONTENT_TYPE,
    ) -> httpx.Response:
        """One ``retrieve_future`` round trip.

        ``accept`` matches the operation's wire payload format so binary
        results negotiate ``application/x-protobuf`` directly. Pending (408)
        and failure envelopes still arrive with ``Content-Type:
        application/json`` and are dispatched by the response header. Request
        the full payload: a metadata-only size envelope contains no result for
        the future's parser.
        """
        return self._transport.request(
            "POST",
            path,
            base_url=base_url,
            pool="train",
            json_body={"request_id": request_id, "allow_metadata_only": False},
            accept=accept,
            extra_headers=self._poll_headers(),
            # 408 is this endpoint's normal "still pending" signal, not a
            # retryable failure; the resolver consumes the try_again body.
            allow_statuses=frozenset({408}),
        )

    def _schedule_sampling(
        self, run: Callable[..., Coroutine[Any, Any, Any]], *args: Any
    ) -> Future[Any]:
        with self._lock:
            self.require_session()
            if self._sampling_loop is None:
                self._sampling_loop = _SamplingLoop(self._config, self._on_retry)
            return asyncio.run_coroutine_threadsafe(run(*args), self._sampling_loop.loop)

    # -- async transport -------------------------------------------------------
    @property
    def async_transport(self) -> AsyncTransport:
        """The lazy async twin of :attr:`transport`.

        Created on first async call inside the running event loop; the session
        itself and its background heartbeat thread stay on the sync transport so
        synchronous work on the event loop thread cannot starve session keep-alive.
        """
        if self._closed:
            raise SessionClosedError("this ServiceClient has been closed")
        sampling = self._sampling_loop
        if sampling is not None and threading.current_thread() is sampling.thread:
            return sampling.transport
        try:
            loop: asyncio.AbstractEventLoop | None = asyncio.get_running_loop()
        except RuntimeError:
            loop = None
        with self._async_lock:
            stale_loop = (
                self._async_loop is not None
                and (
                    self._async_loop.is_closed()
                    or (loop is not None and loop is not self._async_loop)
                )
            )
            if self._async_transport is None or stale_loop:
                transport = AsyncTransport(self._config)
                transport.on_retry = self._on_retry
                self._async_transport = transport
                self._async_loop = loop
            elif self._async_loop is None and loop is not None:
                self._async_loop = loop
            return self._async_transport

    def async_resolver(
        self,
        *,
        base_url: str | None = None,
        accept: str = JSON_CONTENT_TYPE,
        operation: str | None = None,
    ) -> AsyncFutureResolver:
        """Async twin of :meth:`resolver`."""
        base = base_url or self._config.train_base_url
        if base == self._config.sample_base_url:
            path = P.PATH_SAMPLE_RETRIEVE_FUTURE
        elif base == self._config.service_base_url:
            path = P.PATH_SERVICE_RETRIEVE_FUTURE
        else:
            path = P.PATH_RETRIEVE_FUTURE
        return AsyncFutureResolver(
            lambda request_id: self._apoll_future(
                request_id, base_url=base, path=path, accept=accept
            ),
            operation=operation,
        )

    async def _apoll_future(
        self,
        request_id: str,
        *,
        base_url: str,
        path: str,
        accept: str = JSON_CONTENT_TYPE,
    ) -> httpx.Response:
        return await self.async_transport.request(
            "POST",
            path,
            base_url=base_url,
            pool="train",
            json_body={"request_id": request_id, "allow_metadata_only": False},
            accept=accept,
            extra_headers=self._poll_headers(),
            allow_statuses=frozenset({408}),
        )

    async def _apost_json(
        self,
        path: str,
        body: dict[str, Any],
        *,
        timeout: float | None = None,
        max_retries: int | None = None,
        pool: str = "control",
        extra_headers: Mapping[str, str] | None = None,
        base_url: str | None = None,
    ) -> dict[str, Any]:
        response = await self.async_transport.request(
            "POST",
            path,
            base_url=base_url or self._config.train_base_url,
            pool=pool,
            json_body=body,
            accept=JSON_CONTENT_TYPE,
            extra_headers=self._headers(extra_headers),
            timeout=timeout,
            max_retries=max_retries,
        )
        return _json_object(response)

    async def _asubmit_on(
        self, path: str, body: dict[str, Any], *, base_url: str | None = None
    ) -> str:
        payload = await self._apost_json(path, body, base_url=base_url)
        request_id = payload.get("request_id")
        if not request_id:
            raise ConfigurationError(f"{path} returned no request_id: {payload!r}")
        return str(request_id)

    async def _asubmit(self, path: str, body: dict[str, Any]) -> str:
        return await self._asubmit_on(path, body)

    async def post_proto_async(
        self,
        path: str,
        body: bytes,
        *,
        content_encoding: str | None = None,
        extra_headers: Mapping[str, str] | None = None,
    ) -> dict[str, Any]:
        """Async twin of :meth:`post_proto`."""
        headers = self._headers(extra_headers)
        if content_encoding:
            headers["Content-Encoding"] = content_encoding
        response = await self.async_transport.request(
            "POST",
            path,
            base_url=self._config.train_base_url,
            pool="train",
            content=body,
            content_type=P.PROTO_CONTENT_TYPE,
            accept=JSON_CONTENT_TYPE,
            extra_headers=headers,
        )
        return _json_object(response)

    async def get_server_capabilities_async(self) -> ServerCapabilities:
        """Async capabilities query; the sync equivalent lives on UserClient."""
        response = await self.async_transport.request(
            "GET",
            P.PATH_CAPABILITIES,
            base_url=self._config.service_base_url,
            extra_headers=self._headers(),
            accept=JSON_CONTENT_TYPE,
        )
        payload = _json_object(response)
        return ServerCapabilities.from_wire(payload)

    async def close_async(
        self,
        status: str | None = None,
        detail: str | None = None,
    ) -> None:
        """Async cleanup: finish the session and close both transports.

        Mirrors :meth:`close` -- same ordering, same closing note. The note is
        reported on a worker thread so it does not block the event loop.
        """
        closing_session = self._claim_closing_report()
        if closing_session is not None:
            await self._report_lifecycle_async(
                _closing_lifecycle(closing_session, status, detail)
            )
        with self._lock:
            if self._closed:
                return
            self._closed = True
            heartbeat, self._heartbeat = self._heartbeat, None
            session_id, self._session_id = self._session_id, None
        if self._sampling_loop is not None:
            await asyncio.to_thread(self._sampling_loop.close)
        running_loop = asyncio.get_running_loop()
        with self._async_lock:
            async_transport, self._async_transport = self._async_transport, None
            async_loop, self._async_loop = self._async_loop, None
        if heartbeat is not None:
            await asyncio.to_thread(heartbeat.stop)
        await asyncio.to_thread(self._reporter.close)
        reusable = async_transport is not None and (
            async_loop is None or (not async_loop.is_closed() and async_loop is running_loop)
        )
        transport = async_transport if reusable else AsyncTransport(self._config)
        assert transport is not None
        if session_id is not None:
            try:
                await transport.request(
                    "POST",
                    P.PATH_FINISH_SESSION.format(session_id=session_id),
                    base_url=self._config.session_base_url,
                    pool="control",
                    json_body={},
                    accept=JSON_CONTENT_TYPE,
                    extra_headers=self._headers(),
                    max_retries=0,
                )
            except Exception as exc:  # noqa: BLE001 - best effort, like close()
                log.debug("finishing session %s failed: %s", session_id, exc)
        await transport.aclose()
        if async_transport is not None and not reusable:
            try:
                await async_transport.aclose()
            except RuntimeError:
                pass
        await asyncio.to_thread(self._transport.close)

    aclose = close_async

    def _on_retry(
        self,
        *,
        method: str,
        path: str,
        attempt: int,
        max_attempts: int,
        reason: str,
        delay: float,
    ) -> None:
        """Report a request that is about to be retried.

        Skipped for report-plane requests (reporting about reporting would
        recurse) and while no session exists (there is nothing to address).
        Terminal echo is left out on purpose: a flaky relay would otherwise
        print on every retry; the Web timeline keeps the history.
        """
        if self._session_id is None or self._closed:
            return
        if "/report/" in path:
            return
        self._reporter.event(
            "upstream.retrying",
            level="warning",
            message=(
                f"retrying {method} {path} after {reason} "
                f"(attempt {attempt}/{max_attempts}, {delay:.2f}s)"
            ),
            data={
                "method": method,
                "path": path,
                "attempt": attempt,
                "max_attempts": max_attempts,
                "reason": reason,
                "delay_seconds": round(delay, 3),
            },
        )

    def _on_heartbeat_failure(
        self, exc: BaseException, consecutive: int, terminal: bool
    ) -> None:
        """Report a failed heartbeat. ``terminal`` means the session is gone."""
        if self._session_id is None or self._closed:
            return
        self._reporter.event(
            "heartbeat.failed",
            level="error" if terminal else "warning",
            message=(
                f"session heartbeat stopped: {exc}"
                if terminal
                else f"session heartbeat failed ({consecutive} consecutive): {exc}"
            ),
            data={
                "consecutive_failures": consecutive,
                "terminal": terminal,
                "error": type(exc).__name__,
            },
        )

    async def _report_event_async(
        self, event: tuple[str, str, dict[str, Any]]
    ) -> None:
        """Report a structured event from an async path, off the event loop."""
        event_type, message, details = event
        try:
            await asyncio.to_thread(
                self._reporter.event, event_type, message=message, data=details
            )
        except Exception as exc:  # noqa: BLE001 - reporting must not break training
            log.warning("event report failed (ignored): %s", exc)

    def _claim_closing_report(self) -> str | None:
        """Take the one ``session.closing`` report this client will make.

        Runs before either close path clears the session, because the reporter
        addresses the session by id. The flag is flipped under the lock, so
        concurrent closes cannot both report.
        """
        with self._lock:
            if self._closed or self._closing_reported:
                return None
            session_id = self._session_id
            if session_id is None:
                return None
            self._closing_reported = True
            return session_id

    async def _report_lifecycle_async(
        self, event: tuple[str, str, dict[str, Any]]
    ) -> None:
        """Report one lifecycle fact without blocking the event loop.

        Reporting is a synchronous HTTP call, so the ``*_async`` twins push it
        to a worker thread -- the same treatment ``_save_async`` gives artifact
        reports. Failures are swallowed: reporting must not break training.
        """
        event_type, summary, details = event
        try:
            await asyncio.to_thread(
                self._reporter.lifecycle, event_type, summary, data=details
            )
        except Exception as exc:  # noqa: BLE001 - reporting must not break training
            log.warning("lifecycle report failed (ignored): %s", exc)

    def _create_trainer(
        self, path: str, body: dict[str, Any], config: LoraConfig | None = None, *, lora_only: bool = False
    ) -> Any:
        """Create a training model through the service plane.

        The platform service records the trainer under the session (so it can
        release it when the session ends) and forwards the create to the
        training engine. Its future is polled on the service base, and
        resolves to the Training Model ID that every ``/train`` step carries.
        """
        request_id = self._submit_on(
            path, body, base_url=self._config.service_train_base_url
        )
        model_id = self.resolver(
            base_url=self._config.service_base_url,
            operation=path.lstrip("/"),
        ).resolve(
            request_id, timeout=None, parse=P.parse_model_id
        )
        info = None
        if path == P.PATH_CREATE_MODEL_FROM_STATE and (not lora_only or "base_model" not in body):
            info = ModelInfo.from_wire(
                self._post_json(P.PATH_GET_INFO, {"type": "get_info", "model_id": model_id})
            )
        trainer = self._trainer_handle(model_id, body, config, info, lora_only=lora_only)
        event_type, summary, details = _trainer_lifecycle(model_id, body)
        self._reporter.lifecycle(event_type, summary, data=details)
        return trainer

    async def _create_trainer_async(
        self, path: str, body: dict[str, Any], config: LoraConfig | None = None, *, lora_only: bool = False
    ) -> Any:
        request_id = await self._asubmit_on(
            path, body, base_url=self._config.service_train_base_url
        )
        model_id = await self.async_resolver(
            base_url=self._config.service_base_url,
            operation=path.lstrip("/"),
        ).resolve(request_id, timeout=None, parse=P.parse_model_id)
        info = None
        if path == P.PATH_CREATE_MODEL_FROM_STATE and (not lora_only or "base_model" not in body):
            info = ModelInfo.from_wire(
                await self._apost_json(P.PATH_GET_INFO, {"type": "get_info", "model_id": model_id})
            )
        trainer = self._trainer_handle(model_id, body, config, info, lora_only=lora_only)
        await self._report_lifecycle_async(_trainer_lifecycle(model_id, body))
        return trainer

    def _submit(self, path: str, body: dict[str, Any]) -> str:
        """Send a request that returns a bare ``request_id`` (train plane)."""
        return self._submit_on(path, body)

    def _submit_on(
        self, path: str, body: dict[str, Any], *, base_url: str | None = None
    ) -> str:
        """Send a request that returns a bare ``request_id`` on a given plane."""
        payload = self._post_json(path, body, base_url=base_url)
        request_id = payload.get("request_id")
        if not request_id:
            raise ConfigurationError(f"{path} returned no request_id: {payload!r}")
        return str(request_id)

    def _post_json(
        self,
        path: str,
        body: dict[str, Any],
        *,
        timeout: float | None = None,
        max_retries: int | None = None,
        pool: str = "control",
        extra_headers: Mapping[str, str] | None = None,
        base_url: str | None = None,
    ) -> dict[str, Any]:
        response = self._transport.request(
            "POST",
            path,
            base_url=base_url or self._config.train_base_url,
            pool=pool,
            json_body=body,
            accept=JSON_CONTENT_TYPE,
            extra_headers=self._headers(extra_headers),
            timeout=timeout,
            max_retries=max_retries,
        )
        return _json_object(response)

    def post_proto(
        self,
        path: str,
        body: bytes,
        *,
        content_encoding: str | None = None,
        extra_headers: Mapping[str, str] | None = None,
    ) -> dict[str, Any]:
        """Send a protobuf body on the training pool and read a JSON ack."""
        headers = self._headers(extra_headers)
        if content_encoding:
            headers["Content-Encoding"] = content_encoding
        response = self._transport.request(
            "POST",
            path,
            base_url=self._config.train_base_url,
            pool="train",
            content=body,
            content_type=P.PROTO_CONTENT_TYPE,
            accept=JSON_CONTENT_TYPE,
            extra_headers=headers,
        )
        return _json_object(response)

    @property
    def transport(self) -> Transport:
        return self._transport

    # -- lifecycle ------------------------------------------------------------
    def close(
        self,
        status: str | None = None,
        detail: str | None = None,
    ) -> Any:
        """Stop the heartbeat, finish the session, close connections.

        Ordering matters: the heartbeat stops *before* the session is finished,
        matching the constraint the existing reporter contract documents.
        Finishing is best-effort -- the server reclaims an idle session anyway,
        so a failure here must not mask whatever the caller was really doing.

        ``status`` and ``detail`` are accepted for Tinker call-shape
        compatibility (``close("success", detail=...)``). They are not sent to
        the finish endpoint, but they are recorded on the ``session.closing``
        lifecycle event. The return value is a completed future-shaped object,
        so ported code that calls ``close(...).result()`` also works.
        """
        # Before the id is cleared: reporting needs the session it belongs to,
        # and this is also the only place ``status``/``detail`` are kept --
        # the finish endpoint carries no fields, so a closing note would
        # otherwise be dropped on the floor.
        closing_session = self._claim_closing_report()
        if closing_session is not None:
            event_type, summary, closing = _closing_lifecycle(
                closing_session, status, detail
            )
            self._reporter.lifecycle(event_type, summary, data=closing)

        with self._lock:
            if self._closed:
                return _CompletedFuture()
            self._closed = True
            heartbeat, self._heartbeat = self._heartbeat, None
            session_id, self._session_id = self._session_id, None

        if self._sampling_loop is not None:
            self._sampling_loop.close()
        if heartbeat is not None:
            heartbeat.stop()
        self._reporter.close()
        if session_id is not None:
            try:
                self._post_json(
                    P.PATH_FINISH_SESSION.format(session_id=session_id),
                    {},
                    max_retries=0,
                    base_url=self._config.session_base_url,
                )
            except Exception as exc:  # noqa: BLE001
                log.debug("finishing session %s failed: %s", session_id, exc)
        with self._async_lock:
            self._async_transport = None
            self._async_loop = None
        self._transport.close()
        return _CompletedFuture()

    def __enter__(self) -> ServiceClient:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def __repr__(self) -> str:
        session = self._session_id or "no session"
        return f"<ServiceClient {self._config.origin} ({session})>"


class _CompletedFuture:
    """A completed future-shaped value for Tinker's ``close(...).result()``."""

    __slots__ = ()

    def result(self, timeout: float | None = None) -> None:
        return None

    def done(self) -> bool:
        return True


def _json_object(response: httpx.Response) -> dict[str, Any]:
    """Read a JSON object body, or ``{}`` for an empty one."""
    try:
        if not response.content:
            return {}
        payload = response.json()
        if not isinstance(payload, dict):
            raise ConfigurationError(
                f"expected a JSON object from {response.request.url}, got {type(payload).__name__}"
            )
        return payload
    except (ConfigurationError, ValueError) as error:
        annotate(error, response)
        raise
