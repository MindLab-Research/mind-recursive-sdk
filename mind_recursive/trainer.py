"""``LoraTrainer``: the training loop primitives.

The step is ``forward_backward`` then ``optim_step``, each returning a future.
Three details are not optional:

**Protobuf.** ``forward_backward`` has no JSON path upstream; the body is
protobuf and may be zstd-compressed when the server's ``client/config`` says so.

**Chunking.** ``client/config`` returns ``fwdbwd_max_chunk_len`` (datums per
chunk) and ``fwdbwd_max_chunk_bytes_count`` (bytes per chunk). A batch larger
than either budget is split and the per-chunk metrics are recombined.

**Adam parameters.** :class:`~mind_recursive.types.AdamParams` validates
``torch.optim.AdamW`` parameter bounds locally and forwards all six fields
unchanged on every ``optim_step``.
"""

from __future__ import annotations

import asyncio
from collections import deque
from collections.abc import Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from contextvars import ContextVar
import logging
import threading
import time
import warnings
from typing import Any, Callable, Sequence

from . import _protocol as P
from ._errors import APIError, ConfigurationError
from ._futures import APIFuture, FutureResolver
from ._proto import encode_forward_backward_request
from .types import (
    AdamParams,
    CustomLossFn,
    Datum,
    ForwardBackwardOutput,
    LoraConfig,
    LossFnType,
    ModelInfo,
    SamplerKind,
)

__all__ = ["LoraTrainer"]

log = logging.getLogger("mind_recursive.trainer")

_CUSTOM_OWNER: ContextVar[object | None] = ContextVar("mind_recursive_custom_owner", default=None)


class _ArtifactFuture(APIFuture[str]):
    """A save future that reports the finished path as an artifact.

    An artifact is a fact about a save, not a separate user action: the
    trainer already knows the path and the kind, so making the caller repeat
    them is an invitation to forget. The hook fires once, on the first
    successful ``result()``; a failed save reports nothing.
    """

    __slots__ = ("_report", "_reported")

    def __init__(
        self,
        request_id: str,
        resolver: FutureResolver,
        parse: Callable[[dict[str, Any] | bytes], str],
        report: Callable[[str], None],
    ) -> None:
        super().__init__(request_id, resolver, parse)
        self._report = report
        self._reported = False

    def result(self, timeout: float | None = None) -> str:
        value = super().result(timeout)
        with self._lock:
            if self._reported:
                return value
            self._reported = True
        try:
            self._report(value)
        except Exception as exc:  # noqa: BLE001 - reporting must not break a save
            log.warning("reporting the saved artifact failed (ignored): %s", exc)
        return value


class _LoadFuture(APIFuture[dict[str, Any]]):
    """A load future that reports the completed load, once.

    ``load_weights`` returns a future, so the SDK does not know the load
    finished until the caller collects it. Reporting on the first successful
    ``result()`` keeps the claim honest; a failed load reports nothing.
    """

    __slots__ = ("_report", "_reported")

    def __init__(
        self,
        request_id: str,
        resolver: FutureResolver,
        parse: Callable[[dict[str, Any] | bytes], dict[str, Any]],
        report: Callable[[], None],
    ) -> None:
        super().__init__(request_id, resolver, parse)
        self._report = report
        self._reported = False

    def result(self, timeout: float | None = None) -> dict[str, Any]:
        value = super().result(timeout)
        with self._lock:
            if self._reported:
                return value
            self._reported = True
        try:
            self._report()
        except Exception as exc:  # noqa: BLE001 - reporting must not break a load
            log.warning("reporting the completed load failed (ignored): %s", exc)
        return value


#: Prefix the SDK gives every throwaway sampler export:
#: :meth:`LoraTrainer.save_weights_and_get_sampler` saves ``ephemeral-<seq>``,
#: where ``seq`` counts per trainer. A named weights-only save must not use
#: this prefix, so a weight the caller keeps can never collide with an export
#: slot.
EPHEMERAL_SAMPLER_NAME = "ephemeral"

#: TTL the SDK sends with every throwaway sampler export, so a forgotten
#: sampler does not pin storage forever.
EPHEMERAL_SAMPLER_TTL_SECONDS = 86400

#: Default TTL of a training-state checkpoint, sent explicitly by
#: :meth:`LoraTrainer.save_state`: a resume path is good for 72h unless the
#: caller asks for another lifetime. Pass ``ttl_seconds=None`` to leave the
#: field out of the request.
CHECKPOINT_TTL_SECONDS = 259200


class _Unset:
    """Sentinel: ``ttl_seconds`` not given at all.

    ``None`` has to stay meaningful -- it is how a caller says "send no TTL and
    let the server decide" -- so it cannot double as "argument omitted".
    """

    __slots__ = ()

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return "<unset>"


UNSET = _Unset()


def _save_lifecycle(
    path: str,
    *,
    name: str,
    artifact_type: str,
    ttl_seconds: int | None,
) -> tuple[str, str, dict[str, Any]]:
    """Build the event for a save that resolved to ``path``."""
    details: dict[str, Any] = {"path": path, "name": name, "type": artifact_type}
    label = "checkpoint" if artifact_type == "checkpoint" else "weights"
    suffix = ""
    if ttl_seconds is not None:
        details["ttl_seconds"] = ttl_seconds
        suffix = f" (ttl={ttl_seconds}s)"
    return "save.completed", f"{label} saved: {path}{suffix}", details


def _load_lifecycle(
    path: str, *, optimizer: bool, model_id: str
) -> tuple[str, str, dict[str, Any]]:
    """Build the event for weights that finished loading."""
    label = "weights + optimizer" if optimizer else "weights"
    return (
        "weights.loaded",
        f"{label} loaded: {path}",
        {"path": path, "optimizer": optimizer, "model_id": model_id},
    )


def _checkpoint_name(name: str, method: str) -> str:
    """Validate a checkpoint name the way the server does.

    The server rejects sampler saves whose ``path`` is not a non-empty
    URL-safe name (``valid_checkpoint_name`` in the server's enqueue path).
    Validating here turns a rejected enqueue into a local error at the call
    site, before any request is sent.
    """
    if not isinstance(name, str) or not name:
        raise ConfigurationError(f"{method} requires a non-empty checkpoint name")
    if name in (".", "..") or not all(
        ch.isascii() and (ch.isalnum() or ch in "-_.") for ch in name
    ):
        raise ConfigurationError(
            f"{method} checkpoint name must be URL-safe "
            "(ASCII letters, digits, '-', '_' or '.'), got {name!r}"
        )
    return name


def _maybe_compress(body: bytes) -> tuple[bytes, str | None]:
    """zstd-compress ``forward_backward`` bodies when ``zstandard`` is available.

    ``zstandard`` is a default dependency of ``mind-recursive``. Keep a
    graceful fallback so running from an uninstalled source tree warns and
    sends the body uncompressed rather than failing a training run.
    """
    try:
        import zstandard as zstd
    except ImportError:
        log.warning(
            "server asked for zstd-compressed forward_backward bodies but "
            "'zstandard' is not installed; sending uncompressed "
            "(pip install zstandard)"
        )
        return body, None
    return zstd.ZstdCompressor().compress(body), "zstd"


def _warn_in_place_load() -> None:
    warnings.warn(
        "In-place load_state, load_weights and load_state_with_optimizer are deprecated "
        "and will be removed in 0.4.0. To create a new trainer, use "
        "create_trainer_from_state(path, load_optimizer=...) with the desired optimizer setting.",
        DeprecationWarning,
        stacklevel=4,
    )


class _TrainingTurn:
    """One ordered submission, possibly a batch of parallel protobuf chunks."""

    def __init__(self, count: int) -> None:
        self.ready: Future[int | None] = Future()
        self._used = [False] * count

    def wait(self) -> int:
        first = self.ready.result()
        if first is None:
            raise RuntimeError(
                "A parallel training batch left a sequence gap. Create a new trainer "
                "from a saved checkpoint before submitting more training requests"
            )
        return first

    async def wait_async(self) -> int:
        if not self.ready.done():
            # Cancellation removes this waiter from the queue. Don't let it
            # cancel the signal a concurrent predecessor is about to deliver.
            await asyncio.shield(asyncio.wrap_future(self.ready))
        return self.wait()

    @contextmanager
    def sending(self, index: int = 0) -> Iterator[None]:
        # A lost acknowledgement may still mean the server accepted the task.
        # Only a definite rejection makes the slot available to another input.
        self._used[index] = True
        try:
            yield
        except APIError as error:
            # Both an occupied sequence and a duplicate checkpoint name can
            # surface as 422. Only the latter leaves this sequence unused.
            if (
                error.status is not None
                and 400 <= error.status < 500
                and error.status != 408
                and not error._ambiguous_retry
                and "resource sequence already exists" not in error.message.lower()
            ):
                self._used[index] = False
            raise
        except (TypeError, ValueError, RecursionError) as error:
            if getattr(error, "_mind_recursive_unsent", False):
                self._used[index] = False
            raise

    def next_seq(self) -> int | None:
        first = self.ready.result()
        if first is None:
            return None
        for index, used in enumerate(self._used):
            if not used:
                # A later chunk may already be queued. Filling its hole
                # with unrelated work could apply partial gradients.
                if any(self._used[index + 1 :]):
                    return None
                return first + index
        return first + len(self._used)


class LoraTrainer:
    """A training model inside a session.

    ServiceClient creates this handle for LoRA and full-parameter training.
    Use ``save_state`` for resumable checkpoints. Sampler exports require a
    backend that supports them.
    """

    def __init__(
        self,
        *,
        service: Any,
        model_id: str,
        base_model: str,
        lora_config: LoraConfig | None,
        full_training: bool = False,
    ) -> None:
        self._service = service
        self._model_id = model_id
        self._base_model = base_model
        self._lora_config = lora_config
        self._full_training = full_training
        # Queue whole calls locally. Assign wire IDs only at the front of the
        # queue, once we know which IDs the previous submission actually used.
        self._next_seq: int | None = 1
        self._turns: deque[_TrainingTurn] = deque()
        self._sequence_lock = threading.Lock()
        self._custom_owner: object | None = None
        self._custom_error: BaseException | None = None

    # -- introspection --------------------------------------------------------
    @property
    def model_id(self) -> str:
        return self._model_id

    @property
    def base_model(self) -> str:
        return self._base_model

    @property
    def lora_config(self) -> LoraConfig | None:
        """The requested LoRA structure, or ``None`` for full or inherited training.

        ``create_lora_trainer_from_state`` leaves the structure to the
        checkpoint unless the caller passes every field, so this is ``None``
        for a partially specified or fully inherited trainer. Use
        ``get_info()`` for the effective rank.
        """
        return self._lora_config

    @property
    def session_id(self) -> str | None:
        return self._service.session_id

    def result(self, timeout: float | None = None) -> LoraTrainer:
        """Tinker-style future compatibility: return this trainer.

        ``ServiceClient.create_lora_training_client`` returns a trainer
        directly; upstream returns a future of one. Model creation already
        blocked by the time this object exists, so ``.result()`` is the
        identity here.
        """
        return self

    @contextmanager
    def _turn(self, count: int = 1) -> Iterator[_TrainingTurn]:
        turn = _TrainingTurn(count)
        with self._sequence_lock:
            if self._custom_error is not None:
                raise RuntimeError(
                    "Custom backward failed; create a new trainer from a saved checkpoint "
                    "before submitting more training requests"
                ) from self._custom_error
            if self._custom_owner is not None and _CUSTOM_OWNER.get() is not self._custom_owner:
                raise RuntimeError("A custom loss is in progress on this trainer; wait for it first")
            if not self._turns:
                turn.ready.set_result(self._next_seq)
            self._turns.append(turn)
        try:
            yield turn
        finally:
            with self._sequence_lock:
                if self._turns[0] is not turn:
                    # Cancelled while waiting. The active call still owns the queue.
                    self._turns.remove(turn)
                else:
                    self._turns.popleft()
                    self._next_seq = turn.next_seq()
                    if self._turns:
                        self._turns[0].ready.set_result(self._next_seq)

    def _submit_ordered(
        self, endpoint: str, build_body: Callable[[int], dict[str, Any]]
    ) -> str:
        with self._turn() as turn:
            body = build_body(turn.wait())
            with turn.sending():
                return self._service._submit(endpoint, body)

    async def _asubmit_ordered(
        self, endpoint: str, build_body: Callable[[int], dict[str, Any]]
    ) -> str:
        with self._turn() as turn:
            body = build_body(await turn.wait_async())
            with turn.sending():
                return await self._service._asubmit(endpoint, body)

    def _begin_custom_loss(self) -> object:
        with self._sequence_lock:
            if self._custom_owner is not None:
                raise RuntimeError("A custom loss is already in progress on this trainer")
            if self._custom_error is not None:
                raise RuntimeError("Custom backward failed; create a new trainer") from self._custom_error
            self._custom_owner = object()
            return self._custom_owner

    def _end_custom_loss(self) -> None:
        with self._sequence_lock:
            self._custom_owner = None

    def _fail_custom_loss(self, error: BaseException) -> None:
        with self._sequence_lock:
            self._custom_error = error

    # -- the step -------------------------------------------------------------
    def forward_backward(
        self,
        data: Sequence[Datum],
        loss_fn: LossFnType = "cross_entropy",
        loss_fn_config: dict[str, float | str] | None = None,
        *,
        forward_only: bool = False,
    ) -> APIFuture[ForwardBackwardOutput]:
        """Run a forward and backward pass, accumulating gradients.

        A batch exceeding the negotiated chunk budget is split transparently;
        the returned future then resolves to the combined result.

        Args:
            data: the batch.
            loss_fn: server-side loss name, e.g. ``cross_entropy``,
                ``importance_sampling``, ``ppo``.
            loss_fn_config: optional loss parameters.
            forward_only: forward pass only, no gradient accumulation.

        Returns:
            A future resolving to :class:`~mind_recursive.types.ForwardBackwardOutput`.
        """
        batch = list(data)
        if not batch:
            raise ValueError("forward_backward needs at least one datum")

        encoded_chunks = self._split_encoded_batch(batch)
        parallel = bool(self._service.client_config.parallel_fwdbwd_chunks)
        request_ids = self._submit_encoded_chunks(
            encoded_chunks,
            loss_fn,
            loss_fn_config,
            forward_only,
            parallel=parallel,
        )
        resolver = self._service.resolver(
            accept=P.PROTO_CONTENT_TYPE,
            operation="forward" if forward_only else "forward_backward",
        )
        if len(request_ids) == 1:
            return APIFuture(
                request_ids[0],
                resolver,
                P.parse_forward_backward_output,
            )

        log.debug(
            "splitting %d datums into %d chunks for the negotiated budget",
            len(batch),
            len(encoded_chunks),
        )
        futures = [
            APIFuture(req_id, resolver, P.parse_forward_backward_output)
            for req_id in request_ids
        ]
        return _CombinedForwardBackward(futures, parallel=parallel)  # type: ignore[return-value]

    def forward(
        self,
        data: Sequence[Datum],
        loss_fn: LossFnType = "cross_entropy",
        loss_fn_config: dict[str, float | str] | None = None,
    ) -> APIFuture[ForwardBackwardOutput]:
        """A forward pass without gradients, Tinker-style.

        Same request and same return type as :meth:`forward_backward`; the
        only difference is ``forward_only=True``. Kept as a named method
        because ported Tinker code calls it directly and the intent reads
        better than the flag.
        """
        return self.forward_backward(
            data,
            loss_fn,
            loss_fn_config=loss_fn_config,
            forward_only=True,
        )

    def forward_backward_custom(
        self,
        data: Sequence[Datum],
        loss_fn: CustomLossFn,
    ) -> APIFuture[ForwardBackwardOutput]:
        """Differentiate a local Python loss on target-token logprobs.

        ``loss_fn(data, logprobs_list)`` receives the complete batch, including
        any callback-only ``loss_fn_inputs`` fields. Each logprob tensor is a
        CPU float32 PyTorch leaf of shape ``[L_i]`` with ``requires_grad=True``.
        Return ``(loss, metrics)``: a finite, differentiable scalar Tensor
        (shape ``[]``) and a ``dict[str, float]``. Apply masks and choose a
        sum/mean reduction inside the callback; neither is applied implicitly.
        Callbacks must not mutate the data or issue requests on this trainer.

        Requires ``pip install 'mind-recursive[custom-loss]'``. Only one target
        per position is supported. The callback runs locally, not on the
        server, and never receives full-vocabulary logits. It can compare
        several sequences, such as chosen/rejected pairs in a DPO objective.

        This method waits for the forward pass and the callback, then submits
        an importance-sampling surrogate backward and returns its future.
        Concurrent requests on this trainer are rejected during preparation.
        The model parameters must remain unchanged between the two passes,
        including requests from other handles to the same training model.
        Use one custom call per optimizer step: its surrogate has unit total
        weight mass, so MinT averages multiple accumulated custom calls.

        The output's ``loss:sum`` and ``loss:mean`` both report the callback's
        scalar; the backend objective is retained as ``surrogate_loss:sum``.
        ``optim_step`` remains a separate call. A failed backward may leave
        partial gradients; restore a checkpoint into a new trainer to resume.

        Example::

            def squared_logprob(data, logprobs):
                loss = sum(lp.square().sum() for lp in logprobs)
                return loss, {"squared_logprob": loss.detach().item()}

            result = trainer.forward_backward_custom(batch, squared_logprob).result()
            trainer.optim_step().result()
        """
        from . import _custom_loss as custom

        batch = list(data)
        forward_data = custom.prepare(batch, loss_fn)
        owner = self._begin_custom_loss()
        try:
            token = _CUSTOM_OWNER.set(owner)
            try:
                forward = self.forward(forward_data, "cross_entropy").result()
            finally:
                _CUSTOM_OWNER.reset(token)
            backward_data, loss, metrics = custom.differentiate(batch, loss_fn, forward)
            token = _CUSTOM_OWNER.set(owner)
            try:
                try:
                    future = self.forward_backward(backward_data, "importance_sampling")
                except Exception as exc:
                    self._fail_custom_loss(exc)
                    raise
            finally:
                _CUSTOM_OWNER.reset(token)
            return custom.CustomLossFuture(
                future, loss, metrics, self._fail_custom_loss
            )
        finally:
            self._end_custom_loss()

    def _split_encoded_batch(
        self, batch: list[Datum]
    ) -> list[tuple[list[bytes], list[bytes]]]:
        """Encode each datum once and split into chunks by count and byte limits.

        When ``proto_dedup_media`` is enabled, repeated image blobs within the
        same chunk are counted once and emitted in the chunk's ``media_blobs``
        table so grouped multimodal batches (e.g. GRPO rollouts sharing an
        image) stay intact without encoding datums twice. A single datum over
        the byte budget is passed through whole: splitting one example would
        change the training semantics, so the server's 413 is the honest
        outcome.
        """
        config = self._service.client_config
        max_datums, max_bytes = config.chunk_budget()
        dedup_media = config.proto_dedup_media
        chunks: list[tuple[list[bytes], list[bytes]]] = []
        current: list[bytes] = []
        current_bytes = 0
        chunk_media_index: dict[bytes, int] = {}
        chunk_media_blobs: list[bytes] = []

        for datum in batch:
            if dedup_media:
                encoded, size, trial_index, trial_blobs = self._encode_datum_dedup(
                    datum, chunk_media_index, chunk_media_blobs
                )
            else:
                encoded = self._encode_datum_for_sizing(datum)
                size = len(encoded)
                trial_index, trial_blobs = chunk_media_index, chunk_media_blobs

            too_many = max_datums > 0 and len(current) >= max_datums
            too_big = max_bytes > 0 and current_bytes + size > max_bytes
            if current and (too_many or too_big):
                chunks.append((current, chunk_media_blobs))
                current, current_bytes = [], 0
                chunk_media_index, chunk_media_blobs = {}, []
                if dedup_media:
                    encoded, size, trial_index, trial_blobs = self._encode_datum_dedup(
                        datum, chunk_media_index, chunk_media_blobs
                    )
            current.append(encoded)
            current_bytes += size
            if dedup_media:
                chunk_media_index, chunk_media_blobs = trial_index, trial_blobs

        if current:
            chunks.append((current, chunk_media_blobs))
        return chunks

    def _split_batch(self, batch: list[Datum]) -> list[list[Datum]]:
        """Split a batch by the negotiated datum-count and byte limits.

        When ``proto_dedup_media`` is enabled, repeated image blobs within the
        same chunk are counted once so grouped multimodal batches stay intact.
        """
        config = self._service.client_config
        max_datums, max_bytes = config.chunk_budget()
        dedup_media = config.proto_dedup_media
        chunks: list[list[Datum]] = []
        current: list[Datum] = []
        current_bytes = 0
        chunk_media_index: dict[bytes, int] = {}
        chunk_media_blobs: list[bytes] = []

        for datum in batch:
            if dedup_media:
                _, size, trial_index, trial_blobs = self._encode_datum_dedup(
                    datum, chunk_media_index, chunk_media_blobs
                )
            else:
                size = len(self._encode_datum_for_sizing(datum))
                trial_index, trial_blobs = chunk_media_index, chunk_media_blobs
            too_many = max_datums > 0 and len(current) >= max_datums
            too_big = max_bytes > 0 and current_bytes + size > max_bytes
            if current and (too_many or too_big):
                chunks.append(current)
                current, current_bytes = [], 0
                chunk_media_index, chunk_media_blobs = {}, []
                if dedup_media:
                    _, size, trial_index, trial_blobs = self._encode_datum_dedup(
                        datum, chunk_media_index, chunk_media_blobs
                    )
            current.append(datum)
            current_bytes += size
            if dedup_media:
                chunk_media_index, chunk_media_blobs = trial_index, trial_blobs

        if current:
            chunks.append(current)
        return chunks or [batch]

    @staticmethod
    def _encode_datum_for_sizing(datum: Datum) -> bytes:
        from ._proto.encode import encode_datum

        return encode_datum(datum)

    @staticmethod
    def _encode_datum_dedup(
        datum: Datum,
        existing_index: dict[bytes, int],
        existing_blobs: list[bytes],
    ) -> tuple[bytes, int, dict[bytes, int], list[bytes]]:
        """Encode ``datum`` with in-chunk media dedup and return incremental bytes."""
        from ._proto.encode import encode_datum

        trial_index = dict(existing_index)
        trial_blobs = list(existing_blobs)
        datum_bytes = encode_datum(
            datum,
            media_index_by_bytes=trial_index,
            media_blobs=trial_blobs,
        )
        added = trial_blobs[len(existing_blobs) :]
        # Account for outer Datum message tag/len plus newly added media_blobs entries.
        delta = len(datum_bytes) + 8 + sum(len(blob) + 8 for blob in added)
        return datum_bytes, delta, trial_index, trial_blobs

    def _prepare_fwdbwd_payload(
        self,
        seq_id: int,
        encoded_chunk: tuple[list[bytes], list[bytes]] | list[bytes],
        loss_fn: LossFnType,
        loss_fn_config: dict[str, float | str] | None,
        forward_only: bool,
    ) -> tuple[bytes, str | None]:
        if isinstance(encoded_chunk, tuple):
            encoded_datums, media_blobs = encoded_chunk
        else:
            encoded_datums, media_blobs = encoded_chunk, []
        body = encode_forward_backward_request(
            model_id=self._model_id,
            seq_id=seq_id,
            encoded_data=encoded_datums,
            media_blobs=media_blobs or None,
            loss_fn=loss_fn,
            loss_fn_config=loss_fn_config,
            forward_only=forward_only,
        )
        encoding: str | None = None
        if self._service.client_config.proto_compress_fwdbwd:
            body, encoding = _maybe_compress(body)
        return body, encoding

    @staticmethod
    def _fwdbwd_request_id(payload: dict[str, Any]) -> str:
        request_id = payload.get("request_id")
        if not request_id:
            raise ConfigurationError(
                f"forward_backward returned no request_id: {payload!r}"
            )
        return str(request_id)

    def _submit_encoded_chunks(
        self,
        encoded_chunks: list[tuple[list[bytes], list[bytes]]],
        loss_fn: LossFnType,
        loss_fn_config: dict[str, float | str] | None,
        forward_only: bool,
        *,
        parallel: bool,
    ) -> list[str]:
        count = len(encoded_chunks)
        with self._turn(count) as turn:
            first = turn.wait()
            prepared = [
                self._prepare_fwdbwd_payload(
                    first + i, chunk, loss_fn, loss_fn_config, forward_only
                )
                for i, chunk in enumerate(encoded_chunks)
            ]

            def submit(i: int) -> str:
                body, encoding = prepared[i]
                with turn.sending(i):
                    payload = self._service.post_proto(
                        P.PATH_FORWARD_BACKWARD, body, content_encoding=encoding
                    )
                return self._fwdbwd_request_id(payload)

            if parallel and count > 1:
                workers = min(count - 1, 8)
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    tail_ids = list(pool.map(submit, range(1, count)))
                return [submit(0), *tail_ids]
            return [submit(i) for i in range(count)]

    def optim_step(
        self,
        optim_params: AdamParams | None = None,
        *,
        adam_params: AdamParams | None = None,
    ) -> APIFuture[dict[str, Any]]:
        """Apply the accumulated gradients.

        Args:
            optim_params: Tinker's spelling. This SDK supports Adam only;
                non-Adam optimizer params have no wire representation here and
                are rejected locally.
            adam_params: legacy keyword alias for the same value. Passing both
                raises, matching upstream.

        All six :class:`~mind_recursive.types.AdamParams` fields are forwarded
        as given; backend-specific constraints are validated server-side.

        Returns:
            A future resolving to the server's response (carries ``grad_norm``
            when the server reports it).
        """
        if optim_params is not None and adam_params is not None:
            raise ValueError("pass optim_params or adam_params, not both")
        params = adam_params if adam_params is not None else optim_params
        if params is None:
            params = AdamParams()
        if not isinstance(params, AdamParams):
            raise TypeError(
                "mind_recursive supports AdamParams only; a non-Adam optimizer has no "
                "wire representation in this SDK"
            )
        wire_params = params.to_wire()
        request_id = self._submit_ordered(
            P.PATH_OPTIM_STEP,
            lambda seq: {
                "adam_params": wire_params,
                "model_id": self._model_id,
                "seq_id": seq,
                "type": "optim_step",
            },
        )
        return APIFuture(
            request_id,
            self._service.resolver(operation="optim_step"),
            P.parse_optim_step,
        )

    # -- weights --------------------------------------------------------------
    def _save(
        self,
        name: str,
        *,
        train_state: bool,
        ttl_seconds: int | None = None,
        overwrite: bool = False,
        user_metadata: dict[str, str] | None = None,
    ) -> APIFuture[str]:
        """Shared body of the two public saves; ``train_state`` picks the endpoint.

        Private because the public surface is the upstream one -- two named
        methods, :meth:`save_weights_only` and :meth:`save_state` --
        rather than one method with a boolean. A boolean at the call site says
        nothing about which artefact comes back, and the two differ in where
        the server writes them and in what you can do with the result.

        ``name`` identifies the artefact within this training run and must be
        URL-safe: ASCII letters, digits, ``-``, ``_`` or ``.``. A name that
        already exists is a conflict unless ``overwrite`` is set. A
        weights-only save may not be named ``ephemeral``: the server keeps each
        training model's ephemeral export under that name and overwrites it on
        every :meth:`save_weights_and_get_sampling_client`.

        When the returned future resolves, its path is reported as an artifact
        (``sampler_weights`` or ``checkpoint``), carrying ``user_metadata`` if
        one was given. Reporting is best-effort and never turns a successful
        save into a failure.
        """
        if user_metadata is not None and not isinstance(user_metadata, dict):
            # save_weights_only's third positional is user_metadata, as
            # upstream; save_state's is overwrite. Copying one call shape onto
            # the other would otherwise send a bool as metadata.
            raise ConfigurationError(
                "user_metadata must be a dict of strings, got "
                f"{type(user_metadata).__name__}; pass overwrite= by keyword"
            )
        if not train_state and (
            name == EPHEMERAL_SAMPLER_NAME
            or name.startswith(f"{EPHEMERAL_SAMPLER_NAME}-")
        ):
            raise ConfigurationError(
                f"the {EPHEMERAL_SAMPLER_NAME!r} prefix is reserved for the "
                "ephemeral export of save_weights_and_get_sampler(); "
                "pick another name"
            )

        safe_path = _checkpoint_name(name, "save_weights")
        endpoint = P.PATH_SAVE_WEIGHTS if train_state else P.PATH_SAVE_WEIGHTS_FOR_SAMPLER

        def _build_save_body(seq: int) -> dict[str, Any]:
            if train_state:
                body: dict[str, Any] = {
                    "model_id": self._model_id,
                    "seq_id": seq,
                    "overwrite": overwrite,
                    "path": safe_path,
                    "type": "save_weights",
                }
            else:
                body = {
                    "model_id": self._model_id,
                    "seq_id": seq,
                    "kind": "snapshot",
                    "overwrite": overwrite,
                    "path": safe_path,
                    "type": "save_weights_for_sampler",
                }
            if ttl_seconds is not None:
                body["ttl_seconds"] = ttl_seconds
            if user_metadata:
                body["user_metadata"] = user_metadata
            return body

        request_id = self._submit_ordered(endpoint, _build_save_body)
        artifact_type = "checkpoint" if train_state else "sampler_weights"

        def _report_saved(path: str) -> None:
            self._service.artifact(
                path,
                type=artifact_type,
                name=name,
                metadata=dict(user_metadata) if user_metadata else None,
                training_model_id=self._model_id,
                base_model=self._base_model,
                ttl_seconds=ttl_seconds,
            )
            event_type, message, details = _save_lifecycle(
                path, name=name, artifact_type=artifact_type, ttl_seconds=ttl_seconds
            )
            # The artifact echo already covers the terminal, so this event goes
            # to the report plane without a second line.
            self._service._reporter.event(event_type, message=message, data=details)

        return _ArtifactFuture(
            request_id,
            self._service.resolver(operation=endpoint.lstrip("/")),
            P.parse_weights_path,
            _report_saved,
        )

    def save_weights_only(
        self,
        name: str,
        ttl_seconds: int | None = None,
        user_metadata: dict[str, str] | None = None,
        *,
        overwrite: bool = False,
    ) -> APIFuture[str]:
        """Save the weights alone, for sampling or deployment.

        The server writes them under ``mint://.../adapters/...`` and the
        result can be handed straight to
        :meth:`~mind_recursive.ServiceClient.create_sampler` or deployed. **This is
        the artefact most runs want.**

        One of the two saves. Upstream spells this one
        ``save_weights_for_sampler``, kept here as an alias; ``_only`` says
        what you get rather than what you might do with it, which is the part
        that matters when the other save also produces usable weights.

        This is the persistent save: pass a name to keep the weights. Reusing a
        name is a conflict unless ``overwrite=True``. ``ephemeral`` is reserved
        and raises locally.
        """
        return self._save(
            name,
            train_state=False,
            ttl_seconds=ttl_seconds,
            overwrite=overwrite,
            user_metadata=user_metadata,
        )

    def save_state(
        self,
        name: str,
        ttl_seconds: int | None | _Unset = UNSET,
        overwrite: bool = False,
        user_metadata: dict[str, str] | None = None,
    ) -> APIFuture[str]:
        """Save weights *and* optimizer state, for resuming training.

        Written under ``mint://.../checkpoints/...``. Only this product can
        start a training resume -- hand it to
        :meth:`~mind_recursive.ServiceClient.create_training_client_from_state_with_optimizer`.
        A weights-only path cannot: the server rejects it as a training
        source.

        **A checkpoint expires.** Left alone, this sends
        ``CHECKPOINT_TTL_SECONDS`` (72h), so a resume path is good for three
        days, not forever.

        Pass ``ttl_seconds`` to choose another lifetime, or ``None`` to leave
        the field out of the request entirely.

        The other of the two saves, named as both upstreams name it.
        """
        return self._save(
            name,
            train_state=True,
            ttl_seconds=(
                CHECKPOINT_TTL_SECONDS
                if isinstance(ttl_seconds, _Unset)
                else ttl_seconds
            ),
            overwrite=overwrite,
            user_metadata=user_metadata,
        )

    def load_weights(
        self, path: str, *, optimizer: bool = True
    ) -> APIFuture[dict[str, Any]]:
        """Load weights into this existing model.

        Deprecated. Scheduled for removal in 0.4.0.

        For a new trainer, use ServiceClient.create_trainer_from_state.

        Args:
            path: a checkpoint path returned by :meth:`save_weights`.
            optimizer: also restore optimizer state. Defaults to ``True``,
                matching the server's own absent-field default, because
                resuming training wants it.

                Note this is *not* upstream's default: Tinker splits the two
                cases into ``load_state`` (weights only) and
                ``load_state_with_optimizer``, and both of those are
                deprecated there. Those two names exist here as thin methods
                so ported code keeps its meaning -- aliasing ``load_state``
                to this one would silently restore the optimizer.
        """
        return self._load_weights(path, optimizer=optimizer)

    def _load_weights(self, path: str, *, optimizer: bool) -> APIFuture[dict[str, Any]]:
        _warn_in_place_load()
        request_id = self._submit_ordered(
            P.PATH_LOAD_WEIGHTS,
            lambda seq: {
                "model_id": self._model_id,
                "path": path,
                "seq_id": seq,
                "optimizer": bool(optimizer),
                "type": "load_weights",
            },
        )

        def _report_loaded() -> None:
            event_type, message, details = _load_lifecycle(
                path, optimizer=bool(optimizer), model_id=self._model_id
            )
            self._service._reporter.lifecycle(event_type, message, data=details)

        return _LoadFuture(
            request_id,
            self._service.resolver(operation="load_weights"),
            P.parse_load_weights,
            _report_loaded,
        )

    def load_state(self, path: str) -> APIFuture[dict[str, Any]]:
        """Load the weights alone, leaving the optimizer as it is.

        Deprecated. Scheduled for removal in 0.4.0.

        Upstream's ``load_state`` means *weights only*, so this cannot be an
        alias of :meth:`load_weights`, which defaults to restoring the
        optimizer too: aliasing them would make ported code silently resume
        optimizer state it asked not to.

        Both this and :meth:`load_state_with_optimizer` are deprecated
        upstream in favour of
        :meth:`~mind_recursive.ServiceClient.create_lora_trainer_from_state`, which
        starts a fresh model from a checkpoint instead of mutating a live one.
        They exist here so ported code keeps its meaning.
        """
        return self._load_weights(path, optimizer=False)

    def load_state_with_optimizer(self, path: str) -> APIFuture[dict[str, Any]]:
        """Load weights and optimizer state -- the resume case.

        Deprecated. Scheduled for removal in 0.4.0.

        Upstream's explicit spelling for what :meth:`load_weights` does by
        default. See :meth:`load_state` for why these two are methods rather
        than aliases.
        """
        return self._load_weights(path, optimizer=True)

    def get_info(self) -> ModelInfo:
        """The server's record of this model.

        Synchronous -- this is the one training endpoint that does not go
        through a future. Unmodelled keys stay in ``ModelInfo.extra``, so a
        server that grows a field does not break the call.
        """
        payload = self._service._post_json(
            P.PATH_GET_INFO, {"model_id": self._model_id, "type": "get_info"}
        )
        return ModelInfo.from_wire(payload)

    # -- sampling from this model --------------------------------------------
    def create_sampler(
        self,
        *,
        model_path: str | None = None,
        kind: SamplerKind = "snapshot",
        record_stability_info: bool = False,
    ) -> Any:
        """Create a sampler for this training model's weights.

        Deprecated on native LoraTrainer; removed in 0.4.0. Use
        ServiceClient.create_sampler with the saved model path instead.

        ``kind="snapshot"`` needs a ``model_path`` from :meth:`save_weights`:
        fixed weights, so samples stay comparable across steps.
        ``kind="inflight"`` binds to this live model instead and needs no path
        -- samples follow the weights as training steps, which is what an
        on-policy loop wants and what saving a checkpoint per step is a
        workaround for.
        """
        if kind == "snapshot" and not model_path:
            raise ValueError(
                "kind='snapshot' samples fixed weights, so it needs a "
                "model_path from save_weights_only() -- or pass kind='inflight' "
                "to "
                "sample this model's current weights"
            )
        return self._service.create_sampler(
            model_path=model_path,
            model_id=self._model_id if kind == "inflight" else None,
            kind=kind,
            record_stability_info=record_stability_info,
            # The platform service deploys these weights on the inference service, which
            # needs the base model to place them, and tracks the temporary
            # deployment per training model so it can release the previous one.
            deploy_base_model=self._base_model,
            training_model_id=self._model_id,
        )

    def save_weights_and_get_sampler(
        self,
        *,
        record_stability_info: bool = False,
        kind: SamplerKind = "snapshot",
    ) -> Any:
        """Export the current weights and open a sampler on them.

        The export is a throwaway: the SDK names it
        (``ephemeral-<seq>``, numbered per trainer), sends a fixed
        ``EPHEMERAL_SAMPLER_TTL_SECONDS`` of 24h and registers nothing as a
        user artifact. This is what an on-policy loop wants -- a sampler for
        the weights as they are right now, with no checkpoint to name or clean
        up.

        There is deliberately no ``name`` and no ``ttl_seconds``: weights worth
        keeping do not belong on the sampling path. To keep them, save and open
        the sampler separately, which also gets you ``overwrite`` and
        ``user_metadata``::

            path = trainer.save_weights_only("step-100").result()
            sampler = service.create_sampler(model_path=path)

        Blocks on the export, because the path is the sampler's input, and
        returns the :class:`~mind_recursive.sampler.Sampler` rather than a future.
        ``kind="inflight"`` skips the export altogether and binds the sampler
        to this live model, whose weights then move as training steps.

        Two hops, because training and sampling are different platforms:

        1. Save the weights on the training service (``/train``) under
           ``ephemeral-<seq>``, returning a ``mint://`` path. A distinct path
           per step is deliberate: the inference service can only sample a
           path once it is deployed, and the platform service keeps the
           previous step's deployment alive until the new one is ready, so the
           two must not share a path.
        2. Open a snapshot sampler through ``/service/sample``: the platform
           service deploys that path, releases the previous step's temporary
           deployment, and resolves to the sampler id.
        """
        if kind == "inflight":
            return self.create_sampler(
                kind="inflight",
                record_stability_info=record_stability_info,
            )
        if kind != "snapshot":
            raise ValueError(f"kind must be 'snapshot' or 'inflight', got {kind!r}")
        # Built directly rather than via save_weights_only() because that
        # method reports a user artefact and forbids the ``ephemeral`` prefix
        # -- both wrong for a throwaway export.
        request_id = self._submit_ordered(
            P.PATH_SAVE_WEIGHTS_FOR_SAMPLER,
            lambda seq: {
                "model_id": self._model_id,
                "seq_id": seq,
                "kind": "snapshot",
                "path": f"{EPHEMERAL_SAMPLER_NAME}-{seq}",
                "ttl_seconds": EPHEMERAL_SAMPLER_TTL_SECONDS,
                "type": "save_weights_for_sampler",
            },
        )
        model_path = APIFuture(
            request_id,
            self._service.resolver(operation="save_weights_for_sampler"),
            P.parse_weights_path,
        ).result()
        return self.create_sampler(
            model_path=model_path,
            record_stability_info=record_stability_info,
        )

    def create_sampling_client(
        self,
        model_path: str | None = None,
        retry_config: object | None = None,
        record_stability_info: bool = False,
        *,
        kind: SamplerKind = "snapshot",
    ) -> Any:
        """Tinker spelling for :meth:`create_sampler`.

        Deprecated on native LoraTrainer; available in mind_recursive.tinker
        after 0.4.0. Native code should use ServiceClient.create_sampler.

        ``retry_config`` is rejected rather than ignored: retry policy lives on
        the ``ServiceClient`` in this SDK, and silently dropping a caller's
        retry settings would change failure behaviour.
        """
        if retry_config is not None:
            raise TypeError(
                "retry_config is not supported; set max_retries on ServiceClient"
            )
        return self.create_sampler(
            model_path=model_path,
            kind=kind,
            record_stability_info=record_stability_info,
        )

    #: Deprecated on native LoraTrainer in 0.4.0; remains available in
    #: mind_recursive.tinker.TrainingClient.
    #: Tinker's spelling of the ephemeral export. A real alias -- the same
    #: function object -- so the two names cannot drift apart. ``retry_config``
    #: is gone with the old signature: retry policy lives on the
    #: ``ServiceClient``, and a ported call that passes it now fails loudly on
    #: an unexpected keyword rather than having it quietly dropped.
    save_weights_and_get_sampling_client = save_weights_and_get_sampler

    # -- async twins ----------------------------------------------------------
    async def forward_backward_async(
        self,
        data: Sequence[Datum],
        loss_fn: LossFnType = "cross_entropy",
        loss_fn_config: dict[str, float | str] | None = None,
        *,
        forward_only: bool = False,
    ) -> ForwardBackwardOutput:
        """Async twin of :meth:`forward_backward`.

        Chunks are submitted concurrently; each future is polled on its own
        async resolver, then the chunk metrics are recombined exactly as in
        the sync path.
        """
        batch = list(data)
        if not batch:
            raise ValueError("forward_backward needs at least one datum")
        encoded_chunks = self._split_encoded_batch(batch)
        parallel = bool(self._service.client_config.parallel_fwdbwd_chunks)
        count = len(encoded_chunks)
        with self._turn(count) as turn:
            first = await turn.wait_async()
            prepared = [
                self._prepare_fwdbwd_payload(
                    first + i, chunk, loss_fn, loss_fn_config, forward_only
                )
                for i, chunk in enumerate(encoded_chunks)
            ]

            async def submit(i: int) -> str:
                body, encoding = prepared[i]
                with turn.sending(i):
                    payload = await self._service.post_proto_async(
                        P.PATH_FORWARD_BACKWARD, body, content_encoding=encoding
                    )
                return self._fwdbwd_request_id(payload)

            if parallel and count > 1:
                # Settle every tail submission before the next turn sees its IDs.
                results = await asyncio.gather(
                    *(submit(i) for i in range(1, count)), return_exceptions=True
                )
                tail_ids = []
                for result in results:
                    if isinstance(result, BaseException):
                        raise result
                    tail_ids.append(result)
                request_ids = [await submit(0), *tail_ids]
            else:
                request_ids = [await submit(i) for i in range(count)]

        resolver = self._service.async_resolver(
            accept=P.PROTO_CONTENT_TYPE,
            operation="forward" if forward_only else "forward_backward",
        )
        if parallel or len(request_ids) == 1:
            parts = list(
                await asyncio.gather(
                    *(
                        resolver.resolve(
                            request_id, timeout=None, parse=P.parse_forward_backward_output
                        )
                        for request_id in request_ids
                    )
                )
            )
        else:
            parts = [
                await resolver.resolve(
                    request_id, timeout=None, parse=P.parse_forward_backward_output
                )
                for request_id in request_ids
            ]
        return _merge_outputs(parts)

    async def forward_async(
        self,
        data: Sequence[Datum],
        loss_fn: LossFnType = "cross_entropy",
        loss_fn_config: dict[str, float | str] | None = None,
    ) -> ForwardBackwardOutput:
        """Async twin of :meth:`forward`."""
        return await self.forward_backward_async(
            data, loss_fn, loss_fn_config, forward_only=True
        )

    async def forward_backward_custom_async(
        self,
        data: Sequence[Datum],
        loss_fn: CustomLossFn,
    ) -> ForwardBackwardOutput:
        """Native async twin of :meth:`forward_backward_custom`.

        Await the complete two-pass operation; the callback itself is a
        synchronous Python function. Cancellation during backward requires
        resuming from a checkpoint with a new trainer.
        """
        from . import _custom_loss as custom

        batch = list(data)
        forward_data = custom.prepare(batch, loss_fn)
        owner = self._begin_custom_loss()
        try:
            token = _CUSTOM_OWNER.set(owner)
            try:
                forward = await self.forward_async(forward_data, "cross_entropy")
            finally:
                _CUSTOM_OWNER.reset(token)
            backward_data, loss, metrics = custom.differentiate(batch, loss_fn, forward)
            token = _CUSTOM_OWNER.set(owner)
            try:
                try:
                    output = await self.forward_backward_async(backward_data, "importance_sampling")
                except (Exception, asyncio.CancelledError) as exc:
                    self._fail_custom_loss(exc)
                    raise
            finally:
                _CUSTOM_OWNER.reset(token)
            return custom.finish(output, loss, metrics)
        finally:
            self._end_custom_loss()

    async def optim_step_async(
        self,
        optim_params: AdamParams | None = None,
        *,
        adam_params: AdamParams | None = None,
    ) -> dict[str, Any]:
        """Async twin of :meth:`optim_step`."""
        if optim_params is not None and adam_params is not None:
            raise ValueError("pass optim_params or adam_params, not both")
        params = adam_params if adam_params is not None else optim_params
        if params is None:
            params = AdamParams()
        if not isinstance(params, AdamParams):
            raise TypeError(
                "mind_recursive supports AdamParams only; a non-Adam optimizer has no "
                "wire representation in this SDK"
            )
        wire_params = params.to_wire()
        request_id = await self._asubmit_ordered(
            P.PATH_OPTIM_STEP,
            lambda seq: {
                "adam_params": wire_params,
                "model_id": self._model_id,
                "seq_id": seq,
                "type": "optim_step",
            },
        )
        return await self._service.async_resolver(operation="optim_step").resolve(
            request_id, timeout=None, parse=P.parse_optim_step
        )

    async def _save_async(
        self,
        name: str,
        *,
        train_state: bool,
        ttl_seconds: int | None = None,
        overwrite: bool = False,
        user_metadata: dict[str, str] | None = None,
    ) -> str:
        if user_metadata is not None and not isinstance(user_metadata, dict):
            raise ConfigurationError(
                "user_metadata must be a dict of strings, got "
                f"{type(user_metadata).__name__}; pass overwrite= by keyword"
            )
        if not train_state and (
            name == EPHEMERAL_SAMPLER_NAME
            or name.startswith(f"{EPHEMERAL_SAMPLER_NAME}-")
        ):
            raise ConfigurationError(
                f"the {EPHEMERAL_SAMPLER_NAME!r} prefix is reserved for the "
                "ephemeral export of save_weights_and_get_sampler(); "
                "pick another name"
            )
        safe_path = _checkpoint_name(name, "save_weights")
        endpoint = P.PATH_SAVE_WEIGHTS if train_state else P.PATH_SAVE_WEIGHTS_FOR_SAMPLER

        def _build_save_body(seq: int) -> dict[str, Any]:
            if train_state:
                body: dict[str, Any] = {
                    "model_id": self._model_id,
                    "seq_id": seq,
                    "overwrite": overwrite,
                    "path": safe_path,
                    "type": "save_weights",
                }
            else:
                body = {
                    "model_id": self._model_id,
                    "seq_id": seq,
                    "kind": "snapshot",
                    "overwrite": overwrite,
                    "path": safe_path,
                    "type": "save_weights_for_sampler",
                }
            if ttl_seconds is not None:
                body["ttl_seconds"] = ttl_seconds
            if user_metadata:
                body["user_metadata"] = user_metadata
            return body

        request_id = await self._asubmit_ordered(endpoint, _build_save_body)
        path = await self._service.async_resolver(
            operation=endpoint.lstrip("/")
        ).resolve(
            request_id, timeout=None, parse=P.parse_weights_path
        )
        artifact_type = "checkpoint" if train_state else "sampler_weights"
        try:
            await asyncio.to_thread(
                self._service.artifact,
                path,
                type=artifact_type,
                name=name,
                metadata=dict(user_metadata) if user_metadata else None,
                training_model_id=self._model_id,
                base_model=self._base_model,
                ttl_seconds=ttl_seconds,
            )
        except Exception:  # noqa: BLE001 - reporting must not fail a save
            log.warning("artifact report failed for %s (ignored)", path)
        await self._service._report_event_async(
            _save_lifecycle(
                path, name=name, artifact_type=artifact_type, ttl_seconds=ttl_seconds
            )
        )
        return path

    async def save_weights_only_async(
        self,
        name: str,
        ttl_seconds: int | None = None,
        user_metadata: dict[str, str] | None = None,
        *,
        overwrite: bool = False,
    ) -> str:
        """Async twin of :meth:`save_weights_only`."""
        return await self._save_async(
            name,
            train_state=False,
            ttl_seconds=ttl_seconds,
            overwrite=overwrite,
            user_metadata=user_metadata,
        )

    save_weights_for_sampler_async = save_weights_only_async

    async def save_state_async(
        self,
        name: str,
        ttl_seconds: int | None | _Unset = UNSET,
        overwrite: bool = False,
        user_metadata: dict[str, str] | None = None,
    ) -> str:
        """Async twin of :meth:`save_state`.

        Same default: ``CHECKPOINT_TTL_SECONDS`` unless told otherwise.
        """
        return await self._save_async(
            name,
            train_state=True,
            ttl_seconds=(
                CHECKPOINT_TTL_SECONDS
                if isinstance(ttl_seconds, _Unset)
                else ttl_seconds
            ),
            overwrite=overwrite,
            user_metadata=user_metadata,
        )

    async def load_weights_async(
        self, path: str, *, optimizer: bool = True
    ) -> dict[str, Any]:
        """Async twin of :meth:`load_weights`.

        Deprecated. Scheduled for removal in 0.4.0.
        """
        return await self._load_weights_async(path, optimizer=optimizer)

    async def _load_weights_async(self, path: str, *, optimizer: bool) -> dict[str, Any]:
        _warn_in_place_load()
        request_id = await self._asubmit_ordered(
            P.PATH_LOAD_WEIGHTS,
            lambda seq: {
                "model_id": self._model_id,
                "path": path,
                "seq_id": seq,
                "optimizer": bool(optimizer),
                "type": "load_weights",
            },
        )
        value = await self._service.async_resolver(operation="load_weights").resolve(
            request_id, timeout=None, parse=P.parse_load_weights
        )
        await self._service._report_event_async(
            _load_lifecycle(path, optimizer=bool(optimizer), model_id=self._model_id)
        )
        return value

    async def load_state_async(self, path: str) -> dict[str, Any]:
        """Async twin of :meth:`load_state` (weights only).

        Deprecated. Scheduled for removal in 0.4.0.
        """
        return await self._load_weights_async(path, optimizer=False)

    async def load_state_with_optimizer_async(self, path: str) -> dict[str, Any]:
        """Async twin of :meth:`load_state_with_optimizer`.

        Deprecated. Scheduled for removal in 0.4.0.
        """
        return await self._load_weights_async(path, optimizer=True)

    async def get_info_async(self) -> ModelInfo:
        """Async twin of :meth:`get_info`."""
        payload = await self._service._apost_json(
            P.PATH_GET_INFO, {"model_id": self._model_id, "type": "get_info"}
        )
        return ModelInfo.from_wire(payload)

    async def create_sampler_async(
        self,
        *,
        model_path: str | None = None,
        kind: SamplerKind = "snapshot",
        record_stability_info: bool = False,
    ) -> Any:
        """Async twin of :meth:`create_sampler`; deprecated on native LoraTrainer.

        Removed in 0.4.0; use ServiceClient.create_sampler_async.
        """
        if kind == "snapshot" and not model_path:
            raise ValueError(
                "kind='snapshot' samples fixed weights, so it needs a "
                "model_path from save_weights_only() -- or pass kind='inflight' "
                "to sample this model's current weights"
            )
        return await self._service.create_sampler_async(
            model_path=model_path,
            model_id=self._model_id if kind == "inflight" else None,
            kind=kind,
            record_stability_info=record_stability_info,
            deploy_base_model=self._base_model,
            training_model_id=self._model_id,
        )

    async def create_sampling_client_async(
        self,
        model_path: str | None = None,
        retry_config: object | None = None,
        record_stability_info: bool = False,
        *,
        kind: SamplerKind = "snapshot",
    ) -> Any:
        """Async twin of :meth:`create_sampling_client`; deprecated on native
        LoraTrainer, retained under mind_recursive.tinker in 0.4.0.
        """
        if retry_config is not None:
            raise TypeError(
                "retry_config is not supported; set max_retries on ServiceClient"
            )
        return await self.create_sampler_async(
            model_path=model_path,
            kind=kind,
            record_stability_info=record_stability_info,
        )

    async def save_weights_and_get_sampler_async(
        self,
        *,
        record_stability_info: bool = False,
        kind: SamplerKind = "snapshot",
    ) -> Any:
        """Async twin of :meth:`save_weights_and_get_sampler`."""
        if kind == "inflight":
            return await self.create_sampler_async(
                kind="inflight", record_stability_info=record_stability_info
            )
        if kind != "snapshot":
            raise ValueError(f"kind must be 'snapshot' or 'inflight', got {kind!r}")
        request_id = await self._asubmit_ordered(
            P.PATH_SAVE_WEIGHTS_FOR_SAMPLER,
            lambda seq: {
                "model_id": self._model_id,
                "seq_id": seq,
                "kind": "snapshot",
                "path": f"{EPHEMERAL_SAMPLER_NAME}-{seq}",
                "ttl_seconds": EPHEMERAL_SAMPLER_TTL_SECONDS,
                "type": "save_weights_for_sampler",
            },
        )
        model_path = await self._service.async_resolver(
            operation="save_weights_for_sampler"
        ).resolve(
            request_id, timeout=None, parse=P.parse_weights_path
        )
        return await self.create_sampler_async(
            model_path=model_path,
            record_stability_info=record_stability_info,
        )

    #: Deprecated on native LoraTrainer; remains available in
    #: mind_recursive.tinker.TrainingClient in 0.4.0.
    #: Async twin of the Tinker spelling. Same function object, same reasons.
    save_weights_and_get_sampling_client_async = save_weights_and_get_sampler_async

    #: Upstream's spelling of the weights-only save. Same function object, so
    #: the two names cannot drift. ``save_state`` needs no alias: it is the
    #: upstream name already.
    save_weights_for_sampler = save_weights_only

    def __repr__(self) -> str:
        return f"<LoraTrainer {self._model_id} ({self._base_model})>"


class _CombinedForwardBackward:
    """Presents several chunk futures as one.

    Metrics are recombined the way the server would have: sums stay sums, and
    means use the number of questions for Jev and token counts otherwise.
    """

    __slots__ = ("_futures", "_value", "_parallel", "_lock")

    def __init__(
        self,
        futures: list[APIFuture[ForwardBackwardOutput]],
        *,
        parallel: bool = True,
    ) -> None:
        self._futures = futures
        self._value: ForwardBackwardOutput | None = None
        self._parallel = parallel
        self._lock = threading.Lock()

    @property
    def request_id(self) -> str:
        return ",".join(f.request_id for f in self._futures)

    def done(self) -> bool:
        return all(f.done() for f in self._futures)

    def result(self, timeout: float | None = None) -> ForwardBackwardOutput:
        with self._lock:
            if self._value is not None:
                return self._value
            deadline = None if timeout is None else time.monotonic() + timeout

            def _resolve_one(fut: APIFuture[ForwardBackwardOutput]) -> ForwardBackwardOutput:
                remaining = None if deadline is None else max(deadline - time.monotonic(), 0.0)
                return fut.result(remaining)

            if self._parallel and len(self._futures) > 1:
                workers = min(len(self._futures), 8)
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    parts = list(pool.map(_resolve_one, self._futures))
            else:
                parts = [_resolve_one(f) for f in self._futures]
            self._value = _merge_outputs(parts)
            return self._value

    def __repr__(self) -> str:
        return f"<APIFuture (combined, {len(self._futures)} chunks)>"


def _merge_outputs(parts: list[ForwardBackwardOutput]) -> ForwardBackwardOutput:
    """Recombine chunked ``forward_backward`` results."""
    if len(parts) == 1:
        return parts[0]

    merged: dict[str, float] = {}
    # Jev contributes one candidate cross-entropy per question, regardless
    # of sequence length and number of options.
    if parts[0].loss_fn_output_type.rsplit(":", 1)[-1] == "JevCrossEntropyLossReturn":
        weights = [float(p.metrics.get("num_sequences:sum") or 0.0) for p in parts]
        if any(w <= 0 for w in weights):
            raise ConfigurationError("Jev chunks require a positive num_sequences:sum")
    else:
        weights = [float(p.metrics.get("num_tokens:sum") or 0.0) for p in parts]
    total_weight = sum(weights)

    keys = {key for part in parts for key in part.metrics}
    for key in keys:
        values = [(p.metrics.get(key), w) for p, w in zip(parts, weights)]
        present = [(v, w) for v, w in values if v is not None]
        if not present:
            continue
        if key.endswith(":sum"):
            merged[key] = sum(v for v, _ in present)
        elif key.endswith(":mean") and total_weight > 0:
            weighted = sum(v * w for v, w in present)
            denominator = sum(w for _, w in present) or 1.0
            merged[key] = weighted / denominator
        elif key.endswith(":max"):
            merged[key] = max(v for v, _ in present)
        elif key.endswith(":min"):
            merged[key] = min(v for v, _ in present)
        else:
            merged[key] = sum(v for v, _ in present) / len(present)

    outputs: list[dict] = []
    for part in parts:
        outputs.extend(part.loss_fn_outputs)
    return ForwardBackwardOutput(
        loss_fn_output_type=parts[0].loss_fn_output_type,
        loss_fn_outputs=outputs,
        metrics=merged,
    )
