"""``Sampler``: token-level sampling.

Tokens in, tokens plus logprobs out. This is the only sampling surface the SDK
exposes: algorithms that need it need exact token ids and token-aligned
logprobs, which a message-level chat API cannot give. Building an
``importance_sampling`` datum for GRPO is the case that decides this.

The sampling plane supports both future-based sampling and native token streams.
"""

from __future__ import annotations

import asyncio
import logging
import threading
import warnings
from collections.abc import AsyncGenerator, Generator
from concurrent.futures import CancelledError, Future
from copy import deepcopy
from dataclasses import replace
from hashlib import blake2b
from typing import Any, Sequence

import httpx

from . import _protocol as P
from ._errors import (
    APIConnectionError,
    ConfigurationError,
    FutureTimeoutError,
    PartialSamplingError,
    RequestFailedError,
    SessionClosedError,
)
from ._futures import APIFuture
from ._generate import GenerateStream, generate_body
from ._stream_scores import StreamScores
from .types import ModelInput, SampleResponse, SampleStreamEvent, SamplingParams, TensorData

__all__ = ["Sampler"]

log = logging.getLogger("mind_recursive.sampler")


def _child_body(body: dict[str, Any], index: int) -> dict[str, Any]:
    """Keep retry identities stable even when callers supply consecutive turn IDs."""
    # Fleet keys jobs by (sampling_session_id, seq_id). Use the high half of
    # positive int64 for split jobs, away from the ordinary 0, 1, ... counter.
    key = f"{body['seq_id']}:{index}".encode()
    seq_id = (int.from_bytes(blake2b(key, digest_size=8).digest()) >> 2) | (1 << 62)
    params = body["sampling_params"]
    if "seed" in params:
        # Wrap at the signed int64 boundary without changing a negative seed at slot 0.
        seed = (params["seed"] + index + (1 << 63)) % (1 << 64) - (1 << 63)
        params = {**params, "seed": seed}
    return {**body, "num_samples": 1, "seq_id": seq_id, "sampling_params": params}


def _merge_samples(results: Sequence[SampleResponse | BaseException]) -> SampleResponse:
    """Keep the first successful prompt metadata and all complete sequences."""
    indices = []
    failures: dict[int, Exception] = {}
    sequences = []
    first = None
    for index, result in enumerate(results):
        if isinstance(result, Exception):
            failures[index] = result
        elif isinstance(result, BaseException):
            raise result  # Cancellation must not become a partial success.
        elif len(result.sequences) != 1:
            failures[index] = ConfigurationError(
                f"expected one sequence for sample {index}, got {len(result.sequences)}"
            )
        else:
            if first is None:
                first = result
            indices.append(index)
            sequences.append(result.sequences[0])

    if first is None:
        cause = failures[0]
        if isinstance(cause, RequestFailedError):
            raise cause
        raise RequestFailedError(f"all {len(results)} samples failed: {cause}") from cause

    response = replace(first, sequences=sequences)
    if failures:
        raise PartialSamplingError(
            partial_response=response,
            successful_indices=indices,
            failures=failures,
            num_samples=len(results),
        )
    return response


class _SampleFuture(APIFuture[SampleResponse]):
    """Wait on the original background job, even after a caller timeout."""

    def __init__(self, request_id: str, job: Future[SampleResponse]) -> None:
        self._request_id = request_id
        self._job = job
        self._done = False

    def result(self, timeout: float | None = None) -> SampleResponse:
        try:
            # exception() distinguishes a caller timeout from a job raising TimeoutError.
            self._job.exception(timeout)
        except TimeoutError:
            assert timeout is not None
            raise FutureTimeoutError(self.request_id, timeout) from None
        except CancelledError as exc:
            self._done = True
            raise SessionClosedError("sampling cancelled on client close") from exc
        self._done = True
        return self._job.result()


class Sampler:
    """A sampling session over one set of weights.

    Obtained from :meth:`mind_recursive.ServiceClient.create_sampler` or
    :meth:`save_weights_and_get_sampler`.
    """

    def __init__(
        self,
        *,
        service: Any,
        sampling_session_id: str,
        fleet_model_id: str | None = None,
        base_model: str | None = None,
        model_path: str | None = None,
        kind: str = "snapshot",
        record_stability_info: bool = False,
    ) -> None:
        self._service = service
        self._sampling_session_id = sampling_session_id
        self._fleet_model_id = fleet_model_id
        self._base_model = base_model
        self._model_path = model_path
        self._kind = kind
        # Session-wide default for sample(record_stability_info=...). Set when
        # the session came from an ephemeral export, which has no
        # create_sampling_session call to carry the flag.
        self._record_stability_info = record_stability_info
        # Per-sampler request counter, as Tinker keeps one per sampling client:
        # The inference service requires a non-negative ``seq_id`` on every ``asample``
        # (it is the idempotency key of the request), so a caller who does not
        # pass one gets the next value. Guarded because samplers are shared by
        # rollout threads.
        self._next_seq_id = 0
        self._seq_lock = threading.Lock()

    def _allocate_seq_id(self) -> int:
        with self._seq_lock:
            seq_id = self._next_seq_id
            self._next_seq_id += 1
            return seq_id

    @property
    def sampling_session_id(self) -> str:
        return self._sampling_session_id

    @property
    def fleet_model_id(self) -> str | None:
        """The model bound to this sampler for native generation."""
        return self._fleet_model_id

    @property
    def model_path(self) -> str | None:
        return self._model_path

    @property
    def base_model(self) -> str | None:
        """Deprecated in 0.3.13. Use get_base_model() before 0.4.0."""
        warnings.warn(
            "Sampler.base_model will be removed in 0.4.0; use get_base_model()",
            FutureWarning, stacklevel=2,
        )
        return self.get_base_model()

    @property
    def kind(self) -> str:
        """``snapshot`` for fixed weights, ``inflight`` for a live model's."""
        return self._kind

    def _sample_body(
        self,
        prompt: ModelInput | Sequence[int],
        num_samples: int,
        sampling_params: SamplingParams | None,
        include_prompt_logprobs: bool | None,
        topk_prompt_logprobs: int,
        topk_sample_logprobs: int,
        target_prompt_logprobs: TensorData | None,
        prompt_alt_tokens_k: int,
        prompt_logprobs_last_n: int | None,
        seq_id: int | None,
        prompt_logprobs: bool,
        record_stability_info: bool,
    ) -> dict[str, Any]:
        """Shared request body for :meth:`sample` and :meth:`sample_async`."""
        if include_prompt_logprobs is not None:
            if prompt_logprobs and not include_prompt_logprobs:
                raise ValueError(
                    "include_prompt_logprobs=False conflicts with "
                    "prompt_logprobs=True"
                )
            prompt_logprobs = include_prompt_logprobs
        if not isinstance(num_samples, int) or isinstance(num_samples, bool) or num_samples < 1:
            raise ValueError("num_samples must be at least 1")
        model_input = (
            prompt if isinstance(prompt, ModelInput) else ModelInput.from_ints(prompt)
        )
        params = sampling_params or SamplingParams()

        if prompt_logprobs_last_n is not None:
            if not prompt_logprobs:
                raise ValueError(
                    "prompt_logprobs_last_n scores prompt tokens, so it needs "
                    "prompt_logprobs=True"
                )
            if prompt_logprobs_last_n < 1:
                raise ValueError("prompt_logprobs_last_n must be at least 1")
            limit = model_input.length - 1
            if limit >= 1 and prompt_logprobs_last_n > limit:
                raise ValueError(
                    f"prompt_logprobs_last_n must be at most len(prompt) - 1 "
                    f"({limit}), got {prompt_logprobs_last_n}"
                )
        for name, value in (
            ("topk_prompt_logprobs", topk_prompt_logprobs),
            ("topk_sample_logprobs", topk_sample_logprobs),
            ("prompt_alt_tokens_k", prompt_alt_tokens_k),
        ):
            if value < 0:
                raise ValueError(f"{name} cannot be negative, got {value}")
        if seq_id is not None and seq_id < 0:
            raise ValueError("seq_id cannot be negative")

        body: dict[str, Any] = {
            "num_samples": num_samples,
            "prompt": _encode_model_input(model_input),
            "sampling_params": params.to_wire(),
            "sampling_session_id": self._sampling_session_id,
            "type": "sample",
        }
        body["seq_id"] = seq_id if seq_id is not None else self._allocate_seq_id()
        if prompt_logprobs:
            body["prompt_logprobs"] = True
        if prompt_logprobs_last_n is not None:
            body["prompt_logprobs_last_n"] = prompt_logprobs_last_n
        if topk_prompt_logprobs:
            body["topk_prompt_logprobs"] = topk_prompt_logprobs
        if topk_sample_logprobs:
            body["topk_sample_logprobs"] = topk_sample_logprobs
        if target_prompt_logprobs is not None:
            body["target_prompt_logprobs"] = target_prompt_logprobs.to_wire()
        if prompt_alt_tokens_k:
            body["prompt_alt_tokens_k"] = prompt_alt_tokens_k
        if record_stability_info or self._record_stability_info:
            body["record_stability_info"] = True
        return body

    def _stream_body(
        self,
        prompt: ModelInput | Sequence[int],
        num_samples: int,
        sampling_params: SamplingParams | None,
        scores: StreamScores,
    ) -> dict[str, Any]:
        if not self.fleet_model_id:
            raise ConfigurationError("streaming requires fleet_model_id; recreate the sampler")
        if self._record_stability_info:
            raise ConfigurationError("stability recording requires sample() or sample_async()")
        return generate_body(self.fleet_model_id, prompt, num_samples, sampling_params, scores)

    def sample_stream(
        self,
        prompt: ModelInput | Sequence[int],
        num_samples: int = 1,
        sampling_params: SamplingParams | None = None,
        *,
        topk_prompt_logprobs: int = 0,
        topk_sample_logprobs: int = 0,
        target_prompt_logprobs: TensorData | None = None,
    ) -> Generator[SampleStreamEvent, None, None]:
        """Stream text token IDs and aligned logprobs, with one finish per index.

        Pass topk_sample_logprobs to receive topk_logprobs for each delta.
        The first event across all sequences carries topk_prompt_logprobs
        and target_prompt_logprobs when requested. Target IDs use the same
        dense or CSR int64 shape [len(prompt) - 1, K] as sample(), with -1
        for skipped cells. All three options can be combined.

        Consume through normal exhaustion before training on the result. An error
        or premature EOF raises APIError without replaying the generation. Call
        close() if stopping early.
        """
        scores = StreamScores(
            topk_prompt_logprobs, topk_sample_logprobs, deepcopy(target_prompt_logprobs)
        )
        body = self._stream_body(prompt, num_samples, sampling_params, scores)
        with self._service.transport.generate(
            self._service.config.sample_base_url, self.sampling_session_id, body
        ) as response:
            stream = GenerateStream(response, num_samples, scores, len(body["input_ids"]))
            lines = response.iter_lines()
            for line in lines:
                yield from stream.feed(line)
                if stream.done:
                    # Drain the HTTP/1.1 chunked EOF (0\r\n\r\n) so httpcore/h11
                    # marks the response complete and returns the socket to the
                    # keep-alive pool instead of tearing down TCP on every turn.
                    try:
                        for _ in lines:
                            pass
                    except httpx.HTTPError:
                        log.debug("post-[DONE] stream drain ended early", exc_info=True)
                    return
            raise APIConnectionError(
                "stream ended before [DONE]",
                path="/generate",
                request_id=stream.request_id,
            )

    async def sample_stream_async(
        self,
        prompt: ModelInput | Sequence[int],
        num_samples: int = 1,
        sampling_params: SamplingParams | None = None,
        *,
        topk_prompt_logprobs: int = 0,
        topk_sample_logprobs: int = 0,
        target_prompt_logprobs: TensorData | None = None,
    ) -> AsyncGenerator[SampleStreamEvent, None]:
        """Use async for directly. Call aclose() on early exit; see sample_stream."""
        scores = StreamScores(
            topk_prompt_logprobs, topk_sample_logprobs, deepcopy(target_prompt_logprobs)
        )
        body = self._stream_body(prompt, num_samples, sampling_params, scores)
        async with self._service.async_transport.generate_async(
            self._service.config.sample_base_url, self.sampling_session_id, body
        ) as response:
            stream = GenerateStream(response, num_samples, scores, len(body["input_ids"]))
            lines = response.aiter_lines()
            async for line in lines:
                for event in stream.feed(line):
                    yield event
                if stream.done:
                    # Drain the HTTP/1.1 chunked EOF (0\r\n\r\n) so httpcore/h11
                    # marks the response complete and returns the socket to the
                    # keep-alive pool instead of tearing down TCP on every turn.
                    try:
                        async for _ in lines:
                            pass
                    except httpx.HTTPError:
                        log.debug("post-[DONE] stream drain ended early", exc_info=True)
                    return
            raise APIConnectionError(
                "stream ended before [DONE]",
                path="/generate",
                request_id=stream.request_id,
            )

    def sample(
        self,
        prompt: ModelInput | Sequence[int],
        num_samples: int = 1,
        sampling_params: SamplingParams | None = None,
        include_prompt_logprobs: bool | None = None,
        topk_prompt_logprobs: int = 0,
        topk_sample_logprobs: int = 0,
        target_prompt_logprobs: TensorData | None = None,
        prompt_alt_tokens_k: int = 0,
        prompt_logprobs_last_n: int | None = None,
        *,
        seq_id: int | None = None,
        prompt_logprobs: bool = False,
        record_stability_info: bool = False,
    ) -> APIFuture[SampleResponse]:
        """Sample continuations for one prompt.

        Per-token logprobs for the *sampled* tokens come back unconditionally in
        ``SampledSequence.logprobs`` -- policy-gradient losses need them, so
        they are not behind a flag. Everything about the *prompt* costs extra
        compute, so it is opt-in through the parameters below.

        Args:
            prompt: a :class:`~mind_recursive.types.ModelInput`, or token ids.
            num_samples: Number of continuations. Each is submitted independently
                and collected in input order. A supplied seed advances by one per slot.
            sampling_params: decoding parameters; defaults are used if omitted.
            include_prompt_logprobs: Tinker's spelling of ``prompt_logprobs``.
                Passing one spelling is enough; giving both with conflicting
                values raises locally.
            seq_id: sequence index within the sampling session. Multi-turn
                callers pass a distinct one per turn so the request id is
                deterministic and a retry cannot be mistaken for a new turn.
                Omitted, the sampler allocates the next one (0, 1, 2, ...);
                the server requires one on every request.
            prompt_logprobs: score the prompt tokens too, returned in
                ``SampleResponse.prompt_logprobs``.
            prompt_logprobs_last_n: score only the last N prompt tokens;
                earlier entries come back as ``None``. The prefix before them
                can then be served from the server's prefix cache, so scoring a
                short suffix of a long prompt costs about what the suffix costs.
                Requires ``prompt_logprobs``; must be between 1 and
                ``len(prompt) - 1``.
            topk_prompt_logprobs: return the top-k at each prompt position.
            topk_sample_logprobs: return the top-k at each sampled position, in
                ``SampledSequence.topk_logprobs``. Distillation against a
                teacher's distribution is the case that wants this.
            target_prompt_logprobs: token ids to score at chosen prompt
                positions, as an int64 tensor of shape ``[len(prompt) - 1, K]``:
                cell ``[i, j]`` is scored at prompt position ``i + 1``, since
                position 0 has no preceding context. ``-1`` requests nothing.
                May be sparse CSR, in which case only the listed cells are sent
                and returned. Pair it with ``max_tokens=1`` to make the request
                a pure prefill scoring pass.
            prompt_alt_tokens_k: draw this many alternative tokens at every
                prompt position after the first, at the request's temperature,
                within the same prefill.
            record_stability_info: have the server record per-sequence
                stability information, referenced later by ``sequence_id``
                (``stable_reinforce``).

        Returns:
            A future resolving to :class:`~mind_recursive.types.SampleResponse`.
            For multiple samples, its request_id identifies the local group.

        Raises:
            PartialSamplingError: On result(), some samples failed. Inspect
                ``exc.partial_response.sequences``, ``exc.successful_indices`` and
                ``exc.failures`` for the complete samples and per-slot errors.
            RequestFailedError: All samples failed during execution.
        """
        body = self._sample_body(
            prompt,
            num_samples,
            sampling_params,
            include_prompt_logprobs,
            topk_prompt_logprobs,
            topk_sample_logprobs,
            target_prompt_logprobs,
            prompt_alt_tokens_k,
            prompt_logprobs_last_n,
            seq_id,
            prompt_logprobs,
            record_stability_info,
        )
        if num_samples == 1 and self._service._sampling_slots is None:
            return self._submit_sample(body)

        if num_samples == 1:
            # Keep the real server ID and submission errors on the sync call.
            # Poll in the background so queued calls progress before result().
            submitted: Future[str] = Future()
            job = self._service._schedule_sampling(self._draw, body, submitted)

            def on_done(done: Future[SampleResponse]) -> None:
                if not submitted.done():
                    if done.cancelled():
                        submitted.set_exception(SessionClosedError("sampling cancelled on client close"))
                    else:
                        submitted.set_exception(done.exception() or RuntimeError("no request ID"))

            job.add_done_callback(on_done)
            return _SampleFuture(submitted.result(), job)

        group_id = f"sample-group:{self.sampling_session_id}:{body['seq_id']}"
        return _SampleFuture(group_id, self._service._schedule_sampling(self._draw_group, body))

    def _submit_sample(self, body: dict[str, Any]) -> APIFuture[SampleResponse]:
        payload = self._service._post_json(
            P.PATH_ASAMPLE,
            body,
            pool="train",
            base_url=self._service.config.sample_base_url,
        )
        request_id = payload.get("request_id")
        if not request_id:
            raise ConfigurationError(f"asample returned no request_id: {payload!r}")
        return APIFuture(
            str(request_id),
            # Poll the future on the plane that produced it, not on /train.
            self._service.resolver(
                base_url=self._service.config.sample_base_url,
                accept=P.PROTO_CONTENT_TYPE,
                operation="asample",
            ),
            P.parse_sample_response,
        )

    async def sample_async(
        self,
        prompt: ModelInput | Sequence[int],
        num_samples: int = 1,
        sampling_params: SamplingParams | None = None,
        include_prompt_logprobs: bool | None = None,
        topk_prompt_logprobs: int = 0,
        topk_sample_logprobs: int = 0,
        target_prompt_logprobs: TensorData | None = None,
        prompt_alt_tokens_k: int = 0,
        prompt_logprobs_last_n: int | None = None,
        *,
        seq_id: int | None = None,
        prompt_logprobs: bool = False,
        record_stability_info: bool = False,
    ) -> SampleResponse:
        """Async twin of :meth:`sample`, including its PartialSamplingError contract."""
        body = self._sample_body(
            prompt,
            num_samples,
            sampling_params,
            include_prompt_logprobs,
            topk_prompt_logprobs,
            topk_sample_logprobs,
            target_prompt_logprobs,
            prompt_alt_tokens_k,
            prompt_logprobs_last_n,
            seq_id,
            prompt_logprobs,
            record_stability_info,
        )
        draw = self._draw if num_samples == 1 else self._draw_group
        if self._service._sampling_slots is None:
            return await draw(body)
        return await asyncio.wrap_future(self._service._schedule_sampling(draw, body))

    async def _draw_group(self, body: dict[str, Any]) -> SampleResponse:
        results = await asyncio.gather(
            *(self._draw(_child_body(body, i)) for i in range(body["num_samples"])),
            return_exceptions=True,
        )
        return _merge_samples(results)

    async def _draw(
        self, body: dict[str, Any], submitted: Future[str] | None = None
    ) -> SampleResponse:
        slots = self._service._sampling_slots
        if slots is None:
            return await self._sample_one_async(body, submitted)
        async with slots:
            return await self._sample_one_async(body, submitted)

    async def _sample_one_async(
        self, body: dict[str, Any], submitted: Future[str] | None
    ) -> SampleResponse:
        payload = await self._service._apost_json(
            P.PATH_ASAMPLE,
            body,
            pool="train",
            base_url=self._service.config.sample_base_url,
        )
        request_id = payload.get("request_id")
        if not request_id:
            raise ConfigurationError(f"asample returned no request_id: {payload!r}")
        if submitted is not None:
            submitted.set_result(str(request_id))
        return await self._service.async_resolver(
            base_url=self._service.config.sample_base_url,
            accept=P.PROTO_CONTENT_TYPE,
            operation="asample",
        ).resolve(request_id, timeout=None, parse=P.parse_sample_response)

    async def compute_logprobs_async(
        self,
        prompt: ModelInput | Sequence[int],
        prompt_logprobs_last_n: int | None = None,
    ) -> list[float] | None:
        """Async twin of :meth:`compute_logprobs`."""
        response = await self.sample_async(
            prompt,
            num_samples=1,
            sampling_params=SamplingParams(max_tokens=1),
            include_prompt_logprobs=True,
            prompt_logprobs_last_n=prompt_logprobs_last_n,
        )
        return response.prompt_logprobs

    async def get_base_model_async(self) -> str | None:
        """Deprecated in 0.3.13. Use get_base_model() without await."""
        warnings.warn(
            "get_base_model_async() will be removed in 0.4.0; use get_base_model() without await",
            FutureWarning, stacklevel=2,
        )
        return self.get_base_model()

    def compute_logprobs(
        self,
        prompt: ModelInput | Sequence[int],
        prompt_logprobs_last_n: int | None = None,
    ) -> APIFuture[list[float] | None]:
        """Score the prompt tokens, Tinker-style.

        This is a thin shell over :meth:`sample`: one prefill with
        ``max_tokens=1`` and ``prompt_logprobs=True``, reshaping the response
        to the prompt logprobs. It does not add a second wire endpoint.

        Args:
            prompt: a :class:`~mind_recursive.types.ModelInput`, or token ids.
            prompt_logprobs_last_n: score only the last N prompt tokens; earlier
                entries come back as ``None``. Must be between 1 and
                ``len(prompt) - 1``.

        Returns:
            A future resolving to the per-token prompt logprobs.
        """
        future = self.sample(
            prompt,
            num_samples=1,
            sampling_params=SamplingParams(max_tokens=1),
            include_prompt_logprobs=True,
            prompt_logprobs_last_n=prompt_logprobs_last_n,
        )
        return future.map(lambda response: response.prompt_logprobs)

    def get_base_model(self) -> str | None:
        """The base model name resolved by the server or passed to ``create_sampler``."""
        return self._base_model

    def result(self, timeout: float | None = None) -> Sampler:
        """Tinker-style future compatibility: return this sampler.

        ``ServiceClient.create_sampling_client`` returns a sampler directly;
        upstream returns a future of one. Creation already blocked by the time
        this object exists, so ``.result()`` is the identity here.
        """
        return self

    def __repr__(self) -> str:
        target = self._model_path or self._base_model or self._kind
        return f"<Sampler {self._sampling_session_id} ({target})>"


def _encode_model_input(model_input: ModelInput) -> dict[str, Any]:
    """JSON encoding of a ``ModelInput`` for the sampling request.

    Sampling requests are JSON (only ``forward_backward`` is protobuf), so
    chunks are serialised as objects here rather than packed bytes.
    """
    from .types import DmelChunk, EncodedTextChunk, ImageChunk

    chunks: list[dict[str, Any]] = []
    for chunk in model_input.chunks:
        if isinstance(chunk, EncodedTextChunk):
            chunks.append({"type": "encoded_text", "tokens": list(chunk.tokens)})
        elif isinstance(chunk, ImageChunk):
            import base64

            entry: dict[str, Any] = {
                "type": "image",
                "data": base64.b64encode(chunk.data).decode("ascii"),
                "format": chunk.format,
            }
            if chunk.expected_tokens is not None:
                entry["expected_tokens"] = chunk.expected_tokens
            chunks.append(entry)
        elif isinstance(chunk, DmelChunk):
            import base64

            chunks.append(
                {"type": "dmel", "dmel": base64.b64encode(chunk.dmel).decode("ascii")}
            )
        else:
            raise ValueError(f"unsupported chunk type: {type(chunk).__name__}")
    return {"chunks": chunks}
