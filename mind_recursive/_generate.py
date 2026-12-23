"""Native SGLang generation for text-only RL rollouts."""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import httpx

from ._errors import APIError, ServerError
from ._stream_scores import StreamScores, target_scores, topk_block
from .types import ModelInput, SampleStreamEvent, SamplingParams


def generate_body(
    model: str,
    prompt: ModelInput | Sequence[int],
    n: int,
    sampling_params: SamplingParams | None,
    scores: StreamScores = StreamScores(),
) -> dict[str, Any]:
    ids = prompt.to_ints() if isinstance(prompt, ModelInput) else list(prompt)
    if not ids or any(type(i) is not int or not 0 <= i <= 2**31 - 1 for i in ids):
        raise ValueError("prompt must contain nonnegative int32 token IDs")
    params = (sampling_params or SamplingParams()).to_wire()
    limit = params.pop("max_tokens")
    if type(n) is not int or n < 1 or type(limit) is not int or limit < 1:
        raise ValueError("num_samples and max_tokens must be positive integers")
    params.update(n=n, max_new_tokens=limit)
    if "seed" in params:
        params["sampling_seed"] = params.pop("seed")
    if sampling_params and sampling_params.stop_tokens:
        params["stop_token_ids"] = params.pop("stop")
    return {
        "model": model,
        "input_ids": ids,
        "sampling_params": params,
        "stream": True,
        "return_logprob": True,
        **scores.request_fields(len(ids), n),
        "return_text_in_logprobs": False,
    }


@dataclass
class _Sequence:
    tokens: list[int] = field(default_factory=list)
    finished: bool = False


class GenerateStream:
    """Decode SSE with independent cumulative/delta layouts for IDs and scores."""

    def __init__(
        self, response: httpx.Response, n: int,
        scores: StreamScores = StreamScores(), prompt_length: int = 0,
    ):
        self.scores = scores
        self.prompt_length = prompt_length
        self.pending_prompt = bool(scores.prompt_k or scores.target is not None)
        self.prefill: dict[str, Any] = {}
        self.request_id = response.headers.get("X-Sampling-Request-ID")
        if response.headers.get("content-type", "").split(";")[0].strip().lower() != "text/event-stream":
            raise self.error("expected text/event-stream")
        self.sequences = [_Sequence() for _ in range(n)]
        self.lines: list[str] = []
        self.done = False

    def error(self, message: str) -> APIError:
        return APIError(message, path="/generate", request_id=self.request_id)

    def _prompt_scores(self, meta: dict, event: SampleStreamEvent) -> None:
        def rows(key: str) -> list:
            values = self.prefill.get(key, meta.get(key))
            if not isinstance(values, list) or len(values) != self.prompt_length:
                raise self.error(f"missing or misaligned {key}")
            return values

        if self.scores.prompt_k:
            event.topk_prompt_logprobs = topk_block(
                rows("input_top_logprobs"), self.scores.prompt_k, prompt=True
            )
        if self.scores.target is not None:
            event.target_prompt_logprobs = target_scores(
                rows("input_token_ids_logprobs"), self.scores.target
            )

    def feed(self, line: str) -> list[SampleStreamEvent]:
        if line.startswith("data:"):
            self.lines.append(line[5:].lstrip(" "))
        if line or not self.lines:
            return []
        data = "\n".join(self.lines).strip()
        self.lines.clear()
        if data == "[DONE]":
            if not all(seq.finished for seq in self.sequences):
                raise self.error("missing sequence finish before [DONE]")
            self.done = True
            return []
        try:
            frame = json.loads(data)
        except ValueError as exc:
            raise self.error("invalid generation JSON") from exc
        if not isinstance(frame, dict):
            raise self.error("generation failed upstream")
        if "error" in frame:
            detail = frame["error"]
            message = (
                f"generation failed upstream: {detail.strip()}"
                if isinstance(detail, str) and detail.strip()
                else "generation failed upstream"
            )
            if frame.get("category") == "server":
                raise ServerError(
                    message,
                    category="server",
                    path="/generate",
                    request_id=self.request_id,
                )
            raise self.error(message)
        index = frame.get("index", 0 if len(self.sequences) == 1 else None)
        if type(index) is not int or not 0 <= index < len(self.sequences):
            raise self.error("invalid sequence index")
        seq = self.sequences[index]
        meta = frame.get("meta_info")
        if seq.finished or not isinstance(meta, dict):
            raise self.error("unexpected generation frame")
        offset = len(seq.tokens)
        total = meta.get("completion_tokens")
        if type(total) is not int or total < offset:
            raise self.error("invalid completion token count")
        reason = meta.get("finish_reason")
        if reason is not None and (
            not isinstance(reason, dict) or reason.get("type") not in ("stop", "length")
        ):
            raise self.error("generation aborted or unknown finish reason")

        def added(values: Any, *, ids: bool) -> list:
            if not isinstance(values, list):
                raise self.error("missing token IDs or logprobs")
            if len(values) == total:
                if ids and values[:offset] != seq.tokens:
                    raise self.error("generated prefix changed")
                return values[offset:]
            if len(values) == total - offset:
                return values
            raise self.error("generation count mismatch")

        tokens = added(frame.get("output_ids", []), ids=True)
        rows = added(meta.get("output_token_logprobs", []), ids=False)
        scores = []
        for token, row in zip(tokens, rows, strict=True):
            if (type(token) is not int or not 0 <= token <= 2**31 - 1
                    or not isinstance(row, list) or len(row) < 2
                    or type(row[1]) is not int or row[1] != token
                    or type(row[0]) not in (float, int) or not math.isfinite(row[0])):
                raise self.error("invalid or misaligned generation logprobs")
            scores.append(float(row[0]))
        events = []
        if tokens:
            seq.tokens.extend(tokens)
            events.append(SampleStreamEvent(
                "delta", index, offset, tokens, scores, request_id=self.request_id
            ))
        if reason is not None:
            seq.finished = True
            events.append(SampleStreamEvent(
                "finish", index, total, stop_reason=reason["type"], request_id=self.request_id
            ))
        try:
            if tokens and self.scores.sample_k:
                top = added(meta.get("output_top_logprobs"), ids=False)
                events[0].topk_logprobs = topk_block(top, self.scores.sample_k)
            if self.pending_prompt:
                if events:
                    self._prompt_scores(meta, events[0])
                    self.pending_prompt = False
                    self.prefill.clear()
                else:
                    # A prefill-only frame can precede the first generated token.
                    for key in ("input_top_logprobs", "input_token_ids_logprobs"):
                        if meta.get(key):
                            self.prefill[key] = meta[key]
        except ValueError as exc:
            raise self.error(str(exc)) from exc
        return events
