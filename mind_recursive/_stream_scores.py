"""Map optional sampler scores to and from SGLang's shared candidate lists."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from itertools import pairwise
from typing import Any

import numpy as np

from .types import TensorData, TopkLogprobs


def _row_offsets(target: TensorData, length: int) -> list[int] | range:
    shape = target.shape
    if (target.dtype != "int64" or not shape or len(shape) != 2
            or any(type(d) is not int or not 0 <= d < 2**31 for d in shape)
            or shape[0] != length - 1 or shape[1] == 0):
        raise ValueError("target_prompt_logprobs requires int64 shape [len(prompt) - 1, K]")
    rows, width = shape
    size = target.data.size
    if not target.is_sparse:
        if rows * width != size:
            raise ValueError("target_prompt_logprobs data size does not match shape")
        return range(0, size + 1, width)

    offsets, cols = target.sparse_crow_indices, target.sparse_col_indices
    if (offsets is None or cols is None or len(offsets) != length or len(cols) != size
            or offsets[0] != 0 or offsets[-1] != size
            or any(type(i) is not int or not 0 <= i <= size for i in offsets)
            or any(type(i) is not int or not 0 <= i < width for i in cols)):
        raise ValueError("invalid target_prompt_logprobs CSR indices")
    for start, end in pairwise(offsets):
        if start > end or any(cols[i] >= cols[i + 1] for i in range(start, end - 1)):
            raise ValueError("target_prompt_logprobs requires ordered CSR rows and increasing columns")
    return offsets


@dataclass(frozen=True)
class StreamScores:
    prompt_k: int = 0
    sample_k: int = 0
    target: TensorData | None = None

    def request_fields(self, length: int, n: int) -> dict[str, Any]:
        for name, k in (("topk_prompt_logprobs", self.prompt_k),
                        ("topk_sample_logprobs", self.sample_k)):
            if type(k) is not int or not 0 <= k < 2**31:
                raise ValueError(f"{name} must be a nonnegative int32")
        fields: dict[str, Any] = {
            "logprob_start_len": 0 if self.prompt_k or self.target is not None else -1,
        }
        if k := max(self.prompt_k, self.sample_k):
            fields["top_logprobs_num"] = k
        if self.target is not None:
            if not isinstance(self.target, TensorData):
                raise ValueError("target_prompt_logprobs must be TensorData")
            _row_offsets(self.target, length)
            ids = np.unique(self.target.data)
            if not ids.size or ids[0] < -1 or ids[-1] < 0 or ids[-1] >= 2**31:
                raise ValueError("target_prompt_logprobs requires token IDs or -1 and at least one ID")
            ids = ids[ids >= 0]
            # Same 32 MiB target score budget as Fleet asample, 64 bytes per tuple.
            if length * len(ids) * n > (32 << 20) // 64:
                raise ValueError("target_prompt_logprobs exceeds the target score budget")
            fields["token_ids_logprob"] = ids.tolist()
        return fields


def _candidates(row: Any) -> dict[int, float]:
    if not isinstance(row, list):
        raise ValueError("missing candidate scores")
    result = {}
    for entry in row:
        if not isinstance(entry, list) or len(entry) < 2:
            raise ValueError("invalid candidate entry")
        score, token = entry[:2]
        if score == "-inf":
            score = -math.inf
        if (type(token) is not int or not 0 <= token < 2**31 or token in result
                or type(score) not in (float, int) or not -math.inf <= score < math.inf):
            raise ValueError("invalid candidate ID or logprob")
        result[token] = float(score)
    return result


def topk_block(rows: list, k: int, *, prompt: bool = False) -> TopkLogprobs:
    block = TopkLogprobs(k=k, length=len(rows))
    for i, row in enumerate(rows):
        if prompt and i == 0:
            # Match the unscored first row of the sample() protobuf.
            block.token_ids.extend([0] * k)
            block.logprobs.extend([-99999.0] * k)
            continue
        if not isinstance(row, list) or len(row) < k:
            raise ValueError("incomplete top-k scores")
        candidates = _candidates(row[:k])
        block.token_ids.extend(candidates)
        block.logprobs.extend(candidates.values())
    return block


def target_scores(rows: list, target: TensorData) -> TensorData:
    offsets = _row_offsets(target, len(rows))
    tokens = target.data.ravel()
    scores = np.zeros(tokens.size, dtype=np.float32)
    for i, (start, end) in enumerate(pairwise(offsets)):
        # Row i predicts prompt token i+1. Skipped rows need no scores.
        candidates = None
        for j in range(start, end):
            token = int(tokens[j])
            if token == -1:
                continue
            if candidates is None:
                candidates = _candidates(rows[i + 1])
            if token not in candidates:
                raise ValueError("requested target token logprob missing")
            scores[j] = candidates[token]
    return replace(target, dtype="float32", data=scores)
