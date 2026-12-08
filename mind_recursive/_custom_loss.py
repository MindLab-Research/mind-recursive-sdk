"""Client-side differentiation over target-token log probabilities.

MinT normalizes optimizer gradients by the accumulated weight mass. The
importance-sampling surrogate uses positive weights with total mass one and
puts the signed custom derivative in advantages. At the unchanged forward
parameters its ratio is one, so the resulting parameter gradient is the
gradient of the callback's scalar, including its chosen sum/mean reduction.
"""

from __future__ import annotations

import math
from typing import Any, Callable

import numpy as np

from ._errors import FutureTimeoutError
from ._futures import _MappedFuture
from .types import CustomLossFn, Datum, ForwardBackwardOutput


def prepare(data: list[Datum], loss_fn: CustomLossFn) -> list[Datum]:
    """Validate the callback contract before submitting a forward request."""
    if not data:
        raise ValueError("forward_backward_custom needs at least one datum")
    if not callable(loss_fn):
        raise TypeError("loss_fn must be a callable returning (scalar_tensor, metrics)")
    try:
        import torch  # noqa: F401 -- optional until a custom loss is requested
    except ImportError as exc:
        raise ImportError(
            "Custom losses require PyTorch; install 'mind-recursive[custom-loss]'"
        ) from exc
    result = []
    for index, datum in enumerate(data):
        target = datum.loss_fn_inputs.get("target_tokens")
        if target is None:
            raise ValueError(f"datum[{index}] needs target_tokens")
        if target.dtype != "int64":
            raise ValueError(f"datum[{index}].target_tokens must use int64 token IDs")
        values = target.to_numpy()
        if values.ndim != 1 or not values.size:
            raise ValueError(
                f"datum[{index}].target_tokens must have non-empty shape [L]; "
                "the MinT importance-sampling surrogate does not support [L, K] targets"
            )
        result.append(Datum(
            model_input=datum.model_input,
            loss_fn_inputs={
                "target_tokens": target,
                "weights": np.ones(values.shape, dtype=np.float32),
            },
        ))
    return result


def differentiate(
    data: list[Datum], loss_fn: CustomLossFn, forward: ForwardBackwardOutput
) -> tuple[list[Datum], float, dict[str, float]]:
    """Build a unit-mass IS surrogate for one complete callback batch."""
    import torch

    if len(forward.loss_fn_outputs) != len(data):
        raise ValueError("custom forward must return one logprobs tensor per datum")
    logprobs = []
    for index, (datum, output) in enumerate(zip(data, forward.loss_fn_outputs, strict=True)):
        tensor = output.get("logprobs")
        if tensor is None:
            raise ValueError(f"custom forward omitted logprobs for datum[{index}]")
        values = tensor.to_numpy()
        expected = datum.loss_fn_inputs["target_tokens"].to_numpy().shape
        if values.shape != expected or not np.isfinite(values).all():
            raise ValueError(f"datum[{index}] logprobs must be finite with shape {expected}")
        logprobs.append(torch.tensor(values, dtype=torch.float32, requires_grad=True))

    # Callbacks must remain differentiable even inside a caller's no_grad scope.
    with torch.enable_grad():
        returned = loss_fn(data, logprobs)
        if not isinstance(returned, tuple) or len(returned) != 2:
            raise TypeError("custom loss must return (scalar_tensor, metrics_dict)")
        loss, raw_metrics = returned
        if not isinstance(loss, torch.Tensor) or loss.ndim != 0 or not loss.is_floating_point():
            raise ValueError("custom loss must be a floating-point scalar Tensor with shape []")
        if not loss.requires_grad or not torch.isfinite(loss).item():
            raise ValueError("custom loss must be finite and differentiable from logprobs")
        if not isinstance(raw_metrics, dict):
            raise TypeError("custom loss metrics must be a dict[str, float]")
        metrics = {}
        for name, value in raw_metrics.items():
            if not isinstance(name, str):
                raise TypeError("custom loss metric names must be strings")
            number = float(value)
            if not math.isfinite(number):
                raise ValueError(f"custom loss metric {name!r} must be finite")
            metrics[name] = number
        grads = torch.autograd.grad(loss, logprobs, allow_unused=True)
    if all(grad is None for grad in grads):
        raise ValueError("custom loss is disconnected from every supplied logprobs tensor")

    count = sum(lp.numel() for lp in logprobs)
    # Sum over ALL positions, including zero-gradient/prompt positions, so
    # signed derivatives cannot cancel or change the optimizer denominator.
    unit_weight = np.float32(1.0 / count)
    backward = []
    for index, (datum, lp, grad) in enumerate(zip(data, logprobs, grads, strict=True)):
        if grad is None:
            grad = torch.zeros_like(lp)
        advantages = -grad.detach().cpu().numpy() / unit_weight
        if not np.isfinite(advantages).all():
            raise ValueError(f"custom loss gradient for datum[{index}] must be finite in float32")
        backward.append(Datum(
            model_input=datum.model_input,
            loss_fn_inputs={
                "target_tokens": datum.loss_fn_inputs["target_tokens"],
                "weights": np.full(lp.shape, unit_weight, dtype=np.float32),
                "logprobs": lp.detach().cpu().numpy(),
                "advantages": advantages,
            },
        ))
    return backward, float(loss.detach().item()), metrics


def finish(
    output: ForwardBackwardOutput, loss: float, metrics: dict[str, float]
) -> ForwardBackwardOutput:
    """Keep server diagnostics, but report the callback's actual loss."""
    combined = dict(output.metrics)
    if "loss:sum" in combined:
        combined["surrogate_loss:sum"] = combined["loss:sum"]
    combined.update(metrics)
    combined["loss:sum"] = loss
    combined["loss:mean"] = loss
    return ForwardBackwardOutput(
        loss_fn_output_type=output.loss_fn_output_type,
        loss_fn_outputs=output.loss_fn_outputs,
        metrics=combined,
    )


class CustomLossFuture(_MappedFuture[ForwardBackwardOutput, ForwardBackwardOutput]):
    """Map a single or chunked backward future without re-running a callback."""

    def __init__(
        self, parent: Any, loss: float, metrics: dict[str, float],
        on_error: Callable[[Exception], None],
    ) -> None:
        super().__init__(parent, lambda output: finish(output, loss, metrics))
        self._on_error = on_error

    def result(self, timeout: float | None = None) -> ForwardBackwardOutput:
        try:
            return super().result(timeout)
        except FutureTimeoutError:
            raise
        except Exception as exc:
            self._on_error(exc)
            raise
