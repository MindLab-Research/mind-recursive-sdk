"""Compare real SDK/protobuf custom backward gradients with direct autograd."""

from __future__ import annotations

import asyncio
import importlib.util
from pathlib import Path
import threading

import numpy as np
import pytest

torch = pytest.importorskip("torch")
import torch.nn.functional as F

import mind_recursive as mr
from mind_recursive._proto import schema as S
from mind_recursive._proto.codec import iter_fields
from mind_recursive._proto.decode import decode_tensor
from tests.fake_relay import FakeRelay, build_async_service, build_service

TRAIN = "/api/mindrsi/v1/train"


def _decode_request(body):
    fields = list(iter_fields(body))
    datums = []
    for num, _, value in fields:
        if num != S.ForwardBackwardRequest.DATA:
            continue
        tokens, inputs = [], {}
        for key, _, raw in iter_fields(value):
            if key == S.Datum.MODEL_INPUT:
                for chunk_key, _, chunk in iter_fields(raw):
                    if chunk_key == S.Chunk.ENCODED_TEXT:
                        encoded = next(v for n, _, v in iter_fields(chunk) if n == 1)
                        tokens.extend(np.frombuffer(encoded, dtype=np.int32).tolist())
            if key == S.Datum.LOSS_FN_INPUTS:
                entry = {n: v for n, _, v in iter_fields(raw)}
                inputs[entry[1].decode()] = decode_tensor(entry[2]).to_numpy().copy()
        datums.append((tokens, inputs))
    return (
        next(v.decode() for n, _, v in fields if n == S.ForwardBackwardRequest.LOSS_FN),
        any(n == S.ForwardBackwardRequest.FORWARD_ONLY and v for n, _, v in fields),
        datums,
    )


class TinyTrainer:
    """A differentiable toy model with MinT's weight-mass optimizer scaling."""

    def __init__(self):
        self.weight = torch.nn.Parameter(torch.sin(torch.arange(256).reshape(16, 16).float()))
        self.mass = 0.0
        self.calls = []

    def logprobs(self, tokens, targets, weight=None):
        logits = (self.weight if weight is None else weight)[torch.tensor(tokens)]
        return logits.log_softmax(-1).gather(-1, torch.as_tensor(targets)[:, None]).squeeze(-1)

    @torch.enable_grad()
    def forward_backward(self, body):
        name, forward_only, datums = _decode_request(body)
        self.calls.append((name, forward_only, datums))
        losses, logprobs, mass = [], [], 0.0
        for tokens, inputs in datums:
            lp = self.logprobs(tokens, inputs["target_tokens"])
            weights = torch.from_numpy(inputs["weights"])
            if name == "cross_entropy":
                loss = -(lp * weights).sum()
            else:
                assert name == "importance_sampling"
                ratio = (lp - torch.from_numpy(inputs["logprobs"])).clamp(-20, 20).exp()
                loss = -(ratio * torch.from_numpy(inputs["advantages"]) * weights).sum()
            losses.append(loss)
            logprobs.append(lp.detach().tolist())
            mass += float(weights.sum())
        total = torch.stack(losses).sum()
        if not forward_only:
            total.backward()
            if mass > 0:
                self.mass += mass
        return {"loss:sum": total.detach().item(), "num_tokens:sum": sum(map(len, logprobs))}, logprobs

    def optim_step(self):
        with torch.no_grad():
            self.weight -= 0.1 * self.weight.grad / (self.mass if self.mass > 0 else 1.0)
        self.weight.grad = None
        self.mass = 0.0


def _pair():
    return [
        mr.Datum(model_input=mr.ModelInput.from_ints([1, 2, 3]), loss_fn_inputs={
            "target_tokens": [2, 3, 4], "weights": [0., 1., 1.],
            "reference_logprobs": [-1., -2., -3.],
        }),
        mr.Datum(model_input=mr.ModelInput.from_ints([1, 2, 5, 6]), loss_fn_inputs={
            "target_tokens": [2, 5, 6, 7], "weights": [0., 1., 1., 1.],
        }),
    ]


def _dpo_recipe():
    path = Path(__file__).resolve().parents[1] / "recipes/05_dpo.py"
    spec = importlib.util.spec_from_file_location("recipe_dpo", path)
    module = importlib.util.module_from_spec(spec)
    import sys
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("chunked", [False, True])
@pytest.mark.parametrize("json_response", [False, True])
@pytest.mark.parametrize("pairs", [1, 2])
def test_dpo_gradients_and_optimizer_match_direct_autograd(chunked, json_response, pairs):
    relay = FakeRelay(training_model=TinyTrainer(), training_response_json=json_response)
    if chunked:
        relay.client_config["fwdbwd_max_chunk_len"] = 4
    model, data = relay.training_model, _pair() * pairs
    original = model.weight.detach().clone()
    reference = [
        model.logprobs(d.model_input.to_ints(), d.loss_fn_inputs["target_tokens"].to_numpy())
        .detach().numpy() + offset
        for d, offset in zip(data, [0.2, -0.1, -0.05, 0.4])
    ]
    expected_weight = original.clone().requires_grad_()
    sums = [
        ((model.logprobs(d.model_input.to_ints(), d.loss_fn_inputs["target_tokens"].to_numpy(), expected_weight)
          - torch.tensor(ref)) * torch.tensor(d.loss_fn_inputs["weights"].data)).sum()
        for d, ref in zip(data, reference)
    ]
    expected_loss = -F.logsigmoid(0.1 * (
        torch.stack(sums[::2]) - torch.stack(sums[1::2])
    )).mean()
    expected_loss.backward()
    callback = _dpo_recipe().make_dpo_loss(reference)
    calls = []

    def dpo(batch, lp):
        assert batch == data
        assert "reference_logprobs" in batch[0].loss_fn_inputs
        assert [tuple(t.shape) for t in lp] == [(3,), (4,)] * pairs
        assert all(t.requires_grad and t.is_leaf for t in lp)
        calls.append(1)
        return callback(batch, lp)

    with build_service(relay) as service:
        trainer = service.create_lora_trainer(base_model="toy")
        future = trainer.forward_backward_custom(data, dpo)
        assert isinstance(future, mr.APIFuture)
        assert not future.done()
        result = future.result()
        assert future.result() is result and len(calls) == 1
        assert future.done()
        assert future.map(lambda value: value.loss).result() == result.loss
        assert result.loss == pytest.approx(expected_loss.item())
        assert result.metrics["loss:sum"] == result.loss
        assert "surrogate_loss:sum" in result.metrics
        torch.testing.assert_close(model.weight.grad / model.mass, expected_weight.grad)
        trainer.optim_step().result()
        torch.testing.assert_close(model.weight, original - 0.1 * expected_weight.grad)
    forward = [call for call in model.calls if call[1]]
    backward = [call for call in model.calls if not call[1]]
    assert len(forward) == len(backward) == (2 * pairs if chunked else 1)
    assert all(set(inputs) == {"weights", "target_tokens"}
               for _, _, rows in forward for _, inputs in rows)
    assert sum(float(inputs["weights"].sum()) for _, _, rows in backward for _, inputs in rows) == pytest.approx(1.)


@pytest.mark.asyncio
async def test_native_async_custom_loss_matches_autograd():
    relay = FakeRelay(training_model=TinyTrainer())
    relay.client_config["fwdbwd_max_chunk_len"] = 4
    service = build_async_service(relay)
    trainer = await service.create_lora_trainer_async(base_model="toy")
    data = _pair()
    weight = relay.training_model.weight.detach().clone().requires_grad_()
    expected_loss = sum(
        relay.training_model.logprobs(d.model_input.to_ints(), d.loss_fn_inputs["target_tokens"].data, weight).square().sum()
        for d in data
    )
    expected_loss.backward()
    result = await trainer.forward_backward_custom_async(
        data, lambda _, lp: (sum(t.square().sum() for t in lp), {})
    )
    assert result.loss == pytest.approx(expected_loss.item())
    model = relay.training_model
    torch.testing.assert_close(model.weight.grad / model.mass, weight.grad)
    await trainer.optim_step_async()
    await service.aclose()


@pytest.mark.parametrize("bad_loss", [
    lambda _, lp: (lp[0], {}),
    lambda _, lp: (lp[0].sum().item(), {}),
    lambda _, lp: (lp[0].sum().detach(), {}),
    lambda _, lp: (lp[0].sum() * float("nan"), {}),
    lambda _, lp: (torch.tensor(1., requires_grad=True), {}),
    lambda _, lp: (torch.sqrt(lp[0].sum() * 0), {}),
    lambda _, lp: (lp[0].sum(), {"bad": float("inf")}),
])
def test_bad_callbacks_never_submit_backward(bad_loss):
    relay = FakeRelay(training_model=TinyTrainer())
    with build_service(relay) as service:
        trainer = service.create_lora_trainer(base_model="toy")
        with pytest.raises((ValueError, TypeError)):
            trainer.forward_backward_custom(_pair(), bad_loss)
        assert all(forward_only for _, forward_only, _ in relay.training_model.calls)
        assert relay.training_model.weight.grad is None
        # A callback error before backward has not changed model state.
        trainer.forward(_pair()).result()


def test_missing_logprobs_fails_before_backward():
    relay = FakeRelay()
    with build_service(relay) as service:
        trainer = service.create_lora_trainer(base_model="toy")
        with pytest.raises(ValueError, match="one logprobs"):
            trainer.forward_backward_custom(_pair(), lambda _, lp: (lp[0].sum(), {}))
        assert relay.count(f"{TRAIN}/forward_backward") == 1


def test_weights_are_not_implicitly_applied_and_unused_rows_have_zero_gradient():
    relay = FakeRelay(training_model=TinyTrainer())
    with build_service(relay) as service:
        trainer = service.create_lora_trainer(base_model="toy")
        with torch.no_grad():
            trainer.forward_backward_custom(_pair(), lambda _, lp: (-lp[0].sum(), {})).result()
        backward = relay.training_model.calls[-1][2]
        np.testing.assert_allclose(backward[1][1]["advantages"], 0)
        assert backward[0][1]["advantages"][0] != 0  # callback chose to train prompt too


def test_concurrent_optimizer_cannot_update_between_custom_passes():
    relay = FakeRelay(training_model=TinyTrainer())
    with build_service(relay) as service:
        trainer = service.create_lora_trainer(base_model="toy")
        failures = []

        def loss(_, lp):
            def other_thread():
                try:
                    trainer.optim_step()
                except RuntimeError as error:
                    failures.append(str(error))
            thread = threading.Thread(target=other_thread)
            thread.start()
            thread.join(timeout=5)
            assert not thread.is_alive()
            return -lp[0].sum(), {}

        trainer.forward_backward_custom(_pair(), loss).result()
        assert len(failures) == 1 and "in progress" in failures[0]
        assert relay.count(f"{TRAIN}/optim_step") == 0


def test_bad_target_shape_is_rejected_before_network():
    relay = FakeRelay()
    with build_service(relay) as service:
        trainer = service.create_lora_trainer(base_model="toy")
        datum = mr.Datum(model_input=mr.ModelInput.from_ints([1]), loss_fn_inputs={"target_tokens": [[2, 3]]})
        with pytest.raises(ValueError, match=r"\[L, K\]"):
            trainer.forward_backward_custom([datum], lambda *_: None)
        assert relay.count(f"{TRAIN}/forward_backward") == 0


def test_failed_backward_prevents_subsequent_optimizer_updates():
    relay = FakeRelay(training_model=TinyTrainer())
    with build_service(relay) as service:
        trainer = service.create_lora_trainer(base_model="toy")
        future = trainer.forward_backward_custom(_pair(), lambda _, lp: (-lp[0].sum(), {}))
        relay._futures[future.request_id] = {
            "type": "request_failed", "error": "backward failed", "category": "user",
        }
        with pytest.raises(mr.RequestFailedError, match="backward failed"):
            future.result()
        with pytest.raises(RuntimeError, match="new trainer"):
            trainer.optim_step()
        assert relay.count(f"{TRAIN}/optim_step") == 0


@pytest.mark.asyncio
async def test_cancelled_async_backward_poisoned_and_concurrent_calls_refused(monkeypatch):
    relay = FakeRelay(training_model=TinyTrainer())
    service = build_async_service(relay)
    trainer = await service.create_lora_trainer_async(base_model="toy")
    original = trainer.forward_backward_async
    started = asyncio.Event()

    async def delayed(*args, **kwargs):
        if not kwargs.get("forward_only"):
            started.set()
            await asyncio.Event().wait()
        return await original(*args, **kwargs)

    monkeypatch.setattr(trainer, "forward_backward_async", delayed)
    task = asyncio.create_task(trainer.forward_backward_custom_async(
        _pair(), lambda _, lp: (-lp[0].sum(), {})
    ))
    await asyncio.wait_for(started.wait(), timeout=5)
    with pytest.raises(RuntimeError, match="in progress"):
        await trainer.optim_step_async()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    with pytest.raises(RuntimeError, match="new trainer"):
        await trainer.optim_step_async()
    await service.aclose()


def test_missing_optional_torch_dependency_fails_before_forward(monkeypatch):
    import builtins

    original = builtins.__import__
    def without_torch(name, *args, **kwargs):
        if name == "torch":
            raise ImportError("not installed")
        return original(name, *args, **kwargs)

    relay = FakeRelay()
    with build_service(relay) as service:
        trainer = service.create_lora_trainer(base_model="toy")
        monkeypatch.setattr(builtins, "__import__", without_torch)
        with pytest.raises(ImportError, match="custom-loss"):
            trainer.forward_backward_custom(_pair(), lambda *_: None)
        assert relay.count(f"{TRAIN}/forward_backward") == 0
