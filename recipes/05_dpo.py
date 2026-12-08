#!/usr/bin/env python
"""DPO: frozen reference scores + a pairwise callback + the custom-loss SDK API.

Install ``mind-recursive[recipes,custom-loss]`` and edit CONFIG before running.
JSONL rows contain ``prompt`` (a message list), ``chosen`` and ``rejected``
(answer strings). All reference logprobs are cached before the first update,
so the reference is the initial policy, even while the policy keeps training.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import mind_recursive as mr


@dataclass
class Config:
    model: str = "Qwen/Qwen3.8-27B"
    base_url: str | None = None
    data: str | None = None
    rank: int = 8
    beta: float = 0.1
    learning_rate: float = 1e-5
    pairs_per_step: int = 2
    epochs: int = 1


CONFIG = Config()


def make_dpo_loss(reference_logprobs: list[np.ndarray], beta: float = 0.1) -> mr.CustomLossFn:
    """Compare adjacent chosen/rejected datums; average losses over pairs.

    Each datum supplies a binary ``weights`` answer mask. Reference scores
    must use exactly the same tokens and next-token alignment as the policy.
    Sequence logprobs are SUMS over answer tokens, not length averages.
    """
    if not math.isfinite(beta) or beta <= 0:
        raise ValueError("DPO beta must be finite and positive")
    if not reference_logprobs or len(reference_logprobs) % 2:
        raise ValueError("DPO needs adjacent chosen/rejected reference pairs")
    reference = [torch.tensor(row, dtype=torch.float32) for row in reference_logprobs]

    def dpo_loss(data, logprobs):
        if len(data) != len(reference) or len(logprobs) != len(reference):
            raise ValueError("DPO policy data and reference scores must have equal batch lengths")
        ratios = []
        for datum, lp, ref in zip(data, logprobs, reference, strict=True):
            weights = datum.loss_fn_inputs.get("weights")
            if weights is None:
                raise ValueError("DPO needs an answer-token weights mask on every datum")
            mask = torch.as_tensor(weights.to_numpy(), dtype=lp.dtype, device=lp.device)
            if mask.shape != lp.shape or ref.shape != lp.shape:
                raise ValueError("DPO masks and reference logprobs must match each policy shape")
            if not (((mask == 0) | (mask == 1)).all() and (mask == 1).any()):
                raise ValueError("DPO weights must be a binary mask with at least one answer token")
            if not torch.isfinite(ref).all():
                raise ValueError("DPO reference logprobs must be finite")
            ratios.append(((lp - ref.to(lp)) * mask).sum())
        margins = torch.stack([
            beta * (ratios[i] - ratios[i + 1]) for i in range(0, len(ratios), 2)
        ])
        loss = -F.logsigmoid(margins).mean()
        return loss, {
            "dpo/loss:mean": loss.detach().item(),
            "dpo/margin:mean": margins.detach().mean().item(),
            "dpo/accuracy:mean": (margins.detach() > 0).float().mean().item(),
        }

    return dpo_loss


def main() -> None:
    from _renderer import get_renderer

    config = CONFIG
    if config.pairs_per_step < 1 or config.epochs < 1:
        raise ValueError("pairs_per_step and epochs must be positive")
    rows = (
        [json.loads(line) for line in Path(config.data).read_text().splitlines() if line.strip()]
        if config.data else [{
            "prompt": [{"role": "user", "content": "1 + 1 等于几？"}],
            "chosen": "1 + 1 等于 2。",
            "rejected": "1 + 1 等于 3。",
        }]
    )
    if not rows:
        raise ValueError("DPO dataset is empty")
    renderer = get_renderer(config.model)
    data = []
    for row in rows:
        for role in ("chosen", "rejected"):
            data.append(renderer.render_to_datum([
                *row["prompt"], {"role": "assistant", "content": row[role]},
            ]))

    with mr.ServiceClient(base_url=config.base_url) as service:
        trainer = service.create_lora_trainer(base_model=config.model, rank=config.rank)
        reference_output = trainer.forward(data, "cross_entropy").result()
        if len(reference_output.loss_fn_outputs) != len(data):
            raise ValueError("Reference forward must return logprobs for every DPO datum")
        reference = [out["logprobs"].to_numpy().copy() for out in reference_output.loss_fn_outputs]
        step = 0
        for _ in range(config.epochs):
            for start in range(0, len(data), 2 * config.pairs_per_step):
                stop = start + 2 * config.pairs_per_step
                result = trainer.forward_backward_custom(
                    data[start:stop], make_dpo_loss(reference[start:stop], config.beta)
                ).result()
                trainer.optim_step(mr.AdamParams(learning_rate=config.learning_rate)).result()
                step += 1
                service.metric(result.metrics, step=step, stage="training")
                print(f"step={step} dpo_loss={result.loss:.6f}")
        path = trainer.save_weights_only("dpo-final").result()
        service.summary(final_loss=result.loss, steps=step)
        print(f"weights={path}")


if __name__ == "__main__":
    main()
