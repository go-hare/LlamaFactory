"""Forward corruption process and training objective for Section-4 AR-to-diffusion conversion."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class CorruptedSample:
    noisy: torch.Tensor
    corrupted: torch.Tensor
    time: float


class UniformNoiseCorruption:
    """Official DiffusionGemma forward process: replace tokens uniformly from vocabulary with prob t."""

    name = "uniform"

    def corrupt(self, clean: torch.Tensor, *, vocab_size: int, time_eps: float = 1e-4) -> CorruptedSample:
        device = clean.device
        t = float(torch.empty((), device=device).uniform_(float(time_eps), 1.0 - float(time_eps)).item())
        noise = torch.randint(0, vocab_size, clean.shape, device=device)
        move = torch.rand(clean.shape, device=device) < t
        return CorruptedSample(noisy=torch.where(move, noise, clean), corrupted=move, time=t)


def chunked_cross_entropy_sum(
    logits: torch.Tensor,
    targets: torch.Tensor,
    valid: torch.Tensor,
    *,
    chunk_size: int = 256,
) -> tuple[torch.Tensor, int]:
    """Compute exact sum of cross-entropy over valid positions in bounded token chunks.

    Avoids materializing a giant ``[N_valid, V]`` FP32 softmax activation tensor at once
    when training large-vocabulary backbones (e.g. Qwen3 152k / Gemma4 262k) with all-blocks.
    """
    flat_logits = logits[valid]
    flat_targets = targets[valid]
    n_valid = int(flat_targets.numel())
    if n_valid == 0:
        return logits.sum() * 0.0, 0
    step = int(chunk_size) if chunk_size and int(chunk_size) > 0 else n_valid
    if n_valid <= step:
        return F.cross_entropy(flat_logits, flat_targets, reduction="sum"), n_valid
    total = None
    for start in range(0, n_valid, step):
        end = min(start + step, n_valid)
        part = F.cross_entropy(flat_logits[start:end], flat_targets[start:end], reduction="sum")
        total = part if total is None else total + part
    return total, n_valid


class CanvasMeanObjective:
    """Official section-4 objective: unweighted cross-entropy over all valid canvas positions."""

    name = "canvas-mean"

    def compute(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        valid: torch.Tensor,
        *,
        chunk_size: int = 256,
    ) -> torch.Tensor:
        total, n_valid = chunked_cross_entropy_sum(logits, targets, valid, chunk_size=chunk_size)
        if n_valid == 0:
            return total
        return total / float(n_valid)
