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


class CanvasMeanObjective:
    """Official section-4 objective: unweighted cross-entropy over all valid canvas positions."""

    name = "canvas-mean"

    def compute(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        valid: torch.Tensor,
    ) -> torch.Tensor:
        return F.cross_entropy(logits[valid], targets[valid])
