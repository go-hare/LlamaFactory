"""Official DiffusionGemma inference samplers: cumulative-entropy commit and DiscreteDDIMStep."""

from __future__ import annotations

import torch

from .adapter import _unwrap_model, get_diffusion_adapter
from .loss import (
    DiffusionHistoryCache,
    _embed_distribution,
    _token_embedding,
    denoise_step_logits,
    supports_history_kv_cache,
)


def _temperature(step: int, total: int, start: float = 0.8, end: float = 0.4, exponent: float = 1.0) -> float:
    if total <= 0:
        return end
    noise_proportion = 1.0 - step / total
    fraction = 1.0 - (1.0 - noise_proportion) ** exponent
    return end + (start - end) * fraction


def _commit(
    logits: torch.Tensor,
    canvas: torch.Tensor,
    *,
    temperature: float,
    entropy_bound: float,
    vocab_size: int,
    is_final_step: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Keep the most confident tokens up to cumulative ``entropy_bound``; redraw the rest uniformly."""
    scaled = logits.float() / max(temperature, 1e-6)
    log_probs = torch.log_softmax(scaled, dim=-1)
    probs = torch.exp(log_probs)
    safe_log_probs = torch.where(probs == 0, torch.zeros_like(log_probs), log_probs)
    entropy = -(safe_log_probs * probs).sum(dim=-1)
    order = entropy.argsort(dim=-1)
    sorted_entropy = entropy.gather(1, order)
    keep = (sorted_entropy.cumsum(dim=-1) - sorted_entropy) <= entropy_bound
    mask = torch.zeros_like(keep)
    mask.scatter_(1, order, keep)
    if is_final_step:
        mask = torch.ones_like(mask)
    drawn = torch.multinomial(probs.view(-1, probs.shape[-1]), 1).view(canvas.shape)
    noise = torch.randint(0, vocab_size, canvas.shape, device=canvas.device)
    return torch.where(mask, drawn, noise), scaled, entropy


def _ddim_step(
    logits: torch.Tensor,
    canvas: torch.Tensor,
    *,
    time_now: float,
    time_next: float,
    temperature: float = 0.7,
    vocab_size: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Official Hackable Diffusion ``DiscreteDDIMStep`` (STAY / NOISE / CLEAN posterior)."""
    scaled = logits.float() / max(temperature, 1e-6)
    log_probs = torch.log_softmax(scaled, dim=-1)
    probs = torch.exp(log_probs)
    safe_log_probs = torch.where(probs == 0, torch.zeros_like(log_probs), log_probs)
    entropy = -(safe_log_probs * probs).sum(dim=-1)

    x0 = torch.multinomial(probs.view(-1, probs.shape[-1]), 1).view(canvas.shape)
    x_noise = torch.randint(0, vocab_size, canvas.shape, device=canvas.device)

    alpha_t = 1.0 - float(time_now)
    alpha_s = 1.0 - float(time_next)
    ratio = alpha_t / max(alpha_s, 1e-12)
    pi = 1.0 / float(vocab_size)
    ones = torch.ones_like(canvas, dtype=torch.float32)

    p_stay = ones * (ratio * (1.0 - alpha_s) * pi)
    p_noise = ones * ((1.0 - ratio) * (1.0 - alpha_s) * pi)
    p_clean = ones * ((1.0 - ratio) * alpha_s * pi)

    same_f = (x0 == canvas).float()
    p_stay = p_stay + same_f * (ratio * alpha_s + p_clean)
    p_clean = (1.0 - same_f) * p_clean

    weights = torch.stack([p_stay, p_noise, p_clean], dim=-1).clamp(min=1e-20)
    route = torch.multinomial(weights.view(-1, 3), 1).view(canvas.shape)
    next_canvas = torch.where(route == 0, canvas, torch.where(route == 1, x_noise, x0))
    return next_canvas, scaled, entropy


def sample_canvas(
    model,
    prompt: torch.Tensor,
    *,
    steps: int = 48,
    canvas_size: int = 256,
    pad_id: int = 0,
    vocab_size: int = 0,
    early_stop: bool = True,
    entropy_threshold: float = 0.005,
    sampler: str = "entropy",
    temperature: float = 0.7,
    multimodal_input: dict | None = None,
    history_cache: DiffusionHistoryCache | None = None,
    use_kv_cache: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Denoise one canvas from uniform noise prior with carried self-conditioning."""
    if sampler not in ("entropy", "ddim"):
        raise ValueError(f"Unknown diffusion sampler: {sampler}")
    base_config = _unwrap_model(model).config
    text_config = getattr(base_config, "text_config", base_config)
    if vocab_size <= 0:
        vocab_size = int(getattr(text_config, "vocab_size", 0) or base_config.vocab_size)
    hidden_size = int(getattr(text_config, "hidden_size", 0) or base_config.hidden_size)
    token_embedding = _token_embedding(model)
    embed_scale = get_diffusion_adapter(model).embed_scale(model)

    canvas = torch.randint(0, vocab_size, (1, canvas_size), device=prompt.device)
    sc_embeddings = torch.zeros(1, canvas_size, hidden_size, device=prompt.device, dtype=token_embedding.weight.dtype)
    mean_entropy = torch.zeros((), device=prompt.device)
    ddim_times = torch.linspace(1.0 - 1e-6, 0.0, steps + 1, device=prompt.device) if sampler == "ddim" else None

    active_cache = history_cache
    if active_cache is None and use_kv_cache and supports_history_kv_cache(model):
        active_cache = DiffusionHistoryCache(model, pad_id=pad_id)
        active_cache.prefill(prompt, multimodal_input=multimodal_input)

    temp_scale = max(float(temperature), 1e-4) / 0.7
    for step in range(steps):
        is_final_step = (step + 1) >= steps
        if active_cache is not None:
            logits = active_cache.denoise_step_logits(canvas[0], sc_embeddings=sc_embeddings)
        elif multimodal_input is not None:
            logits = denoise_step_logits(
                model,
                prompt,
                canvas[0],
                sc_embeddings=sc_embeddings,
                pad_id=pad_id,
                multimodal_input=multimodal_input,
            )
        else:
            logits = denoise_step_logits(
                model,
                prompt,
                canvas[0],
                sc_embeddings=sc_embeddings,
                pad_id=pad_id,
            )

        if sampler == "entropy":
            next_canvas, shaped_logits, token_entropy = _commit(
                logits,
                canvas,
                temperature=_temperature(step, steps, start=0.8 * temp_scale, end=0.4 * temp_scale),
                entropy_bound=0.1,
                vocab_size=vocab_size,
                is_final_step=is_final_step,
            )
        else:
            next_canvas, shaped_logits, token_entropy = _ddim_step(
                logits,
                canvas,
                time_now=float(ddim_times[step]),
                time_next=float(ddim_times[step + 1]),
                temperature=temperature,
                vocab_size=vocab_size,
            )

        mean_entropy = token_entropy.mean()
        sc_embeddings = _embed_distribution(token_embedding, shaped_logits, scale=embed_scale)
        stable = bool((shaped_logits.argmax(dim=-1) == canvas).all())
        confident = bool(mean_entropy <= entropy_threshold)
        if early_stop and stable and confident:
            canvas = next_canvas
            break
        canvas = next_canvas
    return canvas, mean_entropy.detach()


def sample_response(
    model,
    prompt: torch.Tensor,
    *,
    max_canvases: int = 18,
    steps: int = 48,
    canvas_size: int = 256,
    pad_id: int = 0,
    stop_tokens: tuple[int, ...] = (1, 106),
    vocab_size: int = 0,
    early_stop: bool = True,
    sampler: str = "entropy",
    temperature: float = 0.7,
    multimodal_input: dict | None = None,
    use_kv_cache: bool = False,
) -> torch.Tensor:
    """Block-autoregressive generation across canvases, truncating at the first stop token."""
    running_prompt = prompt.view(-1)
    chunks: list[torch.Tensor] = []
    stop_set = set(stop_tokens)
    history_cache = None
    if use_kv_cache and supports_history_kv_cache(model):
        history_cache = DiffusionHistoryCache(model, pad_id=pad_id)
        history_cache.prefill(running_prompt, multimodal_input=multimodal_input)

    for _ in range(max_canvases):
        canvas, _ = sample_canvas(
            model,
            running_prompt,
            steps=steps,
            canvas_size=canvas_size,
            pad_id=pad_id,
            vocab_size=vocab_size,
            early_stop=early_stop,
            sampler=sampler,
            temperature=temperature,
            multimodal_input=multimodal_input if history_cache is None else None,
            history_cache=history_cache,
        )
        row = canvas[0]
        hit_idx = next((idx for idx, tid in enumerate(row.tolist()) if tid in stop_set), None)
        if hit_idx is not None:
            chunks.append(row[: hit_idx + 1])
            break
        chunks.append(row)
        if history_cache is not None:
            history_cache.prefill(row)
        else:
            running_prompt = torch.cat([running_prompt, row], dim=0)
    return torch.cat(chunks, dim=0) if chunks else running_prompt.new_zeros((0,))
