"""Denoising-Step Hidden-State Recirculation (Recirc-BD) for Block Diffusion LLMs.

Inspired by Google DeepMind's *Recirculation* (Mozer et al., 2026), standard
``SelfConditioner`` projects each denoising step's final hidden states ``h^(L)_s``
down to a marginal vocabulary distribution before embedding it back into Layer 0,
discarding high-dimensional contextual belief states between steps.

``Recirc-BD`` recirculates the previous denoising pass's RMS-normalized final
hidden states ``r_{s-1}`` back into the active canvas alongside ``SelfConditioner``:

    u_s = RMSNorm(h^(L)_s)
    r_s = (1 - alpha) * r_{s-1} + alpha * u_s      (bounded EMA, ||r_s||_RMS <= 1)
    x^(0)_s = post_norm(SelfCond(E(x_s), sc_{s-1}) + HiddenRecirculator(x, r_{s-1}))

Properties:
  1. Zero extra forward passes during training (piggybacks on SelfConditioner Pass 1).
  2. Zero extra prefill or KV-cache cost during multi-block inference.
  3. Exact step-0 and zero-state identity (zero-initialized ``down_proj``).
  4. Mathematically bounded input RMS across arbitrary denoising step budgets ``S``.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from .adapter import _token_embedding, _unwrap_ddp, _unwrap_model, get_diffusion_adapter
from .latent_plan import _capture_final_hidden
from .loss import (
    DiffusionHistoryCache,
    _chunk,
    _compute_encoder_ar_loss,
    _embed_distribution,
    _get_conditioner,
    _supports_logits_to_keep,
    supports_history_kv_cache,
)
from .mask import AllBlocksMaskSpec, SingleBlockMaskSpec, align_seq_len, uses_flex_attention
from .objective import CanvasMeanObjective, UniformNoiseCorruption
from .sampler import _commit, _ddim_step, _temperature


def _normalize_hidden_state(h: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Unit-RMS normalize hidden states in FP32 to guarantee bounded recurrent dynamics."""
    return F.rms_norm(h.float(), (h.shape[-1],), eps=eps).to(dtype=h.dtype)


class HiddenRecirculator(nn.Module):
    """Context-gated GeGLU residual module injecting recirculated canvas belief states."""

    def __init__(self, features: int, hidden_dim: int | None = None, eps: float = 1e-6):
        super().__init__()
        self.features = int(features)
        self.hidden_dim = int(hidden_dim) if hidden_dim is not None else int(features * 2)
        self.state_norm = nn.RMSNorm(self.features, eps=eps)
        self.canvas_norm = nn.RMSNorm(self.features, eps=eps)
        self.gate_proj = nn.Linear(self.features * 2, self.hidden_dim, bias=False)
        self.up_proj = nn.Linear(self.features, self.hidden_dim, bias=False)
        self.down_proj = nn.Linear(self.hidden_dim, self.features, bias=False)
        self.post_norm = nn.RMSNorm(self.features, eps=eps, elementwise_affine=False)

        nn.init.normal_(self.gate_proj.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.up_proj.weight, mean=0.0, std=0.02)
        # Exact zero-init preserves bit-identical outputs when forked from a converged baseline.
        nn.init.zeros_(self.down_proj.weight)

        self.last_delta_rms: float = 0.0
        self.last_base_rms: float = 0.0

    def forward(self, canvas_embeddings: torch.Tensor, recirc_state: torch.Tensor) -> torch.Tensor:
        r = recirc_state.to(device=canvas_embeddings.device, dtype=canvas_embeddings.dtype)
        r_norm = self.state_norm(r)
        c_norm = self.canvas_norm(canvas_embeddings)
        gate = F.gelu(self.gate_proj(torch.cat([c_norm, r_norm], dim=-1)), approximate="tanh")
        delta = self.down_proj(gate * self.up_proj(r_norm))
        with torch.no_grad():
            self.last_delta_rms = float(delta.detach().float().pow(2).mean().sqrt().item())
            self.last_base_rms = float(canvas_embeddings.detach().float().pow(2).mean().sqrt().item())
        return self.post_norm(canvas_embeddings + delta)


def get_recirculator(model, *, hidden_dim: int | None = None) -> HiddenRecirculator:
    """Return or lazily attach a ``HiddenRecirculator`` on ``model``."""
    unwrapped = _unwrap_ddp(model)
    base = _unwrap_model(unwrapped)
    for holder in (unwrapped, base, getattr(base, "model", None)):
        if holder is not None and hasattr(holder, "recirculator") and holder.recirculator is not None:
            return holder.recirculator
    text_config = getattr(base.config, "text_config", base.config)
    hidden_size = int(getattr(text_config, "hidden_size", 0) or base.config.hidden_size)
    emb = _token_embedding(unwrapped).weight
    mod = HiddenRecirculator(hidden_size, hidden_dim=hidden_dim).to(device=emb.device, dtype=emb.dtype)
    unwrapped.recirculator = mod
    return mod


class _RecircWrappedConditioner(nn.Module):
    """Applies ``SelfConditioner`` then ``HiddenRecirculator`` without modifying backbone layers."""

    def __init__(self, self_cond: nn.Module, recirc: HiddenRecirculator, recirc_state: torch.Tensor):
        super().__init__()
        self.self_cond = self_cond
        self.recirc = recirc
        self.recirc_state = recirc_state

    def forward(self, canvas_embeddings: torch.Tensor, signal: torch.Tensor) -> torch.Tensor:
        h = self.self_cond(canvas_embeddings, signal)
        return self.recirc(h, self.recirc_state)


@dataclass(frozen=True)
class RecircConfig:
    hidden_dim: int | None = None
    recirc_ema: float = 0.5
    recirc_drop_prob: float = 0.15
    recirc_noise_std: float = 0.05
    unroll_passes: int = 1
    encoder_loss_weight: float = 1.0
    ce_chunk_size: int = 256


def recirc_all_blocks_step(
    model,
    prompts: list[torch.Tensor],
    responses: list[torch.Tensor],
    *,
    canvas_size: int,
    num_canvases: int,
    pad_id: int,
    eos_id: int,
    time_eps: float = 1e-4,
    max_train_blocks: int = 8,
    cfg: RecircConfig | None = None,
    use_self_cond: bool | None = None,
    pad_seq_len_divisible: int | None = None,
    eval_recirc_mode: str | None = None,
) -> tuple[torch.Tensor, dict]:
    """Staircase all-blocks diffusion step with zero-extra-pass hidden-state recirculation.

    ``eval_recirc_mode``:
      - ``None``: training mode (uses ``cfg.recirc_drop_prob`` & ``cfg.recirc_noise_std``).
      - ``"on"``: deterministic evaluation with full recirculated state (no noise/drop).
      - ``"zero"``: causal ablation zeroing ``recirc_state`` while keeping ``SelfConditioner`` active.
    """
    if not prompts:
        raise ValueError("Diffusion batch is empty.")
    if eval_recirc_mode not in (None, "on", "zero"):
        raise ValueError(f"Unknown eval_recirc_mode: {eval_recirc_mode}")

    rc = cfg or RecircConfig()
    corruption = UniformNoiseCorruption()
    objective = CanvasMeanObjective()
    device = _token_embedding(model).weight.device
    base_config = _unwrap_model(model).config
    text_config = getattr(base_config, "text_config", base_config)
    vocab_size = int(getattr(text_config, "vocab_size", 0) or base_config.vocab_size)
    hidden_size = int(getattr(text_config, "hidden_size", 0) or base_config.hidden_size)
    window = getattr(text_config, "sliding_window", None)
    adapter = get_diffusion_adapter(model)
    token_embedding = _token_embedding(model)
    model_dtype = token_embedding.weight.dtype

    self_cond = _get_conditioner(model)
    recirc_mod = get_recirculator(model, hidden_dim=rc.hidden_dim)

    batch_size = len(prompts)
    enc_w = float(rc.encoder_loss_weight)
    first_indices = torch.arange(num_canvases, device=device) * canvas_size

    clean_prefix_seqs: list[torch.Tensor] = []
    clean_prefix_valids: list[torch.Tensor] = []
    noisy_seqs: list[torch.Tensor] = []
    noisy_targets: list[torch.Tensor] = []
    noisy_valids: list[torch.Tensor] = []
    noisy_pos_lists: list[torch.Tensor] = []
    prompt_lengths: list[int] = []
    start_blocks: list[int] = []
    num_sel_blocks: list[int] = []
    block_times_per_row: list[list[float]] = []

    # RNG order matches diffusion_all_blocks_step exactly so per-row seeded eval is bit-identical.
    for p_raw, r_raw in zip(prompts, responses):
        p = p_raw.to(device=device, dtype=torch.long).view(-1)
        r = r_raw.to(device=device, dtype=torch.long).view(-1)
        if p.numel() == 0:
            raise ValueError("Diffusion prompt is empty.")
        canvas, _, canvas_mask = _chunk(r, num_canvases, canvas_size, eos_id, pad_id)
        num_valid_blocks = int(canvas_mask[first_indices].sum().clamp(min=1).item())
        cap = max(1, int(max_train_blocks))
        if num_valid_blocks > cap:
            start_blk = int(torch.randint(0, num_valid_blocks - cap + 1, (), device=device).item())
            n_sel = cap
        else:
            start_blk = 0
            n_sel = num_valid_blocks

        prefix_blocks = (start_blk + n_sel) if enc_w > 0.0 else (start_blk + n_sel - 1)
        prefix_len = prefix_blocks * canvas_size
        p_valid = p != pad_id

        clean_prefix_seqs.append(torch.cat([p, canvas[:prefix_len]], dim=0) if prefix_len > 0 else p)
        clean_prefix_valids.append(torch.cat([p_valid, canvas_mask[:prefix_len]], dim=0) if prefix_len > 0 else p_valid)

        row_noisy, row_targets, row_valids, row_times = [], [], [], []
        for m in range(n_sel):
            blk_idx = start_blk + m
            sl = slice(blk_idx * canvas_size, (blk_idx + 1) * canvas_size)
            clean_blk = canvas[sl]
            valid_blk = canvas_mask[sl]
            cs = corruption.corrupt(clean_blk, vocab_size=vocab_size, time_eps=time_eps)
            row_noisy.append(cs.noisy)
            row_targets.append(clean_blk)
            row_valids.append(valid_blk)
            row_times.append(cs.time)

        noisy_seqs.append(torch.cat(row_noisy, dim=0))
        noisy_targets.append(torch.cat(row_targets, dim=0))
        noisy_valids.append(torch.cat(row_valids, dim=0))
        block_times_per_row.append(row_times)
        valid_p_count = int(p_valid.sum().item())
        noisy_pos_lists.append(
            torch.arange(n_sel * canvas_size, device=device, dtype=torch.long)
            + valid_p_count
            + start_blk * canvas_size
        )
        prompt_lengths.append(int(p.numel()))
        start_blocks.append(start_blk)
        num_sel_blocks.append(n_sel)

    raw_max_clean = max(seq.numel() for seq in clean_prefix_seqs)
    max_noisy = max(seq.numel() for seq in noisy_seqs)
    pad_mult = (
        max(1, int(pad_seq_len_divisible))
        if pad_seq_len_divisible is not None
        else (128 if uses_flex_attention(model, device=device) else 1)
    )
    total = align_seq_len(raw_max_clean + max_noisy, pad_mult)
    max_clean = total - max_noisy

    tokens = torch.full((batch_size, total), pad_id, dtype=torch.long, device=device)
    clean_valid_batch = torch.zeros((batch_size, max_clean), dtype=torch.bool, device=device)
    noisy_valid_batch = torch.zeros((batch_size, max_noisy), dtype=torch.bool, device=device)
    position_ids = torch.zeros((batch_size, total), dtype=torch.long, device=device)

    for b in range(batch_size):
        clen = clean_prefix_seqs[b].numel()
        nlen = noisy_seqs[b].numel()
        tokens[b, :clen] = clean_prefix_seqs[b]
        clean_valid_batch[b, :clen] = clean_prefix_valids[b]
        if clen > 0:
            position_ids[b, :clen] = (clean_prefix_valids[b].long().cumsum(dim=-1) - 1).clamp(min=0)
        tokens[b, max_clean : max_clean + nlen] = noisy_seqs[b]
        noisy_valid_batch[b, :nlen] = noisy_valids[b]
        position_ids[b, max_clean : max_clean + nlen] = noisy_pos_lists[b]

    mask_spec = AllBlocksMaskSpec(
        clean_valid=clean_valid_batch,
        noisy_valid=noisy_valid_batch,
        prompt_lengths=torch.tensor(prompt_lengths, dtype=torch.long, device=device),
        start_blocks=torch.tensor(start_blocks, dtype=torch.long, device=device),
        num_sel_blocks=torch.tensor(num_sel_blocks, dtype=torch.long, device=device),
        canvas_size=canvas_size,
        sliding_window=window,
        positions=position_ids,
    )
    attn_masks = mask_spec.build_for_model(model, model_dtype)
    pass1_keep = max_noisy if _supports_logits_to_keep(model) else None
    pass2_keep = None if enc_w > 0.0 else pass1_keep

    zero_signal = torch.zeros((batch_size, max_noisy, hidden_size), device=device, dtype=model_dtype)
    zero_recirc = torch.zeros((batch_size, max_noisy, hidden_size), device=device, dtype=model_dtype)

    if use_self_cond is not None:
        use_sc_mask = torch.full((batch_size, 1, 1), bool(use_self_cond), dtype=torch.bool, device=device)
    else:
        use_sc_mask = torch.rand((batch_size, 1, 1), device=device) < 0.5

    signal = zero_signal
    recirc_state = zero_recirc

    if bool(use_sc_mask.any()):
        eval_model = _unwrap_ddp(model)
        active_idx = use_sc_mask.view(-1).nonzero(as_tuple=False).flatten()
        full_active = int(active_idx.numel()) == batch_size
        sub_tokens = tokens if full_active else tokens.index_select(0, active_idx)
        sub_pos = position_ids if full_active else position_ids.index_select(0, active_idx)
        sub_masks = attn_masks if full_active else mask_spec.select_rows(active_idx).build_for_model(eval_model, model_dtype)
        sub_sc = zero_signal if full_active else zero_signal.index_select(0, active_idx)
        sub_r = zero_recirc if full_active else zero_recirc.index_select(0, active_idx)

        extra_p1 = {"logits_to_keep": int(pass1_keep)} if pass1_keep is not None else {}
        n_unroll = max(1, int(rc.unroll_passes))
        ema = float(rc.recirc_ema)

        with torch.no_grad():
            for u_step in range(n_unroll):
                captured: dict = {}
                wrapped_p1 = _RecircWrappedConditioner(self_cond, recirc_mod, sub_r)
                with _capture_final_hidden(eval_model, captured) as hooked:
                    step_extra = dict(extra_p1)
                    if not hooked:
                        step_extra["output_hidden_states"] = True
                    with adapter.forward_context(eval_model, sub_tokens, sub_sc, max_clean, wrapped_p1):
                        out_p1 = eval_model(
                            input_ids=sub_tokens,
                            attention_mask=sub_masks,
                            position_ids=sub_pos,
                            use_cache=False,
                            **step_extra,
                        )
                p1_logits = out_p1.logits if pass1_keep is not None else out_p1.logits[:, max_clean : max_clean + max_noisy]
                sub_sc = _embed_distribution(token_embedding, p1_logits, scale=adapter.embed_scale(eval_model))

                full_h = captured["hidden"] if hooked else out_p1.hidden_states[-1]
                noisy_h = _normalize_hidden_state(full_h[:, max_clean : max_clean + max_noisy])
                if eval_recirc_mode == "zero":
                    sub_r = torch.zeros_like(noisy_h)
                elif u_step == 0 or ema >= 1.0:
                    sub_r = noisy_h
                else:
                    sub_r = (1.0 - ema) * sub_r + ema * noisy_h

        if eval_recirc_mode is None:
            if float(rc.recirc_noise_std) > 0.0:
                sub_r = sub_r + torch.randn_like(sub_r) * float(rc.recirc_noise_std)
            if float(rc.recirc_drop_prob) > 0.0:
                keep_r = (torch.rand((sub_r.shape[0], 1, 1), device=device) >= float(rc.recirc_drop_prob)).to(dtype=sub_r.dtype)
                sub_r = sub_r * keep_r

        if full_active:
            signal = sub_sc
            recirc_state = sub_r
        else:
            signal = zero_signal.clone()
            signal.index_copy_(0, active_idx, sub_sc)
            recirc_state = zero_recirc.clone()
            recirc_state.index_copy_(0, active_idx, sub_r)

    if eval_recirc_mode == "zero":
        recirc_state = zero_recirc

    wrapped_p2 = _RecircWrappedConditioner(self_cond, recirc_mod, recirc_state)
    extra_p2 = {"logits_to_keep": int(pass2_keep)} if pass2_keep is not None else {}
    with adapter.forward_context(model, tokens, signal, max_clean, wrapped_p2):
        dec_out = model(
            input_ids=tokens,
            attention_mask=attn_masks,
            position_ids=position_ids,
            use_cache=False,
            **extra_p2,
        )
    noisy_logits = dec_out.logits if pass2_keep is not None else dec_out.logits[:, max_clean:]

    block_losses: list[torch.Tensor] = []
    flat_times: list[float] = []
    total_valid_tokens = 0
    for b in range(batch_size):
        n_sel = num_sel_blocks[b]
        for m in range(n_sel):
            sl = slice(m * canvas_size, (m + 1) * canvas_size)
            b_valid = noisy_valids[b][sl]
            block_losses.append(
                objective.compute(noisy_logits[b, sl], noisy_targets[b][sl], b_valid, chunk_size=rc.ce_chunk_size)
            )
            flat_times.append(float(block_times_per_row[b][m]))
            total_valid_tokens += int(b_valid.sum().item())

    mean_ce = torch.stack(block_losses).mean()
    total_loss = mean_ce
    parts: dict = {
        "decoder_loss": float(mean_ce.detach()),
        "mean_time": sum(flat_times) / max(len(flat_times), 1),
        "recirc_delta_rms": float(recirc_mod.last_delta_rms),
        "recirc_delta_ratio": float(recirc_mod.last_delta_rms / max(recirc_mod.last_base_rms, 1e-6)),
        "trained_blocks": len(block_losses),
        "trained_tokens": total_valid_tokens,
    }
    if enc_w > 0.0:
        enc_loss, enc_tokens = _compute_encoder_ar_loss(
            dec_out.logits,
            tokens[:, :max_clean],
            clean_valid_batch,
            ce_chunk_size=rc.ce_chunk_size,
        )
        total_loss = mean_ce + enc_w * enc_loss
        parts["encoder_loss"] = float(enc_loss.detach())
        parts["encoder_tokens"] = enc_tokens

    return total_loss, parts


@torch.no_grad()
def recirc_sample_canvas(
    model,
    prompt: torch.Tensor,
    *,
    steps: int = 8,
    canvas_size: int = 32,
    pad_id: int = 0,
    vocab_size: int = 0,
    early_stop: bool = True,
    entropy_threshold: float = 0.005,
    sampler: str = "entropy",
    temperature: float = 0.7,
    recirc_mode: str = "on",
    recirc_ema: float = 0.5,
    history_cache: DiffusionHistoryCache | None = None,
    use_kv_cache: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Denoise one canvas carrying both ``SelfConditioner`` and damped hidden belief state ``r_s``."""
    if sampler not in ("entropy", "ddim"):
        raise ValueError(f"Unknown diffusion sampler: {sampler}")
    if recirc_mode not in ("on", "zero"):
        raise ValueError(f"Unknown recirc_mode: {recirc_mode}")

    base_config = _unwrap_model(model).config
    text_config = getattr(base_config, "text_config", base_config)
    if vocab_size <= 0:
        vocab_size = int(getattr(text_config, "vocab_size", 0) or base_config.vocab_size)
    hidden_size = int(getattr(text_config, "hidden_size", 0) or base_config.hidden_size)
    window = getattr(text_config, "sliding_window", None)
    adapter = get_diffusion_adapter(model)
    token_embedding = _token_embedding(model)
    model_dtype = token_embedding.weight.dtype
    self_cond = _get_conditioner(model)
    recirc_mod = get_recirculator(model)
    embed_scale = adapter.embed_scale(model)

    prompt_2d = prompt.view(1, -1)
    prompt_valid = prompt_2d != pad_id
    history_len = int(prompt_2d.shape[1])

    active_cache = history_cache
    if active_cache is None and use_kv_cache and supports_history_kv_cache(model):
        active_cache = DiffusionHistoryCache(model, pad_id=pad_id)
        active_cache.prefill(prompt_2d[0])

    canvas = torch.randint(0, vocab_size, (1, canvas_size), device=prompt.device)
    sc_embeddings = torch.zeros((1, canvas_size, hidden_size), device=prompt.device, dtype=model_dtype)
    recirc_state = torch.zeros((1, canvas_size, hidden_size), device=prompt.device, dtype=model_dtype)
    mean_entropy = torch.zeros((), device=prompt.device)
    ddim_times = torch.linspace(1.0 - 1e-6, 0.0, steps + 1, device=prompt.device) if sampler == "ddim" else None
    temp_scale = max(float(temperature), 1e-4) / 0.7

    attn_mask = None
    pos = None
    keep = None
    extra: dict = {}
    if active_cache is None:
        canvas_valid = torch.ones((1, canvas_size), dtype=torch.bool, device=prompt.device)
        valid = torch.cat([prompt_valid, canvas_valid], dim=1)
        pos = (valid.long().cumsum(dim=-1) - 1).clamp(min=0)
        mask_spec = SingleBlockMaskSpec(
            history_valid=prompt_valid,
            canvas_valid=canvas_valid,
            sliding_window=window,
            positions=pos,
        )
        attn_mask = mask_spec.build_for_model(model, model_dtype)
        keep = canvas_size if _supports_logits_to_keep(model) else None
        extra = {"logits_to_keep": int(keep)} if keep is not None else {}

    ema = float(recirc_ema)
    for step in range(steps):
        is_final_step = (step + 1) >= steps
        active_r = recirc_state if recirc_mode == "on" else torch.zeros_like(recirc_state)
        wrapped = _RecircWrappedConditioner(self_cond, recirc_mod, active_r)
        captured: dict = {}
        with _capture_final_hidden(model, captured) as hooked:
            if active_cache is not None:
                logits = active_cache.denoise_step_logits(canvas[0], sc_embeddings=sc_embeddings, conditioner=wrapped)
            else:
                step_extra = dict(extra)
                if not hooked:
                    step_extra["output_hidden_states"] = True
                tokens = torch.cat([prompt_2d, canvas], dim=1)
                with adapter.forward_context(model, tokens, sc_embeddings, history_len, wrapped):
                    out = model(input_ids=tokens, attention_mask=attn_mask, position_ids=pos, use_cache=False, **step_extra)
                logits = out.logits if keep is not None else out.logits[:, history_len : history_len + canvas_size]
                if not hooked:
                    captured["hidden"] = out.hidden_states[-1]

        if recirc_mode == "on" and "hidden" in captured:
            h_canvas = _normalize_hidden_state(captured["hidden"][:, -canvas_size:])
            if step == 0 or ema >= 1.0:
                recirc_state = h_canvas
            else:
                recirc_state = (1.0 - ema) * recirc_state + ema * h_canvas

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


@torch.no_grad()
def recirc_sample_response(
    model,
    prompt: torch.Tensor,
    *,
    max_canvases: int = 8,
    steps: int = 8,
    canvas_size: int = 32,
    pad_id: int = 0,
    stop_tokens: tuple[int, ...] = (1, 106),
    vocab_size: int = 0,
    early_stop: bool = True,
    sampler: str = "entropy",
    temperature: float = 0.7,
    recirc_mode: str = "on",
    recirc_ema: float = 0.5,
    use_kv_cache: bool = True,
) -> torch.Tensor:
    """Block-autoregressive multi-canvas generation with KV-cached history and within-block recirculation."""
    running_prompt = prompt.view(-1)
    chunks: list[torch.Tensor] = []
    stop_set = set(stop_tokens)
    history_cache = None
    if use_kv_cache and supports_history_kv_cache(model):
        history_cache = DiffusionHistoryCache(model, pad_id=pad_id)
        history_cache.prefill(running_prompt)

    for _ in range(max_canvases):
        canvas, _ = recirc_sample_canvas(
            model,
            running_prompt,
            steps=steps,
            canvas_size=canvas_size,
            pad_id=pad_id,
            vocab_size=vocab_size,
            early_stop=early_stop,
            sampler=sampler,
            temperature=temperature,
            recirc_mode=recirc_mode,
            recirc_ema=recirc_ema,
            history_cache=history_cache,
            use_kv_cache=False,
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
