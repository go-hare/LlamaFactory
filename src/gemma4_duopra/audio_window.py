"""Exact 1.48s Left-Lookback USM Conformer Windowing & Gemma-4 Forward Plumbing.

Acoustic clock geometry (verified on Gemma-4-E2B `Gemma4AudioFeatureExtractor` + USM Conformer):
  - `0.48s` left lookback (`7,680` samples @ 16kHz) -> 12 USM soft tokens
  - `1.00s` active unit   (`16,000` samples @ 16kHz) -> 25 USM soft tokens (exact 25Hz lock!)
  - `1.48s` total window  (`23,680` samples @ 16kHz) -> 147 mel frames -> 37 USM soft tokens
    -> slice rightmost 25 tokens (`[-25:]`) so Conformer has full left acoustic context across
       every 1.0s boundary with ZERO syllable clipping and exact 1:1 25Hz CosyVoice2 lock!

Shared identically across Stage 1 SFT, Stage 2 Dr. GRPO, Stage 3 Projector Repair,
Stage 4 OOD Eval, and Live 1.0s Streaming Serving (0 train/inference skew).
"""

from __future__ import annotations

from typing import Any, List, Optional, Tuple

import numpy as np
import torch

from .protocol import LOOKBACK_SAMPLES, SR_16K, UNIT_AUDIO_TOKENS, UNIT_SAMPLES, WINDOW_SAMPLES


def enable_gpu_fast_math() -> None:
    """Enable TF32 Tensor Cores & high-throughput matmul on Ampere / Hopper / Blackwell GPUs."""
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        try:
            torch.set_float32_matmul_precision("high")
        except Exception:
            pass


def unwrap_gemma4_base(model: Any) -> Any:
    """Return the underlying `Gemma4Model` whether `model` is raw or PEFT-wrapped."""
    base = model
    if hasattr(base, "get_base_model"):
        try:
            base = base.get_base_model()
        except Exception:
            pass
    if hasattr(base, "model"):
        return base.model
    return base


def slice_lookback_windows(
    session_wav: np.ndarray,
    n_units: int,
    *,
    zero_pad_t0: bool = False,
) -> List[np.ndarray]:
    """Slice a continuous 16kHz session waveform into `n_units` overlapping 1.48s windows.

    Unit `t` spans `[t*16000 - 7680, (t+1)*16000]`. For `t == 0`, smoothly reflects quiet
    initial ambience (`rms <= 0.03`) or synthesizes a deterministic `0.003`-RMS room floor
    unless `zero_pad_t0=True`.
    """
    raw = np.asarray(session_wav, dtype=np.float32)
    if raw.ndim > 1:
        raw = raw.mean(axis=-1)
    orig_len = len(raw)
    need_len = n_units * UNIT_SAMPLES
    if len(raw) < need_len:
        wav = np.concatenate([raw, np.zeros(need_len - len(raw), dtype=np.float32)])
    else:
        wav = raw
    windows: List[np.ndarray] = []
    for t in range(n_units):
        end = (t + 1) * UNIT_SAMPLES
        start = end - WINDOW_SAMPLES
        if start < 0:
            pad_len = -start
            if not zero_pad_t0 and orig_len >= 1600:
                head = raw[: min(orig_len, LOOKBACK_SAMPLES)]
                head_rms = float(np.sqrt(np.mean(head**2) + 1e-12))
                if head_rms <= 0.03:
                    left_pad = np.pad(head, (pad_len, 0), mode="symmetric")[:pad_len].astype(np.float32)
                else:
                    seed = int(abs(float(raw[0])) * 1e6) % 10007
                    rng_t0 = np.random.RandomState(seed)
                    floor = np.convolve(
                        rng_t0.randn(pad_len + 4).astype(np.float32),
                        np.array([0.55, 0.30, 0.15], dtype=np.float32),
                        mode="valid",
                    )[:pad_len]
                    f_rms = float(np.sqrt(np.mean(floor**2) + 1e-12))
                    left_pad = (floor * (0.003 / f_rms)).astype(np.float32)
            else:
                left_pad = np.zeros(pad_len, dtype=np.float32)
            win = np.concatenate([left_pad, wav[:end]])
        else:
            win = wav[start:end]
        if len(win) < WINDOW_SAMPLES:
            win = np.concatenate([win, np.zeros(WINDOW_SAMPLES - len(win), dtype=np.float32)])
        windows.append(win[:WINDOW_SAMPLES].astype(np.float32))
    return windows


def resolve_audio_special_ids(tokenizer, config) -> Tuple[int, int, int]:
    """Return `(boa_id, audio_soft_id, eoa_id)` for Gemma-4 multimodal audio framing."""
    boa_id = getattr(config, "boa_token_id", None) or tokenizer.convert_tokens_to_ids("<|audio>")
    audio_soft_id = getattr(config, "audio_token_id", None) or tokenizer.convert_tokens_to_ids("<|audio_soft_token|>")
    eoa_id = getattr(config, "eoa_token_id", None) or tokenizer.convert_tokens_to_ids("<audio|>")
    if any(x is None or int(x) < 0 for x in (boa_id, audio_soft_id, eoa_id)):
        # Fallback string lookups across transformers Gemma-4 tokenizer variants
        for cand_boa in ("<|audio|>", "<|audio>", "<start_of_audio>"):
            tid = tokenizer.convert_tokens_to_ids(cand_boa)
            if isinstance(tid, int) and tid >= 0:
                boa_id = tid
                break
        for cand_soft in ("<|audio_soft_token|>", "<audio_soft_token>", "<|audio|>"):
            tid = tokenizer.convert_tokens_to_ids(cand_soft)
            if isinstance(tid, int) and tid >= 0:
                audio_soft_id = tid
                break
        for cand_eoa in ("<audio|>", "<end_of_audio>", "<|/audio|>"):
            tid = tokenizer.convert_tokens_to_ids(cand_eoa)
            if isinstance(tid, int) and tid >= 0:
                eoa_id = tid
                break
    return int(boa_id), int(audio_soft_id), int(eoa_id)


def encode_lookback_audio_tokens(
    model: Any,
    input_features: torch.Tensor,
    input_features_mask: torch.Tensor,
    keep_tokens: int = UNIT_AUDIO_TOKENS,
) -> torch.Tensor:
    """Run batched Gemma-4 USM Conformer on `[N, 147, 128]` and keep rightmost `keep_tokens=25` per unit.

    Automatically runs under `torch.no_grad()` when `audio_tower` & `embed_audio` are frozen,
    eliminating Conformer activation memory & backward overhead during LLM-only LoRA training.
    """
    g4_base = unwrap_gemma4_base(model)
    audio_trainable = any(
        p.requires_grad
        for mod in (getattr(g4_base, "audio_tower", None), getattr(g4_base, "embed_audio", None))
        if mod is not None
        for p in mod.parameters()
    )
    ctx = torch.enable_grad() if audio_trainable else torch.no_grad()
    with ctx:
        audio_out = g4_base.get_audio_features(input_features, input_features_mask, return_dict=True)
        pooler = audio_out.pooler_output            # [N, T_soft, H]
        enc_mask = audio_out.attention_mask         # [N, T_soft]

        n_units = pooler.shape[0]
        sliced: List[torch.Tensor] = []
        for i in range(n_units):
            row = pooler[i]
            if enc_mask is not None:
                m = enc_mask[i].to(row.device)
                valid = row[m] if int(m.sum().item()) >= keep_tokens else row
            else:
                valid = row
            if valid.shape[0] >= keep_tokens:
                sliced.append(valid[-keep_tokens:])
            else:
                pad = torch.zeros((keep_tokens - valid.shape[0], valid.shape[1]), dtype=valid.dtype, device=valid.device)
                sliced.append(torch.cat([pad, valid], dim=0))
        return torch.cat(sliced, dim=0)  # [N * keep_tokens, H]


def build_lookback_inputs_embeds(
    model: Any,
    input_ids: torch.Tensor,
    input_features: Optional[torch.Tensor] = None,
    input_features_mask: Optional[torch.Tensor] = None,
    keep_tokens: int = UNIT_AUDIO_TOKENS,
    audio_feats_override: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Build exact `(inputs_embeds, per_layer_inputs)` with lookback-sliced 25-token audio scattered in.

    Mirrors `Gemma4Model.forward` lines 44-118 bit-for-bit so Per-Layer Embeddings (`per_layer_inputs`)
    and `audio_mask` scattering are 100% preserved for both training and KV-cached streaming decode!
    """
    g4_base = unwrap_gemma4_base(model)
    text_cfg = g4_base.config.get_text_config()
    pad_id = int(text_cfg.pad_token_id)

    image_mask, video_mask, audio_mask = g4_base.get_placeholder_mask(input_ids, None)
    mm_mask = (image_mask | video_mask | audio_mask).to(input_ids.device)

    llm_input_ids = torch.where(mm_mask, torch.full_like(input_ids, pad_id), input_ids)
    inputs_embeds = g4_base.get_input_embeddings()(llm_input_ids)

    per_layer_inputs: Optional[torch.Tensor] = None
    if getattr(text_cfg, "hidden_size_per_layer_input", 0):
        pad_emb = g4_base.language_model.embed_tokens.weight[pad_id, :]
        llm_inputs_embeds = torch.where(mm_mask[..., None], pad_emb.view(1, 1, -1), inputs_embeds)
        per_layer_inputs = g4_base.language_model.get_per_layer_inputs(llm_input_ids, llm_inputs_embeds)

    n_slots = int(audio_mask.sum().item())
    if n_slots > 0 and (audio_feats_override is not None or (input_features is not None and input_features_mask is not None)):
        if audio_feats_override is not None:
            audio_feats = audio_feats_override
        else:
            audio_feats = encode_lookback_audio_tokens(model, input_features, input_features_mask, keep_tokens=keep_tokens)
        audio_feats = audio_feats.to(device=inputs_embeds.device, dtype=inputs_embeds.dtype)
        if audio_feats.shape[0] != n_slots:
            raise ValueError(
                f"Lookback audio token mismatch: placeholder slots={n_slots}, sliced audio_feats={audio_feats.shape[0]}"
            )
        expanded_mask = audio_mask.unsqueeze(-1).expand_as(inputs_embeds).to(inputs_embeds.device)
        inputs_embeds = inputs_embeds.masked_scatter(expanded_mask, audio_feats)

    return inputs_embeds, per_layer_inputs


def apply_gemma4_lm_head(model: Any, hidden_states: torch.Tensor) -> torch.Tensor:
    """Apply Gemma-4 `lm_head` + `final_logit_softcapping` strictly to selected hidden states `[..., H]`."""
    root = model.get_base_model() if hasattr(model, "get_base_model") else model
    logits = root.lm_head(hidden_states)
    cap = getattr(root.config.get_text_config(), "final_logit_softcapping", None)
    if cap is not None:
        logits = torch.tanh(logits / cap) * cap
    return logits


def forward_gemma4_lookback_selected_logits(
    model: Any,
    input_ids: torch.Tensor,
    pos_mask: torch.Tensor,
    input_features: Optional[torch.Tensor] = None,
    input_features_mask: Optional[torch.Tensor] = None,
    *,
    attention_mask: Optional[torch.Tensor] = None,
    audio_feats_override: Optional[torch.Tensor] = None,
    keep_tokens: int = UNIT_AUDIO_TOKENS,
) -> torch.Tensor:
    """Compute Gemma-4 logits ONLY at `pos_mask` (`[B, L-1]` shifted positions), slashing 262k-vocab VRAM by ~95%!

    Returns `[M, vocab_size]` where `M = int(pos_mask.sum())`, mathematically identical to
    `forward_gemma4_lookback(...).logits[:, :-1, :][pos_mask]`.
    """
    inputs_embeds, per_layer_inputs = build_lookback_inputs_embeds(
        model,
        input_ids=input_ids,
        input_features=input_features,
        input_features_mask=input_features_mask,
        keep_tokens=keep_tokens,
        audio_feats_override=audio_feats_override,
    )
    g4_base = unwrap_gemma4_base(model)
    fwd_kwargs: dict[str, Any] = {
        "inputs_embeds": inputs_embeds,
        "attention_mask": attention_mask,
        "use_cache": False,
        "return_dict": True,
    }
    if per_layer_inputs is not None:
        fwd_kwargs["per_layer_inputs"] = per_layer_inputs
    base_out = g4_base(**fwd_kwargs)
    sel_h = base_out.last_hidden_state[:, :-1, :][pos_mask]  # [M, H]
    return apply_gemma4_lm_head(model, sel_h)


def forward_gemma4_lookback(
    model: Any,
    input_ids: torch.Tensor,
    input_features: Optional[torch.Tensor] = None,
    input_features_mask: Optional[torch.Tensor] = None,
    *,
    attention_mask: Optional[torch.Tensor] = None,
    past_key_values: Any = None,
    position_ids: Optional[torch.Tensor] = None,
    use_cache: bool = False,
    output_hidden_states: bool = False,
    keep_tokens: int = UNIT_AUDIO_TOKENS,
    audio_feats_override: Optional[torch.Tensor] = None,
    logits_to_keep: int | torch.Tensor = 0,
    **kwargs: Any,
) -> Any:
    """Unified Gemma-4 forward with exact 1.48s left-lookback -> 25 active USM tokens per unit."""
    inputs_embeds, per_layer_inputs = build_lookback_inputs_embeds(
        model,
        input_ids=input_ids,
        input_features=input_features,
        input_features_mask=input_features_mask,
        keep_tokens=keep_tokens,
        audio_feats_override=audio_feats_override,
    )
    fwd_kwargs: dict[str, Any] = {
        "inputs_embeds": inputs_embeds,
        "attention_mask": attention_mask,
        "past_key_values": past_key_values,
        "position_ids": position_ids,
        "use_cache": use_cache,
        "output_hidden_states": output_hidden_states,
        "logits_to_keep": logits_to_keep,
        "return_dict": True,
        **kwargs,
    }
    if per_layer_inputs is not None:
        fwd_kwargs["per_layer_inputs"] = per_layer_inputs
    return model(**fwd_kwargs)
