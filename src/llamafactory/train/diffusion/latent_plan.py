"""Latent-Plan Block Diffusion (LP-BD): breaking intra-block factorization error with low-dim continuous plans.

For each block ``b`` of ``C`` tokens, LP-BD factorizes the joint block distribution via a
low-dimensional continuous latent plan ``z_b in R^{r x d_z}`` (e.g. ``r=4, d_z=256``):

    p(x_b | h_{<b}) = integral p_psi(z_b | h_{<b}) * p_theta(x_b | h_{<b}, z_b) dz_b

Components (attached externally without modifying backbone layers):
  1. ``PosteriorPlanExtractor`` (training only): 1-layer Perceiver cross-attention extracting
     ``z_b^{post}`` from clean block hidden states.
  2. ``PlanConditioner`` (zero-init cross-attention): injects ``z_b`` into noisy canvas
     embeddings alongside ``SelfConditioner``; exact identity at step 0.
  3. ``LatentPlanFlowPrior`` (lightweight AdaLN-DiT Rectified Flow): models ``p_psi(z_b | h_{<b})``
     strictly from clean prefix states before block ``b`` (zero future leakage).
  4. ``sigreg_loss`` (LeJEPA Epps-Pulley Sketched Isotropic Gaussian Regularizer): keeps
     ``z_b^{post}`` isotropic Gaussian ``N(0, I)`` to prevent collapse and straighten flow paths.
"""

from __future__ import annotations

import math
from contextlib import contextmanager
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from .adapter import _token_embedding, _unwrap_ddp, _unwrap_model, get_diffusion_adapter
from .loss import (
    DiffusionHistoryCache,
    _chunk,
    _embed_distribution,
    _get_conditioner,
    _supports_logits_to_keep,
    _compute_encoder_ar_loss,
    supports_history_kv_cache,
)
from .mask import AllBlocksMaskSpec, SingleBlockMaskSpec, _allow_mask, align_seq_len, uses_flex_attention
from .objective import CanvasMeanObjective, UniformNoiseCorruption
from .sampler import _commit, _ddim_step, _temperature


def sigreg_loss(z: torch.Tensor, *, num_slices: int = 64, num_knots: int = 17, t_max: float = 3.0) -> torch.Tensor:
    """LeJEPA Sketched Isotropic Gaussian Regularizer (Epps-Pulley characteristic-function test).

    Minimized uniquely at ``z ~ N(0, I)`` across random 1D unit projections, preventing
    posterior collapse without EMA target networks or covariance matrix inversions.
    """
    flat = z.float().reshape(-1, z.shape[-1])
    n, d = flat.shape
    if n < 2:
        return flat.sum() * 0.0
    dirs = torch.randn((d, int(num_slices)), device=flat.device, dtype=torch.float32)
    dirs = F.normalize(dirs, dim=0)
    proj = flat @ dirs  # [N, S]
    t = torch.linspace(0.0, float(t_max), int(num_knots), device=flat.device, dtype=torch.float32)
    ang = proj.unsqueeze(-1) * t  # [N, S, K]
    ecf_real = torch.cos(ang).mean(dim=0)  # [S, K]
    ecf_imag = torch.sin(ang).mean(dim=0)  # [S, K]
    phi = torch.exp(-0.5 * (t**2))  # [K]
    integrand = ((ecf_real - phi) ** 2 + ecf_imag**2) * phi  # [S, K]
    # Multiply by 2 for symmetric integral over [-t_max, t_max]; mean over slices is batch-size invariant.
    return 2.0 * torch.trapz(integrand, t, dim=-1).mean()


def _final_norm_module(model) -> nn.Module | None:
    base = _unwrap_model(model)
    inner = getattr(base, "model", None)
    lang = getattr(inner, "language_model", None) if inner is not None else None
    for holder in (lang, inner, base):
        if holder is not None and hasattr(holder, "norm") and isinstance(holder.norm, nn.Module):
            return holder.norm
    return None


@contextmanager
def _capture_final_hidden(model, bucket: dict):
    norm = _final_norm_module(model)
    if norm is None:
        yield False
        return

    def _hook(_mod, _inp, out):
        bucket["hidden"] = out

    handle = norm.register_forward_hook(_hook)
    try:
        yield True
    finally:
        handle.remove()


class PosteriorPlanExtractor(nn.Module):
    """Perceiver cross-attention bottleneck extracting ``r`` continuous plan slots from a clean block."""

    def __init__(self, hidden_size: int, num_slots: int = 4, slot_dim: int = 256, num_heads: int = 4, eps: float = 1e-6):
        super().__init__()
        if slot_dim % num_heads != 0:
            raise ValueError(f"slot_dim ({slot_dim}) must be divisible by num_heads ({num_heads})")
        self.hidden_size = int(hidden_size)
        self.num_slots = int(num_slots)
        self.slot_dim = int(slot_dim)
        self.num_heads = int(num_heads)
        self.head_dim = self.slot_dim // self.num_heads

        self.in_norm = nn.RMSNorm(hidden_size, eps=eps)
        self.kv_proj = nn.Linear(hidden_size, slot_dim * 2, bias=False)
        self.queries = nn.Parameter(torch.randn(1, num_slots, slot_dim) * 0.02)
        self.q_norm = nn.RMSNorm(slot_dim, eps=eps)
        self.out_proj = nn.Linear(slot_dim, slot_dim, bias=False)
        self.ffn_norm = nn.RMSNorm(slot_dim, eps=eps)
        self.ffn_gate = nn.Linear(slot_dim, slot_dim * 2, bias=False)
        self.ffn_up = nn.Linear(slot_dim, slot_dim * 2, bias=False)
        self.ffn_down = nn.Linear(slot_dim * 2, slot_dim, bias=False)
        self.final_proj = nn.Linear(slot_dim, slot_dim, bias=True)

    def forward(self, clean_hidden: torch.Tensor, valid_mask: torch.Tensor | None = None) -> torch.Tensor:
        """Map ``clean_hidden [N, C, D]`` to posterior plan ``z_post [N, r, d_z]``."""
        n, c, _ = clean_hidden.shape
        x = self.in_norm(clean_hidden)
        kv = self.kv_proj(x).view(n, c, 2, self.num_heads, self.head_dim)
        k = kv[:, :, 0].transpose(1, 2)  # [N, H, C, Hd]
        v = kv[:, :, 1].transpose(1, 2)  # [N, H, C, Hd]

        q = self.q_norm(self.queries.expand(n, -1, -1)).view(n, self.num_slots, self.num_heads, self.head_dim).transpose(1, 2)
        attn_mask = None
        if valid_mask is not None:
            attn_mask = valid_mask[:, None, None, :].to(dtype=torch.bool)
        attn = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        attn = attn.transpose(1, 2).reshape(n, self.num_slots, self.slot_dim)
        h = self.queries.expand(n, -1, -1) + self.out_proj(attn)
        h_n = self.ffn_norm(h)
        h = h + self.ffn_down(F.gelu(self.ffn_gate(h_n), approximate="tanh") * self.ffn_up(h_n))
        return self.final_proj(h)


class PlanConditioner(nn.Module):
    """Zero-initialized cross-attention injecting ``r`` latent plan slots into canvas embeddings."""

    def __init__(self, hidden_size: int, slot_dim: int = 256, num_heads: int = 4, eps: float = 1e-6):
        super().__init__()
        if slot_dim % num_heads != 0:
            raise ValueError(f"slot_dim ({slot_dim}) must be divisible by num_heads ({num_heads})")
        self.hidden_size = int(hidden_size)
        self.slot_dim = int(slot_dim)
        self.num_heads = int(num_heads)
        self.head_dim = self.slot_dim // self.num_heads

        self.canvas_norm = nn.RMSNorm(hidden_size, eps=eps)
        self.plan_norm = nn.RMSNorm(slot_dim, eps=eps)
        self.q_proj = nn.Linear(hidden_size, slot_dim, bias=False)
        self.kv_proj = nn.Linear(slot_dim, slot_dim * 2, bias=False)
        self.out_proj = nn.Linear(slot_dim, hidden_size, bias=False)
        # Exact zero init guarantees step-0 output is bit-identical to the pre-trained backbone.
        nn.init.zeros_(self.out_proj.weight)
        self.last_delta_rms: float = 0.0
        self.last_base_rms: float = 0.0

    def forward(
        self,
        canvas_embeddings: torch.Tensor,
        plan: torch.Tensor,
        *,
        gate: torch.Tensor | float | None = None,
    ) -> torch.Tensor:
        """Inject ``plan [N, r, d_z]`` into ``canvas_embeddings [N, C, D]``, optionally scaled by ``gate``."""
        n, c, _ = canvas_embeddings.shape
        r = plan.shape[1]
        q = self.q_proj(self.canvas_norm(canvas_embeddings)).view(n, c, self.num_heads, self.head_dim).transpose(1, 2)
        p = self.plan_norm(plan.to(device=canvas_embeddings.device, dtype=canvas_embeddings.dtype))
        kv = self.kv_proj(p).view(n, r, 2, self.num_heads, self.head_dim)
        k = kv[:, :, 0].transpose(1, 2)
        v = kv[:, :, 1].transpose(1, 2)
        attn = F.scaled_dot_product_attention(q, k, v)
        attn = attn.transpose(1, 2).reshape(n, c, self.slot_dim)
        delta = self.out_proj(attn)
        if gate is not None:
            if isinstance(gate, torch.Tensor):
                g = gate.to(device=delta.device, dtype=delta.dtype)
                while g.ndim < delta.ndim:
                    g = g.unsqueeze(-1)
                delta = delta * g
            else:
                delta = delta * float(gate)
        with torch.no_grad():
            self.last_delta_rms = float(delta.detach().float().pow(2).mean().sqrt().item())
            self.last_base_rms = float(canvas_embeddings.detach().float().pow(2).mean().sqrt().item())
        return canvas_embeddings + delta


def _sinusoidal_time_emb(tau: torch.Tensor, dim: int) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=tau.device, dtype=torch.float32) / max(half, 1))
    args = tau.float()[:, None] * freqs[None, :]
    emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
    if dim % 2 == 1:
        emb = F.pad(emb, (0, 1))
    return emb


class _AdaLNDiTBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int = 4, eps: float = 1e-6):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False, eps=eps)
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.proj = nn.Linear(dim, dim, bias=False)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False, eps=eps)
        self.fc1 = nn.Linear(dim, dim * 4, bias=True)
        self.fc2 = nn.Linear(dim * 4, dim, bias=True)
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(dim, dim * 6, bias=True))
        nn.init.zeros_(self.ada[1].weight)
        nn.init.zeros_(self.ada[1].bias)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        shift1, scale1, gate1, shift2, scale2, gate2 = self.ada(cond).chunk(6, dim=-1)
        h = self.norm1(x) * (1.0 + scale1[:, None, :]) + shift1[:, None, :]
        n, r, d = h.shape
        qkv = self.qkv(h).view(n, r, 3, self.num_heads, self.head_dim)
        q, k, v = (qkv[:, :, i].transpose(1, 2) for i in range(3))
        attn = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(n, r, d)
        x = x + gate1[:, None, :] * self.proj(attn)

        h2 = self.norm2(x) * (1.0 + scale2[:, None, :]) + shift2[:, None, :]
        x = x + gate2[:, None, :] * self.fc2(F.gelu(self.fc1(h2), approximate="tanh"))
        return x


class LatentPlanFlowPrior(nn.Module):
    """Lightweight AdaLN-DiT Rectified Flow prior ``p_psi(z_b | ctx_b)`` over ``r`` plan slots."""

    def __init__(
        self,
        hidden_size: int,
        num_slots: int = 4,
        slot_dim: int = 256,
        num_layers: int = 3,
        num_heads: int = 4,
        model_dim: int | None = None,
    ):
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.num_slots = int(num_slots)
        self.slot_dim = int(slot_dim)
        self.model_dim = int(model_dim) if model_dim is not None else max(int(slot_dim), 128)
        eff_heads = num_heads if (self.model_dim % num_heads == 0) else 4

        self.in_proj = nn.Linear(self.slot_dim, self.model_dim, bias=True)
        self.ctx_norm = nn.RMSNorm(hidden_size * 2, eps=1e-6)
        self.ctx_proj = nn.Linear(hidden_size * 2, self.model_dim, bias=True)
        self.time_mlp = nn.Sequential(
            nn.Linear(self.model_dim, self.model_dim), nn.SiLU(), nn.Linear(self.model_dim, self.model_dim)
        )
        self.slot_pos = nn.Parameter(torch.randn(1, num_slots, self.model_dim) * 0.02)
        self.blocks = nn.ModuleList([_AdaLNDiTBlock(self.model_dim, num_heads=eff_heads) for _ in range(num_layers)])
        self.out_norm = nn.LayerNorm(self.model_dim, elementwise_affine=False, eps=1e-6)
        self.out_ada = nn.Sequential(nn.SiLU(), nn.Linear(self.model_dim, self.model_dim * 2, bias=True))
        self.out_head = nn.Linear(self.model_dim, self.slot_dim, bias=True)
        nn.init.zeros_(self.out_ada[1].weight)
        nn.init.zeros_(self.out_ada[1].bias)
        nn.init.zeros_(self.out_head.weight)
        nn.init.zeros_(self.out_head.bias)

    def predict_velocity(self, z_tau: torch.Tensor, tau: torch.Tensor, ctx: torch.Tensor) -> torch.Tensor:
        """Predict Rectified Flow velocity ``v_psi(z_tau, tau, ctx)``."""
        dtype = self.ctx_proj.weight.dtype
        cond = self.ctx_proj(self.ctx_norm(ctx.to(dtype=dtype))) + self.time_mlp(
            _sinusoidal_time_emb(tau, self.model_dim).to(dtype=dtype)
        )
        x = self.in_proj(z_tau.to(dtype=dtype)) + self.slot_pos
        for blk in self.blocks:
            x = blk(x, cond)
        shift, scale = self.out_ada(cond).chunk(2, dim=-1)
        x = self.out_norm(x) * (1.0 + scale[:, None, :]) + shift[:, None, :]
        return self.out_head(x)

    def flow_loss(
        self,
        z_target: torch.Tensor,
        ctx: torch.Tensor,
        *,
        cond_drop_prob: float = 0.1,
    ) -> torch.Tensor:
        """Rectified Flow MSE loss with optional context dropout for classifier-free guidance."""
        target = z_target.detach().float()
        n = target.shape[0]
        device = target.device
        eps = torch.randn_like(target)
        tau = torch.rand((n,), device=device, dtype=torch.float32)
        z_tau = (1.0 - tau[:, None, None]) * eps + tau[:, None, None] * target
        ctx_in = ctx
        if cond_drop_prob > 0.0:
            drop = torch.rand((n, 1), device=device) < float(cond_drop_prob)
            ctx_in = torch.where(drop, torch.zeros_like(ctx), ctx)
        vel_pred = self.predict_velocity(z_tau, tau, ctx_in).float()
        vel_target = target - eps
        return F.mse_loss(vel_pred, vel_target)

    @torch.no_grad()
    def sample(
        self,
        ctx: torch.Tensor,
        *,
        steps: int = 8,
        cfg_scale: float = 1.0,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Integrate Euler ODE from ``N(0, I)`` at ``tau=0`` to ``tau=1``."""
        n = ctx.shape[0]
        device = ctx.device
        if generator is not None:
            z = torch.randn((n, self.num_slots, self.slot_dim), device=device, dtype=torch.float32, generator=generator)
        else:
            z = torch.randn((n, self.num_slots, self.slot_dim), device=device, dtype=torch.float32)
        num_steps = max(1, int(steps))
        dt = 1.0 / float(num_steps)
        zeros_ctx = torch.zeros_like(ctx) if cfg_scale != 1.0 else None
        for i in range(num_steps):
            tau = torch.full((n,), i * dt, device=device, dtype=torch.float32)
            v = self.predict_velocity(z, tau, ctx).float()
            if cfg_scale != 1.0 and zeros_ctx is not None:
                v_uncond = self.predict_velocity(z, tau, zeros_ctx).float()
                v = v_uncond + float(cfg_scale) * (v - v_uncond)
            z = z + dt * v
        return z.to(dtype=ctx.dtype)


class LatentPlanModule(nn.Module):
    """Attachable bundle holding LP-BD posterior, zero-init conditioner, and flow prior."""

    def __init__(
        self,
        hidden_size: int,
        *,
        num_slots: int = 4,
        slot_dim: int = 256,
        prior_layers: int = 3,
        num_heads: int = 4,
    ):
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.num_slots = int(num_slots)
        self.slot_dim = int(slot_dim)
        self.posterior = PosteriorPlanExtractor(hidden_size, num_slots=num_slots, slot_dim=slot_dim, num_heads=num_heads)
        self.conditioner = PlanConditioner(hidden_size, slot_dim=slot_dim, num_heads=num_heads)
        self.prior = LatentPlanFlowPrior(
            hidden_size, num_slots=num_slots, slot_dim=slot_dim, num_layers=prior_layers, num_heads=num_heads
        )


def get_latent_plan_module(
    model,
    *,
    num_slots: int = 4,
    slot_dim: int = 256,
    prior_layers: int = 3,
    num_heads: int = 4,
) -> LatentPlanModule:
    """Return or lazily attach a ``LatentPlanModule`` on ``model``."""
    unwrapped = _unwrap_ddp(model)
    base = _unwrap_model(unwrapped)
    for holder in (unwrapped, base, getattr(base, "model", None)):
        if holder is not None and hasattr(holder, "latent_plan") and holder.latent_plan is not None:
            return holder.latent_plan
    text_config = getattr(base.config, "text_config", base.config)
    hidden_size = int(getattr(text_config, "hidden_size", 0) or base.config.hidden_size)
    emb = _token_embedding(unwrapped).weight
    mod = LatentPlanModule(
        hidden_size,
        num_slots=num_slots,
        slot_dim=slot_dim,
        prior_layers=prior_layers,
        num_heads=num_heads,
    ).to(device=emb.device, dtype=emb.dtype)
    unwrapped.latent_plan = mod
    return mod


class _PlanWrappedConditioner(nn.Module):
    """Applies ``SelfConditioner`` followed by per-block ``PlanConditioner`` without touching adapters."""

    def __init__(
        self,
        self_cond: nn.Module,
        plan_cond: PlanConditioner,
        z_blocks: torch.Tensor,
        canvas_size: int,
        *,
        time_gates: torch.Tensor | None = None,
    ):
        super().__init__()
        self.self_cond = self_cond
        self.plan_cond = plan_cond
        self.z_blocks = z_blocks  # [B, M, r, d_z]
        self.canvas_size = int(canvas_size)
        self.time_gates = time_gates  # [B, M] or None

    def forward(self, canvas_embeddings: torch.Tensor, signal: torch.Tensor) -> torch.Tensor:
        h = self.self_cond(canvas_embeddings, signal)
        b, total_c, d = h.shape
        m = total_c // self.canvas_size
        h_blk = h.reshape(b * m, self.canvas_size, d)
        z_blk = self.z_blocks[:, :m].reshape(b * m, self.z_blocks.shape[2], self.z_blocks.shape[3])
        g_blk = self.time_gates[:, :m].reshape(b * m) if self.time_gates is not None else None
        out = self.plan_cond(h_blk, z_blk, gate=g_blk)
        return out.reshape(b, total_c, d)


def extract_prefix_context(
    clean_hidden: torch.Tensor,
    clean_valid: torch.Tensor,
    prefix_limit: int,
    *,
    window: int = 64,
) -> torch.Tensor:
    """Build leakage-free ``[2*D]`` context vector strictly from positions ``< prefix_limit``."""
    lim = max(1, int(prefix_limit))
    slice_h = clean_hidden[:lim]
    slice_v = clean_valid[:lim]
    valid_idx = slice_v.nonzero(as_tuple=False).flatten()
    if valid_idx.numel() == 0:
        return clean_hidden.new_zeros((clean_hidden.shape[-1] * 2,))
    last_h = slice_h[int(valid_idx[-1].item())]
    recent_idx = valid_idx[-int(window) :]
    mean_h = slice_h.index_select(0, recent_idx).mean(dim=0)
    return torch.cat([last_h, mean_h], dim=-1)


@dataclass(frozen=True)
class LPBDConfig:
    num_slots: int = 4
    slot_dim: int = 256
    prior_layers: int = 3
    num_heads: int = 4
    fm_loss_weight: float = 1.0
    sigreg_weight: float = 0.05
    encoder_loss_weight: float = 0.0
    prior_prob: float = 0.35
    zero_prob: float = 0.15
    posterior_noise_std: float = 0.15
    prior_sample_steps: int = 4
    detach_clean_for_posterior: bool = False
    train_prior: bool = True
    time_gated_plan: bool = True
    time_gate_power: float = 1.0
    ce_chunk_size: int = 256


def _causal_clean_forward(model, clean_tokens: torch.Tensor, clean_valid: torch.Tensor, *, need_logits: bool):
    """Run one strictly causal encoder pass over clean prefix and return ``(hidden, logits_or_none)``."""
    batch, seq_len = clean_tokens.shape
    device = clean_tokens.device
    adapter = get_diffusion_adapter(model)
    dtype = _token_embedding(model).weight.dtype
    pos = (clean_valid.long().cumsum(dim=-1) - 1).clamp(min=0)
    q = torch.arange(seq_len, device=device)[:, None]
    k = torch.arange(seq_len, device=device)[None, :]
    allowed = ((q >= k)[None, :, :] & clean_valid[:, None, :])[:, None, :, :]
    base_cfg = _unwrap_model(model).config
    text_cfg = getattr(base_cfg, "text_config", base_cfg)
    window = getattr(text_cfg, "sliding_window", None)
    attn_mask = adapter.build_attention_mask(allowed, dtype, valid=clean_valid, sliding_window=window, positions=pos)

    captured: dict = {}
    extra = {}
    if not need_logits and _supports_logits_to_keep(model):
        extra["logits_to_keep"] = 1
    with _capture_final_hidden(model, captured) as hooked:
        if not hooked:
            extra["output_hidden_states"] = True
        out = model(
            input_ids=clean_tokens,
            attention_mask=attn_mask,
            position_ids=pos,
            use_cache=False,
            **extra,
        )
    hidden = captured["hidden"] if hooked else out.hidden_states[-1]
    logits = out.logits if need_logits else None
    return hidden, logits


def lp_bd_all_blocks_step(
    model,
    prompts: list[torch.Tensor],
    responses: list[torch.Tensor],
    *,
    canvas_size: int,
    num_canvases: int,
    pad_id: int,
    eos_id: int,
    time_eps: float = 1e-4,
    max_train_blocks: int = 6,
    cfg: LPBDConfig | None = None,
    use_self_cond: bool | None = None,
    pad_seq_len_divisible: int | None = None,
) -> tuple[torch.Tensor, dict]:
    """Staircase all-blocks LP-BD training step with posterior extraction, SIGReg, and Flow prior."""
    if not prompts:
        raise ValueError("Diffusion batch is empty.")
    lp_cfg = cfg or LPBDConfig()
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
    lp_mod = get_latent_plan_module(
        model,
        num_slots=lp_cfg.num_slots,
        slot_dim=lp_cfg.slot_dim,
        prior_layers=lp_cfg.prior_layers,
        num_heads=lp_cfg.num_heads,
    )

    batch_size = len(prompts)
    first_indices = torch.arange(num_canvases, device=device) * canvas_size

    # Full clean sequences include the last selected block so posterior can extract its hidden states,
    # while decoder attention and prior context strictly mask to positions < prefix_limit_m.
    full_clean_seqs: list[torch.Tensor] = []
    full_clean_valids: list[torch.Tensor] = []
    dec_clean_seqs: list[torch.Tensor] = []
    dec_clean_valids: list[torch.Tensor] = []
    noisy_seqs: list[torch.Tensor] = []
    noisy_targets: list[torch.Tensor] = []
    noisy_valids: list[torch.Tensor] = []
    noisy_pos_lists: list[torch.Tensor] = []
    prompt_lengths: list[int] = []
    start_blocks: list[int] = []
    num_sel_blocks: list[int] = []
    block_times_per_row: list[list[float]] = []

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

        full_resp_len = (start_blk + n_sel) * canvas_size
        dec_resp_len = (start_blk + n_sel - 1) * canvas_size
        p_valid = p != pad_id

        full_clean_seqs.append(torch.cat([p, canvas[:full_resp_len]], dim=0))
        full_clean_valids.append(torch.cat([p_valid, canvas_mask[:full_resp_len]], dim=0))
        dec_clean_seqs.append(torch.cat([p, canvas[:dec_resp_len]], dim=0) if dec_resp_len > 0 else p)
        dec_clean_valids.append(torch.cat([p_valid, canvas_mask[:dec_resp_len]], dim=0) if dec_resp_len > 0 else p_valid)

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

    # 1. Strictly causal encoder pass over full clean sequences -> hidden states (+ optional EncoderARLoss).
    max_full_clean = max(seq.numel() for seq in full_clean_seqs)
    full_clean_tokens = torch.full((batch_size, max_full_clean), pad_id, dtype=torch.long, device=device)
    full_clean_valid_batch = torch.zeros((batch_size, max_full_clean), dtype=torch.bool, device=device)
    for b in range(batch_size):
        flen = full_clean_seqs[b].numel()
        full_clean_tokens[b, :flen] = full_clean_seqs[b]
        full_clean_valid_batch[b, :flen] = full_clean_valids[b]

    need_enc_logits = float(lp_cfg.encoder_loss_weight) > 0.0
    clean_hidden, enc_logits = _causal_clean_forward(
        model, full_clean_tokens, full_clean_valid_batch, need_logits=need_enc_logits
    )
    clean_h_post = clean_hidden.detach() if lp_cfg.detach_clean_for_posterior else clean_hidden

    # 2. Extract per-block posterior z_post and strictly leakage-free prior context ctx.
    max_m = max(num_sel_blocks)
    blk_hidden_list: list[torch.Tensor] = []
    blk_valid_list: list[torch.Tensor] = []
    ctx_list: list[torch.Tensor] = []
    blk_coords: list[tuple[int, int]] = []

    for b in range(batch_size):
        p_len = prompt_lengths[b]
        s_blk = start_blocks[b]
        n_sel = num_sel_blocks[b]
        for m in range(n_sel):
            blk_start = p_len + (s_blk + m) * canvas_size
            blk_end = blk_start + canvas_size
            blk_hidden_list.append(clean_h_post[b, blk_start:blk_end])
            blk_valid_list.append(full_clean_valid_batch[b, blk_start:blk_end])
            # Context uses ONLY tokens strictly < blk_start (zero future leakage).
            ctx_list.append(extract_prefix_context(clean_hidden[b].detach(), full_clean_valid_batch[b], blk_start))
            blk_coords.append((b, m))

    blk_hidden_cat = torch.stack(blk_hidden_list, dim=0)  # [N_blk, C, D]
    blk_valid_cat = torch.stack(blk_valid_list, dim=0)  # [N_blk, C]
    ctx_cat = torch.stack(ctx_list, dim=0)  # [N_blk, 2*D]

    z_post_cat = lp_mod.posterior(blk_hidden_cat, blk_valid_cat)  # [N_blk, r, d_z]
    l_sigreg = sigreg_loss(z_post_cat)

    if lp_cfg.train_prior:
        l_fm = lp_mod.prior.flow_loss(z_post_cat, ctx_cat)
    else:
        l_fm = z_post_cat.sum() * 0.0

    # 3. Build 3-way mixed conditioning plan z_in (noisy posterior / prior sample / zero dropout).
    n_blk = z_post_cat.shape[0]
    u = torch.rand((n_blk,), device=device)
    use_zero = u < float(lp_cfg.zero_prob)
    use_prior = (~use_zero) & (u < float(lp_cfg.zero_prob + lp_cfg.prior_prob)) if lp_cfg.train_prior else torch.zeros_like(use_zero)
    z_in_cat = z_post_cat
    if float(lp_cfg.posterior_noise_std) > 0.0:
        z_in_cat = z_in_cat + torch.randn_like(z_in_cat) * float(lp_cfg.posterior_noise_std)
    if bool(use_prior.any()):
        p_idx = use_prior.nonzero(as_tuple=False).flatten()
        z_prior_sub = lp_mod.prior.sample(ctx_cat.index_select(0, p_idx), steps=lp_cfg.prior_sample_steps)
        z_in_cat = z_in_cat.clone()
        z_in_cat.index_copy_(0, p_idx, z_prior_sub.to(dtype=z_in_cat.dtype))
    if bool(use_zero.any()):
        z_in_cat = torch.where(use_zero[:, None, None], torch.zeros_like(z_in_cat), z_in_cat)

    z_blocks = torch.zeros((batch_size, max_m, lp_cfg.num_slots, lp_cfg.slot_dim), device=device, dtype=z_in_cat.dtype)
    for flat_i, (b, m) in enumerate(blk_coords):
        z_blocks[b, m] = z_in_cat[flat_i]

    time_gates: torch.Tensor | None = None
    if lp_cfg.time_gated_plan:
        time_gates = torch.zeros((batch_size, max_m), device=device, dtype=model_dtype)
        power = float(lp_cfg.time_gate_power)
        for b, r_times in enumerate(block_times_per_row):
            for m, t_val in enumerate(r_times):
                time_gates[b, m] = float(t_val) ** power

    # 4. Run staircase all-blocks decoder conditioned on SelfConditioner + PlanConditioner(z_blocks).
    raw_max_clean = max(seq.numel() for seq in dec_clean_seqs)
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
        clen = dec_clean_seqs[b].numel()
        nlen = noisy_seqs[b].numel()
        tokens[b, :clen] = dec_clean_seqs[b]
        clean_valid_batch[b, :clen] = dec_clean_valids[b]
        if clen > 0:
            position_ids[b, :clen] = (dec_clean_valids[b].long().cumsum(dim=-1) - 1).clamp(min=0)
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
    keep = max_noisy if _supports_logits_to_keep(model) else None

    # Pass-1 self-conditioning (50% rows or step-synced), conditioned on the same detached z_blocks.
    zero_signal = torch.zeros((batch_size, max_noisy, hidden_size), device=device, dtype=model_dtype)
    if use_self_cond is not None:
        use_sc_mask = torch.full((batch_size, 1, 1), bool(use_self_cond), dtype=torch.bool, device=device)
    else:
        use_sc_mask = torch.rand((batch_size, 1, 1), device=device) < 0.5

    if bool(use_sc_mask.any()):
        eval_model = _unwrap_ddp(model)
        active_idx = use_sc_mask.view(-1).nonzero(as_tuple=False).flatten()
        sub_tokens = tokens if active_idx.numel() == batch_size else tokens.index_select(0, active_idx)
        sub_zero = zero_signal if active_idx.numel() == batch_size else zero_signal.index_select(0, active_idx)
        sub_pos = position_ids if active_idx.numel() == batch_size else position_ids.index_select(0, active_idx)
        sub_masks = attn_masks if active_idx.numel() == batch_size else mask_spec.select_rows(active_idx).build_for_model(eval_model, model_dtype)
        sub_z = z_blocks.detach() if active_idx.numel() == batch_size else z_blocks.detach().index_select(0, active_idx)
        sub_g = (
            None
            if time_gates is None
            else (time_gates if active_idx.numel() == batch_size else time_gates.index_select(0, active_idx))
        )
        wrapped_p1 = _PlanWrappedConditioner(self_cond, lp_mod.conditioner, sub_z, canvas_size, time_gates=sub_g)
        extra_p1 = {"logits_to_keep": int(keep)} if keep is not None else {}
        with torch.no_grad():
            with adapter.forward_context(eval_model, sub_tokens, sub_zero, max_clean, wrapped_p1):
                first = eval_model(
                    input_ids=sub_tokens,
                    attention_mask=sub_masks,
                    position_ids=sub_pos,
                    use_cache=False,
                    **extra_p1,
                )
        first_logits = first.logits if keep is not None else first.logits[:, max_clean : max_clean + max_noisy]
        emb_first = _embed_distribution(token_embedding, first_logits, scale=adapter.embed_scale(eval_model))
        if active_idx.numel() == batch_size:
            signal = emb_first
        else:
            signal = zero_signal.clone()
            signal.index_copy_(0, active_idx, emb_first)
    else:
        signal = zero_signal

    # Pass-2 decoder forward with grad through both SelfConditioner and PlanConditioner(z_blocks).
    wrapped_p2 = _PlanWrappedConditioner(self_cond, lp_mod.conditioner, z_blocks, canvas_size, time_gates=time_gates)
    extra_p2 = {"logits_to_keep": int(keep)} if keep is not None else {}
    with adapter.forward_context(model, tokens, signal, max_clean, wrapped_p2):
        dec_out = model(
            input_ids=tokens,
            attention_mask=attn_masks,
            position_ids=position_ids,
            use_cache=False,
            **extra_p2,
        )
    noisy_logits = dec_out.logits if keep is not None else dec_out.logits[:, max_clean:]

    block_losses: list[torch.Tensor] = []
    for b in range(batch_size):
        n_sel = num_sel_blocks[b]
        for m in range(n_sel):
            sl = slice(m * canvas_size, (m + 1) * canvas_size)
            block_losses.append(
                objective.compute(noisy_logits[b, sl], noisy_targets[b][sl], noisy_valids[b][sl], chunk_size=lp_cfg.ce_chunk_size)
            )
    l_diff = torch.stack(block_losses).mean()

    total_loss = l_diff + float(lp_cfg.sigreg_weight) * l_sigreg
    if lp_cfg.train_prior and float(lp_cfg.fm_loss_weight) > 0.0:
        total_loss = total_loss + float(lp_cfg.fm_loss_weight) * l_fm

    parts = {
        "decoder_loss": float(l_diff.detach()),
        "fm_loss": float(l_fm.detach()),
        "sigreg_loss": float(l_sigreg.detach()),
        "z_post_std": float(z_post_cat.detach().float().std()),
        "plan_delta_rms": float(lp_mod.conditioner.last_delta_rms),
        "plan_delta_ratio": float(lp_mod.conditioner.last_delta_rms / max(lp_mod.conditioner.last_base_rms, 1e-6)),
        "trained_blocks": n_blk,
        "trained_tokens": n_blk * canvas_size,
    }
    if need_enc_logits and enc_logits is not None:
        l_enc, enc_toks = _compute_encoder_ar_loss(
            enc_logits, full_clean_tokens, full_clean_valid_batch, ce_chunk_size=lp_cfg.ce_chunk_size
        )
        total_loss = total_loss + float(lp_cfg.encoder_loss_weight) * l_enc
        parts["encoder_loss"] = float(l_enc.detach())
        parts["encoder_tokens"] = enc_toks

    return total_loss, parts


@torch.no_grad()
def lp_bd_sample_canvas(
    model,
    prompt: torch.Tensor,
    *,
    steps: int = 8,
    canvas_size: int = 256,
    pad_id: int = 0,
    vocab_size: int = 0,
    sampler: str = "entropy",
    temperature: float = 0.7,
    plan_mode: str = "prior",
    oracle_target: torch.Tensor | None = None,
    prior_steps: int = 8,
    plan_cfg_scale: float = 1.0,
    early_stop: bool = True,
    entropy_threshold: float = 0.005,
    explicit_plan: torch.Tensor | None = None,
    time_gated_plan: bool = True,
    time_gate_power: float = 1.0,
    history_cache: DiffusionHistoryCache | None = None,
    use_kv_cache: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sample one canvas conditioned on a continuous latent plan ``z_b``.

    ``plan_mode`` controls the scientific evaluation regime:
      - ``"prior"``: sample ``z_b`` purely from ``p_psi(z_b | prompt)`` (real deployment).
      - ``"oracle"``: extract ``z_b`` from ``oracle_target`` via ``q_phi`` (Stage-1 upper bound).
      - ``"zero"``: zero ``z_b`` (causal ablation proving decoder relies on ``z_b``).
      - ``"explicit"``: use caller-provided ``explicit_plan`` (branch diversity probe).
    """
    if plan_mode not in ("prior", "oracle", "zero", "explicit"):
        raise ValueError(f"Unknown plan_mode: {plan_mode}")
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
    lp_mod = get_latent_plan_module(model)

    prompt_2d = prompt.view(1, -1)
    prompt_valid = prompt_2d != pad_id
    history_len = int(prompt_2d.shape[1])

    active_cache = history_cache
    prefill_hidden: torch.Tensor | None = None
    if active_cache is None and use_kv_cache and supports_history_kv_cache(model):
        active_cache = DiffusionHistoryCache(model, pad_id=pad_id)
        captured_prefill: dict = {}
        with _capture_final_hidden(model, captured_prefill) as hooked:
            active_cache.prefill(prompt_2d[0])
        if hooked and "hidden" in captured_prefill and captured_prefill["hidden"].shape[1] == history_len:
            prefill_hidden = captured_prefill["hidden"]

    if plan_mode == "explicit":
        if explicit_plan is None:
            raise ValueError("explicit_plan must be provided when plan_mode='explicit'.")
        z_plan = explicit_plan.to(device=prompt.device, dtype=model_dtype)
        if z_plan.ndim == 2:
            z_plan = z_plan.unsqueeze(0).unsqueeze(0)
        elif z_plan.ndim == 3:
            z_plan = z_plan.unsqueeze(1)
    elif plan_mode == "zero":
        z_plan = torch.zeros((1, 1, lp_mod.num_slots, lp_mod.slot_dim), device=prompt.device, dtype=model_dtype)
    elif plan_mode == "oracle":
        if oracle_target is None:
            raise ValueError("oracle_target must be provided when plan_mode='oracle'.")
        tgt = oracle_target.to(device=prompt.device, dtype=torch.long).view(1, -1)[:, :canvas_size]
        if tgt.shape[1] < canvas_size:
            pad_tail = torch.full((1, canvas_size - tgt.shape[1]), pad_id, dtype=torch.long, device=prompt.device)
            tgt = torch.cat([tgt, pad_tail], dim=1)
        full_tok = torch.cat([prompt_2d, tgt], dim=1)
        full_val = torch.cat([prompt_valid, torch.ones_like(tgt, dtype=torch.bool)], dim=1)
        clean_h, _ = _causal_clean_forward(model, full_tok, full_val, need_logits=False)
        z_post = lp_mod.posterior(clean_h[:, history_len : history_len + canvas_size], torch.ones_like(tgt, dtype=torch.bool))
        z_plan = z_post.unsqueeze(1).to(dtype=model_dtype)
    else:
        if prefill_hidden is not None:
            clean_h = prefill_hidden
        else:
            clean_h, _ = _causal_clean_forward(model, prompt_2d, prompt_valid, need_logits=False)
        ctx = extract_prefix_context(clean_h[0], prompt_valid[0], history_len).unsqueeze(0)
        z_hat = lp_mod.prior.sample(ctx, steps=prior_steps, cfg_scale=plan_cfg_scale)
        z_plan = z_hat.unsqueeze(1).to(dtype=model_dtype)

    canvas = torch.randint(0, vocab_size, (1, canvas_size), device=prompt.device)
    sc_embeddings = torch.zeros((1, canvas_size, hidden_size), device=prompt.device, dtype=model_dtype)
    mean_entropy = torch.zeros((), device=prompt.device)
    ddim_times = torch.linspace(1.0 - 1e-6, 0.0, steps + 1, device=prompt.device) if sampler == "ddim" else None
    temp_scale = max(float(temperature), 1e-4) / 0.7
    embed_scale = adapter.embed_scale(model)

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

    for step in range(steps):
        is_final_step = (step + 1) >= steps
        step_gates = None
        if time_gated_plan:
            noise_prop = max(0.0, 1.0 - float(step) / float(max(steps, 1)))
            step_gates = torch.full((1, 1), noise_prop ** float(time_gate_power), device=prompt.device, dtype=model_dtype)
        wrapped = _PlanWrappedConditioner(self_cond, lp_mod.conditioner, z_plan, canvas_size, time_gates=step_gates)
        if active_cache is not None:
            logits = active_cache.denoise_step_logits(canvas[0], sc_embeddings=sc_embeddings, conditioner=wrapped)
        else:
            tokens = torch.cat([prompt_2d, canvas], dim=1)
            with adapter.forward_context(model, tokens, sc_embeddings, history_len, wrapped):
                out = model(input_ids=tokens, attention_mask=attn_mask, position_ids=pos, use_cache=False, **extra)
            logits = out.logits if keep is not None else out.logits[:, history_len : history_len + canvas_size]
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

    return canvas, mean_entropy.detach(), z_plan.detach()
