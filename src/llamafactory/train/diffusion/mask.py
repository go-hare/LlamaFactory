"""Block-sparse FlexAttention BlockMask and 4D dense mask builders for block diffusion.

Provides a single source of truth for single-block and staircase all-blocks
attention geometry. When the backbone runs with ``attn_implementation="flex_attention"``
on CUDA, ``BlockMask`` is constructed directly from O(B*L) index metadata without
ever materializing an O(B*L^2) dense attention mask tensor. On SDPA/eager/CPU,
the identical rule materializes the standard 4D additive mask.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from .adapter import _unwrap_model, get_diffusion_adapter

try:
    from torch.nn.attention.flex_attention import BlockMask, create_block_mask
except ImportError:  # pragma: no cover
    BlockMask = None  # type: ignore[assignment]
    create_block_mask = None  # type: ignore[assignment]


def is_flex_attention_available() -> bool:
    return create_block_mask is not None and BlockMask is not None


def uses_flex_attention(model, *, device: torch.device | None = None) -> bool:
    """Return True when the model is configured for FlexAttention on a supported device."""
    if not is_flex_attention_available():
        return False
    base = _unwrap_model(model)
    cfg = getattr(base, "config", None)
    text_cfg = getattr(cfg, "text_config", cfg)
    impl = getattr(text_cfg, "_attn_implementation", None) or getattr(cfg, "_attn_implementation", None)
    if impl != "flex_attention":
        return False
    if device is not None and device.type != "cuda":
        return False
    return True


def _allow_mask(
    prompt_valid: torch.Tensor,
    canvas_valid: torch.Tensor,
    *,
    canvas_bidirectional: bool,
) -> torch.Tensor:
    """True means attend. Prompt is causal and cannot see the canvas.

    Canvas queries see the real prompt. Training makes the valid canvas
    bidirectional; causal mode keeps pads after the response hidden.
    """
    batch, prompt_len = prompt_valid.shape
    canvas_len = canvas_valid.shape[1]
    device = prompt_valid.device
    query = torch.arange(prompt_len, device=device)[:, None]
    key = torch.arange(prompt_len, device=device)[None, :]
    prompt_prompt = (query >= key)[None, :, :] & prompt_valid[:, None, :]
    prompt_canvas = torch.zeros(batch, prompt_len, canvas_len, dtype=torch.bool, device=device)
    canvas_prompt = prompt_valid[:, None, :] & canvas_valid[:, :, None]
    if canvas_bidirectional:
        canvas_canvas = canvas_valid[:, None, :] & canvas_valid[:, :, None]
    else:
        canvas_query = torch.arange(canvas_len, device=device)[:, None]
        canvas_key = torch.arange(canvas_len, device=device)[None, :]
        canvas_canvas = (canvas_query >= canvas_key)[None, :, :] & canvas_valid[:, None, :]
    top = torch.cat([prompt_prompt, prompt_canvas], dim=2)
    bottom = torch.cat([canvas_prompt, canvas_canvas], dim=2)
    return torch.cat([top, bottom], dim=1)[:, None, :, :]


def _build_all_blocks_mask(
    clean_valid: torch.Tensor,
    noisy_valid: torch.Tensor,
    prompt_lengths: list[int] | torch.Tensor,
    start_blocks: list[int] | torch.Tensor,
    num_sel_blocks: list[int] | torch.Tensor,
    canvas_size: int,
) -> torch.Tensor:
    """Build exact staircase block-diffusion boolean mask ``[B, 1, C_len + N_len, C_len + N_len]``."""
    batch, max_clean = clean_valid.shape
    max_noisy = noisy_valid.shape[1]
    device = clean_valid.device
    total = max_clean + max_noisy
    allowed = torch.zeros((batch, 1, total, total), dtype=torch.bool, device=device)

    if max_clean > 0:
        cq = torch.arange(max_clean, device=device)[:, None]
        ck = torch.arange(max_clean, device=device)[None, :]
        allowed[:, 0, :max_clean, :max_clean] = (cq >= ck)[None, :, :] & clean_valid[:, None, :]

    p_list = prompt_lengths.tolist() if isinstance(prompt_lengths, torch.Tensor) else prompt_lengths
    s_list = start_blocks.tolist() if isinstance(start_blocks, torch.Tensor) else start_blocks
    n_list = num_sel_blocks.tolist() if isinstance(num_sel_blocks, torch.Tensor) else num_sel_blocks
    clean_pos = torch.arange(max_clean, device=device)
    for b in range(batch):
        p_len = int(p_list[b])
        s_blk = int(s_list[b])
        n_blk = int(n_list[b])
        c_val = clean_valid[b]
        for m in range(n_blk):
            q_start = max_clean + m * canvas_size
            q_end = q_start + canvas_size
            q_valid = noisy_valid[b, m * canvas_size : (m + 1) * canvas_size]
            prefix_limit = p_len + (s_blk + m) * canvas_size
            if max_clean > 0 and prefix_limit > 0:
                k_clean_ok = c_val & (clean_pos < prefix_limit)
                allowed[b, 0, q_start:q_end, :max_clean] = q_valid[:, None] & k_clean_ok[None, :]
            allowed[b, 0, q_start:q_end, q_start:q_end] = q_valid[:, None] & q_valid[None, :]

    return allowed


def align_seq_len(seq_len: int, multiple: int | None) -> int:
    """Round ``seq_len`` up to the nearest multiple of ``multiple`` (no-op if <= 1)."""
    if multiple is None or int(multiple) <= 1:
        return int(seq_len)
    m = int(multiple)
    return ((int(seq_len) + m - 1) // m) * m


def _resolve_text_positions(valid: torch.Tensor, positions: torch.Tensor | None) -> torch.Tensor:
    """Return 2D ``[B, L]`` semantic token positions for sliding-window distance checks."""
    if positions is not None:
        pos = positions[0] if positions.ndim >= 3 else positions
        return pos.to(device=valid.device, dtype=torch.long)
    return (valid.long().cumsum(dim=-1) - 1).clamp(min=0)


def _select_positions_rows(positions: torch.Tensor | None, active_idx: torch.Tensor) -> torch.Tensor | None:
    if positions is None:
        return None
    return positions.index_select(1 if positions.ndim >= 3 else 0, active_idx)


def _wrap_block_mask_for_model(adapter, full_bm, sliding_bm):
    if sliding_bm is not None:
        return {"full_attention": full_bm, "sliding_attention": sliding_bm}
    if adapter.expects_dict_mask():
        return {"full_attention": full_bm}
    return full_bm


@dataclass(frozen=True)
class SingleBlockMaskSpec:
    """Compact O(B*L) specification for single-block diffusion attention."""

    history_valid: torch.Tensor
    canvas_valid: torch.Tensor
    sliding_window: int | None = None
    positions: torch.Tensor | None = None

    @property
    def valid_batch(self) -> torch.Tensor:
        return torch.cat([self.history_valid, self.canvas_valid], dim=1)

    def select_rows(self, active_idx: torch.Tensor) -> SingleBlockMaskSpec:
        return SingleBlockMaskSpec(
            history_valid=self.history_valid.index_select(0, active_idx),
            canvas_valid=self.canvas_valid.index_select(0, active_idx),
            sliding_window=self.sliding_window,
            positions=_select_positions_rows(self.positions, active_idx),
        )

    def to_dense_allowed(self) -> torch.Tensor:
        batch, max_hist = self.history_valid.shape
        canvas_size = self.canvas_valid.shape[1]
        total = max_hist + canvas_size
        allowed = torch.zeros((batch, 1, total, total), dtype=torch.bool, device=self.history_valid.device)
        hist_causal = _allow_mask(self.history_valid, self.canvas_valid[:, :0], canvas_bidirectional=False)
        allowed[:, :, :max_hist, :max_hist] = hist_causal
        full_canvas_allow = _allow_mask(self.history_valid, self.canvas_valid, canvas_bidirectional=True)
        allowed[:, :, max_hist:, :] = full_canvas_allow[:, :, max_hist:, :]
        return allowed

    def to_flex_block_mask(self, *, sliding: bool = False):
        if not is_flex_attention_available():
            raise RuntimeError("PyTorch FlexAttention is not available in this environment.")
        valid = self.valid_batch
        batch, total = valid.shape
        max_hist = int(self.history_valid.shape[1])
        win = self.sliding_window
        pos_2d = _resolve_text_positions(valid, self.positions) if (sliding and win is not None) else None
        has_hist_prefix = (
            (self.history_valid.long().cumsum(dim=-1) > 0)
            if max_hist > 0
            else torch.zeros((batch, 1), dtype=torch.bool, device=valid.device)
        )
        max_hist_idx = max(max_hist - 1, 0)

        def mask_mod(b, h, q_idx, kv_idx):
            del h
            # Rounded FlexAttention Triton tiles can probe indices >= total; clamp before indexing.
            in_bounds = (q_idx < total) & (kv_idx < total)
            q_safe = q_idx.clamp(min=0, max=total - 1)
            k_safe = kv_idx.clamp(min=0, max=total - 1)
            k_valid = valid[b, k_safe]
            q_valid = valid[b, q_safe]
            q_in_hist = q_safe < max_hist
            k_in_hist = k_safe < max_hist
            hist_allow = q_in_hist & k_in_hist & (k_safe <= q_safe) & k_valid
            canvas_allow = (~q_in_hist) & q_valid & k_valid
            ok = hist_allow | canvas_allow
            if pos_2d is not None and win is not None:
                ok = ok & ((pos_2d[b, q_safe] - pos_2d[b, k_safe]).abs() < win)
            # Isolated all-masked rows keep a diagonal self-edge to avoid NaN softmax gradients on CUDA.
            q_hist_safe = q_safe.clamp(max=max_hist_idx)
            row_empty = torch.where(q_in_hist, ~has_hist_prefix[b, q_hist_safe], ~q_valid)
            ok = ok | (row_empty & (q_idx == kv_idx))
            return ok & in_bounds

        return create_block_mask(
            mask_mod,
            B=batch,
            H=None,
            Q_LEN=total,
            KV_LEN=total,
            device=valid.device,
            _compile=False,
        )

    def build_for_model(self, model, dtype: torch.dtype, *, use_flex: bool | None = None):
        adapter = get_diffusion_adapter(model)
        flex = uses_flex_attention(model, device=self.history_valid.device) if use_flex is None else bool(use_flex)
        if flex:
            full_bm = self.to_flex_block_mask(sliding=False)
            sliding_bm = (
                self.to_flex_block_mask(sliding=True)
                if (adapter.uses_sliding_attention() and self.sliding_window is not None)
                else (full_bm if adapter.uses_sliding_attention() else None)
            )
            return _wrap_block_mask_for_model(adapter, full_bm, sliding_bm)
        return adapter.build_attention_mask(
            self.to_dense_allowed(),
            dtype,
            valid=self.valid_batch,
            sliding_window=self.sliding_window,
            positions=self.positions,
        )


@dataclass(frozen=True)
class AllBlocksMaskSpec:
    """Compact O(B*L) specification for staircase all-blocks diffusion attention."""

    clean_valid: torch.Tensor
    noisy_valid: torch.Tensor
    prompt_lengths: torch.Tensor
    start_blocks: torch.Tensor
    num_sel_blocks: torch.Tensor
    canvas_size: int
    sliding_window: int | None = None
    positions: torch.Tensor | None = None

    @property
    def valid_batch(self) -> torch.Tensor:
        return torch.cat([self.clean_valid, self.noisy_valid], dim=1)

    def select_rows(self, active_idx: torch.Tensor) -> AllBlocksMaskSpec:
        return AllBlocksMaskSpec(
            clean_valid=self.clean_valid.index_select(0, active_idx),
            noisy_valid=self.noisy_valid.index_select(0, active_idx),
            prompt_lengths=self.prompt_lengths.index_select(0, active_idx),
            start_blocks=self.start_blocks.index_select(0, active_idx),
            num_sel_blocks=self.num_sel_blocks.index_select(0, active_idx),
            canvas_size=self.canvas_size,
            sliding_window=self.sliding_window,
            positions=_select_positions_rows(self.positions, active_idx),
        )

    def to_dense_allowed(self) -> torch.Tensor:
        return _build_all_blocks_mask(
            self.clean_valid,
            self.noisy_valid,
            self.prompt_lengths,
            self.start_blocks,
            self.num_sel_blocks,
            self.canvas_size,
        )

    def to_flex_block_mask(self, *, sliding: bool = False):
        if not is_flex_attention_available():
            raise RuntimeError("PyTorch FlexAttention is not available in this environment.")
        valid = self.valid_batch
        batch, total = valid.shape
        max_clean = int(self.clean_valid.shape[1])
        canvas_size = int(self.canvas_size)
        p_lens = self.prompt_lengths
        s_blks = self.start_blocks
        n_blks = self.num_sel_blocks
        win = self.sliding_window
        pos_2d = _resolve_text_positions(valid, self.positions) if (sliding and win is not None) else None
        has_clean_prefix = (
            (self.clean_valid.long().cumsum(dim=-1) > 0)
            if max_clean > 0
            else torch.zeros((batch, 1), dtype=torch.bool, device=valid.device)
        )
        max_clean_idx = max(max_clean - 1, 0)

        def mask_mod(b, h, q_idx, kv_idx):
            del h
            # Rounded FlexAttention Triton tiles can probe indices >= total; clamp before indexing.
            in_bounds = (q_idx < total) & (kv_idx < total)
            q_safe = q_idx.clamp(min=0, max=total - 1)
            k_safe = kv_idx.clamp(min=0, max=total - 1)
            q_is_clean = q_safe < max_clean
            k_is_clean = k_safe < max_clean
            k_valid = valid[b, k_safe]
            q_valid = valid[b, q_safe]
            clean_allow = q_is_clean & k_is_clean & (k_safe <= q_safe) & k_valid

            q_rel = (q_safe - max_clean).clamp(min=0)
            k_rel = (k_safe - max_clean).clamp(min=0)
            q_blk = q_rel // canvas_size
            k_blk = k_rel // canvas_size
            in_sel = q_blk < n_blks[b]
            prefix_limit = p_lens[b] + (s_blks[b] + q_blk) * canvas_size
            noisy_to_clean = k_is_clean & (k_safe < prefix_limit) & k_valid
            noisy_to_noisy = (~k_is_clean) & (k_blk == q_blk) & k_valid
            noisy_allow = (~q_is_clean) & in_sel & q_valid & (noisy_to_clean | noisy_to_noisy)

            ok = clean_allow | noisy_allow
            if pos_2d is not None and win is not None:
                ok = ok & ((pos_2d[b, q_safe] - pos_2d[b, k_safe]).abs() < win)
            # Isolated all-masked rows keep a diagonal self-edge to avoid NaN softmax gradients on CUDA.
            q_clean_safe = q_safe.clamp(max=max_clean_idx)
            row_empty = torch.where(q_is_clean, ~has_clean_prefix[b, q_clean_safe], (~in_sel) | (~q_valid))
            ok = ok | (row_empty & (q_idx == kv_idx))
            return ok & in_bounds

        return create_block_mask(
            mask_mod,
            B=batch,
            H=None,
            Q_LEN=total,
            KV_LEN=total,
            device=valid.device,
            _compile=False,
        )

    def build_for_model(self, model, dtype: torch.dtype, *, use_flex: bool | None = None):
        adapter = get_diffusion_adapter(model)
        flex = uses_flex_attention(model, device=self.clean_valid.device) if use_flex is None else bool(use_flex)
        if flex:
            full_bm = self.to_flex_block_mask(sliding=False)
            sliding_bm = (
                self.to_flex_block_mask(sliding=True)
                if (adapter.uses_sliding_attention() and self.sliding_window is not None)
                else (full_bm if adapter.uses_sliding_attention() else None)
            )
            return _wrap_block_mask_for_model(adapter, full_bm, sliding_bm)
        return adapter.build_attention_mask(
            self.to_dense_allowed(),
            dtype,
            valid=self.valid_batch,
            sliding_window=self.sliding_window,
            positions=self.positions,
        )
