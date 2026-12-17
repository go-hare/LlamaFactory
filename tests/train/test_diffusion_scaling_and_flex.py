"""Tests for FlexAttention BlockMask bit-exact parity, multi-GPU workflow.py, and 2-rank DDP pilot."""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from torch.nn.attention.flex_attention import BlockMask, flex_attention
from transformers import (
    Gemma4Config,
    Gemma4ForConditionalGeneration,
    Gemma4TextConfig,
    LlamaConfig,
    LlamaForCausalLM,
    Qwen3Config,
    Qwen3ForCausalLM,
    Seq2SeqTrainingArguments,
)

from llamafactory.train.diffusion.adapter import Gemma4Adapter, _is_sharded_wrapper
from llamafactory.train.diffusion.loss import (
    _get_conditioner,
    diffusion_all_blocks_step,
    diffusion_batch_step,
    prepare_conversion_training,
    step_self_cond_decision,
)
from llamafactory.train.diffusion.mask import AllBlocksMaskSpec, SingleBlockMaskSpec
from llamafactory.train.diffusion.objective import chunked_cross_entropy_sum
from llamafactory.train.diffusion.workflow import DiffusionJsonl, DiffusionTrainer


ROOT = Path(__file__).resolve().parents[2]


def _dense_sliding(allowed: torch.Tensor, positions: torch.Tensor, window: int) -> torch.Tensor:
    distance = (positions[:, :, None] - positions[:, None, :]).abs()
    return allowed & (distance < window)[:, None, :, :]


def _add_isolated_self_edge(allowed: torch.Tensor) -> torch.Tensor:
    out = allowed.clone()
    empty = ~out.any(dim=-1)
    if empty.any():
        b_idx, h_idx, q_idx = empty.nonzero(as_tuple=True)
        out[b_idx, h_idx, q_idx, q_idx] = True
    return out


def _block_mask_to_bool(bm: BlockMask, q_len: int, kv_len: int, batch: int) -> torch.Tensor:
    q = torch.arange(q_len, device=bm.kv_num_blocks.device)
    k = torch.arange(kv_len, device=bm.kv_num_blocks.device)
    rows = []
    for b in range(batch):
        grid = bm.mask_mod(
            torch.full((q_len, kv_len), b, dtype=torch.long, device=q.device),
            torch.zeros((q_len, kv_len), dtype=torch.long, device=q.device),
            q[:, None].expand(q_len, kv_len),
            k[None, :].expand(q_len, kv_len),
        )
        rows.append(grid)
    return torch.stack(rows, dim=0).unsqueeze(1)


def test_single_block_flex_mask_bit_exact_parity_and_sdpa_equivalence():
    torch.manual_seed(13)
    B, max_hist, C = 3, 10, 6
    total = max_hist + C
    hist_valid = torch.zeros((B, max_hist), dtype=torch.bool)
    hist_valid[0, :4] = True
    hist_valid[1, :10] = True
    hist_valid[2, :7] = True
    canvas_valid = torch.ones((B, C), dtype=torch.bool)
    canvas_valid[2, 4:] = False

    spec = SingleBlockMaskSpec(history_valid=hist_valid, canvas_valid=canvas_valid, sliding_window=5)
    dense_full = spec.to_dense_allowed()
    bm_full = spec.to_flex_block_mask(sliding=False)
    assert isinstance(bm_full, BlockMask)
    assert torch.equal(_block_mask_to_bool(bm_full, total, total, B), _add_isolated_self_edge(dense_full))

    # Verify OOB tile probing (Triton rounds Q_LEN/KV_LEN up to BLOCK_SIZE=128) never crashes and returns False.
    oob_q = torch.tensor([total, total + 5, 0], dtype=torch.long)
    oob_k = torch.tensor([0, total + 5, total], dtype=torch.long)
    oob_res = bm_full.mask_mod(torch.zeros_like(oob_q), torch.zeros_like(oob_q), oob_q, oob_k)
    assert not bool(oob_res.any())

    positions = (spec.valid_batch.long().cumsum(dim=-1) - 1).clamp(min=0)
    dense_slide = _dense_sliding(dense_full, positions, 5)
    bm_slide = spec.to_flex_block_mask(sliding=True)
    assert torch.equal(_block_mask_to_bool(bm_slide, total, total, B), _add_isolated_self_edge(dense_slide))

    # Row selection parity (Pass-1 50% self-conditioning sub-batch)
    idx = torch.tensor([0, 2], dtype=torch.long)
    sub = spec.select_rows(idx)
    assert torch.equal(
        _block_mask_to_bool(sub.to_flex_block_mask(sliding=False), total, total, 2),
        _add_isolated_self_edge(dense_full[idx]),
    )

    # Numerical attention output parity: eager flex_attention vs dense SDPA on valid rows
    q = torch.randn(2, 4, total, 8)
    k = torch.randn(2, 4, total, 8)
    v = torch.randn(2, 4, total, 8)
    valid_spec = SingleBlockMaskSpec(history_valid=hist_valid[:2], canvas_valid=canvas_valid[:2])
    out_flex = flex_attention(q, k, v, block_mask=valid_spec.to_flex_block_mask(sliding=False))
    out_sdpa = F.scaled_dot_product_attention(q, k, v, attn_mask=valid_spec.to_dense_allowed())
    torch.testing.assert_close(out_flex, out_sdpa, atol=1e-5, rtol=1e-5)


def test_all_blocks_flex_mask_bit_exact_parity_and_sdpa_equivalence():
    torch.manual_seed(29)
    B, C = 3, 4
    max_clean, max_noisy = 14, 12
    total = max_clean + max_noisy
    clean_valid = torch.zeros((B, max_clean), dtype=torch.bool)
    noisy_valid = torch.zeros((B, max_noisy), dtype=torch.bool)

    # Row 0: prompt=4, start_blk=0, 3 blocks (clean prefix has prompt + 2 blocks = 12)
    clean_valid[0, :12] = True
    noisy_valid[0, :12] = True
    # Row 1: prompt=6, start_blk=1, 2 blocks (clean prefix has prompt + 2 blocks = 14)
    clean_valid[1, :14] = True
    noisy_valid[1, :8] = True
    # Row 2: prompt=3, start_blk=0, 1 block (clean prefix has prompt only = 3)
    clean_valid[2, :3] = True
    noisy_valid[2, :4] = True

    # Construct real semantic RoPE position_ids matching diffusion_all_blocks_step:
    # noisy blocks share the semantic positions of the response blocks they denoise.
    positions = torch.zeros((B, total), dtype=torch.long)
    positions[0, :12] = torch.arange(12)
    positions[0, max_clean : max_clean + 12] = torch.arange(4, 16)
    positions[1, :14] = torch.arange(14)
    positions[1, max_clean : max_clean + 8] = torch.arange(10, 18)
    positions[2, :3] = torch.arange(3)
    positions[2, max_clean : max_clean + 4] = torch.arange(3, 7)

    spec = AllBlocksMaskSpec(
        clean_valid=clean_valid,
        noisy_valid=noisy_valid,
        prompt_lengths=torch.tensor([4, 6, 3], dtype=torch.long),
        start_blocks=torch.tensor([0, 1, 0], dtype=torch.long),
        num_sel_blocks=torch.tensor([3, 2, 1], dtype=torch.long),
        canvas_size=C,
        sliding_window=6,
        positions=positions,
    )
    dense_full = spec.to_dense_allowed()
    bm_full = spec.to_flex_block_mask(sliding=False)
    assert torch.equal(_block_mask_to_bool(bm_full, total, total, B), _add_isolated_self_edge(dense_full))

    # OOB Triton tile indices must never raise IndexError and must evaluate to False.
    oob_q = torch.tensor([total, total + 11, 2], dtype=torch.long)
    oob_k = torch.tensor([1, total + 11, total], dtype=torch.long)
    oob_res = bm_full.mask_mod(torch.zeros_like(oob_q), torch.zeros_like(oob_q), oob_q, oob_k)
    assert not bool(oob_res.any())

    dense_slide = _dense_sliding(dense_full, positions, 6)
    bm_slide = spec.to_flex_block_mask(sliding=True)
    assert torch.equal(_block_mask_to_bool(bm_slide, total, total, B), _add_isolated_self_edge(dense_slide))

    # P0-1 regression: noisy_blk0[0] of row 0 (real pos 4, at seq idx max_clean=14) MUST attend
    # to prompt[0..3] (real pos 0..3, distances 4,3,2,1 < window=6) in BOTH dense Gemma4 & Flex!
    g4_masks = Gemma4Adapter().build_attention_mask(dense_full, torch.float32, valid=spec.valid_batch, sliding_window=6, positions=positions)
    g4_slide = g4_masks["sliding_attention"][0, 0] == 0.0
    assert g4_slide[max_clean, :4].all().item() is True
    assert _block_mask_to_bool(bm_slide, total, total, B)[0, 0, max_clean, :4].all().item() is True

    # Verify numerical parity on rows whose active queries are all non-empty
    q = torch.randn(B, 4, total, 8)
    k = torch.randn(B, 4, total, 8)
    v = torch.randn(B, 4, total, 8)
    out_flex = flex_attention(q, k, v, block_mask=bm_full)
    # Check active noisy slices against SDPA
    for b, n_blk in enumerate((3, 2, 1)):
        act = slice(max_clean, max_clean + n_blk * C)
        out_sdpa_b = F.scaled_dot_product_attention(
            q[b : b + 1, :, act], k[b : b + 1], v[b : b + 1], attn_mask=dense_full[b : b + 1, :, act]
        )
        torch.testing.assert_close(out_flex[b : b + 1, :, act], out_sdpa_b, atol=1e-5, rtol=1e-5)


def test_mask_spec_wraps_block_mask_correctly_per_backbone():
    spec = SingleBlockMaskSpec(
        history_valid=torch.ones((1, 4), dtype=torch.bool),
        canvas_valid=torch.ones((1, 4), dtype=torch.bool),
        sliding_window=4,
    )
    qwen = Qwen3ForCausalLM(
        Qwen3Config(vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1, head_dim=8)
    )
    m_qwen = spec.build_for_model(qwen, torch.float32, use_flex=True)
    assert isinstance(m_qwen, dict) and isinstance(m_qwen["full_attention"], BlockMask)

    llama = LlamaForCausalLM(
        LlamaConfig(vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1)
    )
    m_llama = spec.build_for_model(llama, torch.float32, use_flex=True)
    assert isinstance(m_llama, BlockMask)

    gemma = Gemma4ForConditionalGeneration(
        Gemma4Config(
            text_config=Gemma4TextConfig(
                vocab_size=32,
                hidden_size=16,
                intermediate_size=32,
                num_hidden_layers=2,
                num_attention_heads=2,
                num_key_value_heads=1,
                head_dim=8,
                hidden_size_per_layer_input=4,
                sliding_window=4,
                layer_types=["sliding_attention", "full_attention"],
            )
        )
    )
    m_gemma = spec.build_for_model(gemma, torch.float32, use_flex=True)
    assert isinstance(m_gemma, dict)
    assert isinstance(m_gemma["full_attention"], BlockMask)
    assert isinstance(m_gemma["sliding_attention"], BlockMask)


def test_workflow_trainer_all_blocks_multimodal_and_ddp_wrapper_save(tmp_path: Path):
    from test_qwen3_vl_diffusion import make_mm_prompt, tiny_qwen3_vl

    model = tiny_qwen3_vl("eager", freeze_vision=True).train()
    args = Seq2SeqTrainingArguments(output_dir=str(tmp_path / "out"), report_to="none", use_cpu=True)
    trainer = DiffusionTrainer(
        model=model,
        args=args,
        canvas_size=4,
        num_canvases=3,
        pad_id=0,
        eos_id=1,
        training_mode="all-blocks",
        max_train_blocks=2,
    )
    p_img, mm = make_mm_prompt(5)
    p_txt = torch.tensor([2, 3, 4, 5], dtype=torch.long)
    resp = torch.tensor([10, 11, 12, 13, 14, 15, 1], dtype=torch.long)

    # Simulate DDP wrapper (.module) and verify compute_loss + _save unwrap cleanly.
    class _FakeDDP(torch.nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.module = inner

        def forward(self, *f_args, **f_kwargs):
            return self.module(*f_args, **f_kwargs)

    ddp_wrapped = _FakeDDP(model)
    torch.manual_seed(0)
    loss = trainer.compute_loss(
        ddp_wrapped,
        {"prompt": [p_img, p_txt], "response": [resp, resp], "multimodal": [mm, None]},
    )
    assert torch.isfinite(loss)
    loss.backward()
    assert all(p.grad is None for p in model.model.visual.parameters())
    assert any(p.grad is not None and torch.count_nonzero(p.grad) > 0 for p in model.model.language_model.parameters())
    assert all(p.grad is not None for p in _get_conditioner(ddp_wrapped).parameters())

    assert _get_conditioner(ddp_wrapped) is _get_conditioner(model)
    trainer.model_wrapped = ddp_wrapped
    save_dir = tmp_path / "ckpt_ddp"
    trainer._save(str(save_dir))
    assert (save_dir / "self_conditioner.safetensors").is_file()


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def test_pilot_two_rank_ddp_end_to_end_gloo(tmp_path: Path):
    """Launch 2 real DDP processes (gloo) running run_qwen3_conversion_pilot.py in all-blocks mode."""
    out_dir = tmp_path / "ddp_2rank"
    port = _free_port()
    base_cmd = [
        sys.executable,
        str(ROOT / "scripts/run_qwen3_conversion_pilot.py"),
        "--tiny",
        "--training-mode",
        "all-blocks",
        "--max-train-blocks",
        "4",
        "--lora-rank",
        "0",
        "--optimizer-mode",
        "gpu-adamw",
        "--out",
        str(out_dir),
        "--max-steps",
        "2",
        "--micro-batch",
        "1",
        "--grad-accum",
        "1",
        "--eval-every",
        "2",
        "--generation-every",
        "2",
        "--sample-steps",
        "2",
        "--generation-canvases",
        "1",
        "--sampler",
        "entropy",
        "--encoder-loss-weight",
        "0.5",
        "--pad-seq-len-divisible",
        "32",
        "--ce-chunk-size",
        "8",
    ]
    procs = []
    for rank in range(2):
        env = os.environ.copy()
        env.update(
            MASTER_ADDR="127.0.0.1",
            MASTER_PORT=str(port),
            WORLD_SIZE="2",
            RANK=str(rank),
            LOCAL_RANK=str(rank),
            GLOO_SOCKET_IFNAME="lo0" if sys.platform == "darwin" else "lo",
        )
        procs.append(subprocess.Popen(base_cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True))

    outputs = [p.communicate(timeout=180) for p in procs]
    for rank, (p, (stdout, stderr)) in enumerate(zip(procs, outputs)):
        assert p.returncode == 0, f"Rank {rank} failed (rc={p.returncode}):\nSTDOUT:\n{stdout}\nSTDERR:\n{stderr}"

    assert "QWEN3_PILOT_DONE" in outputs[0][0]
    assert (out_dir / "checkpoint-2" / "COMPLETE").is_file()
    settings = json.loads((out_dir / "settings.json").read_text())
    assert settings["world_size"] == 2
    train_lines = [json.loads(line) for line in (out_dir / "train.jsonl").read_text().splitlines() if line.strip()]
    assert len(train_lines) == 2
    # Across 2 ranks with micro_batch=1, grad_accum=1 -> 2 rows/step -> >= 2 trained blocks/step.
    assert all(rec["trained_blocks"] >= 2 and rec["loss"] > 0.0 and rec["encoder_loss"] > 0.0 for rec in train_lines)


def test_chunked_ce_parity_encoder_ar_loss_and_seq_len_padding_invariance():
    # P2-9: Chunked CE forward & backward exact parity with unchunked F.cross_entropy
    torch.manual_seed(7)
    logits = torch.randn(3, 10, 48, requires_grad=True)
    logits_ref = logits.detach().clone().requires_grad_(True)
    targets = torch.randint(0, 48, (3, 10))
    valid = torch.rand(3, 10) > 0.25
    ce_sum, n_val = chunked_cross_entropy_sum(logits, targets, valid, chunk_size=3)
    ref_sum = F.cross_entropy(logits_ref[valid], targets[valid], reduction="sum")
    assert n_val == int(valid.sum().item())
    torch.testing.assert_close(ce_sum, ref_sum, atol=1e-5, rtol=1e-5)
    ce_sum.backward()
    ref_sum.backward()
    torch.testing.assert_close(logits.grad, logits_ref.grad, atol=1e-5, rtol=1e-5)

    # P1-5 & P1-8: EncoderARLoss + pad_seq_len_divisible bit-invariance on Qwen3 and Gemma4
    cfg = Qwen3Config(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1, head_dim=16)
    cfg._attn_implementation = "eager"
    model = Qwen3ForCausalLM(cfg).train()
    prepare_conversion_training(model)
    prompts = [torch.tensor([2, 3, 4, 5, 6]), torch.tensor([2, 3, 4])]
    responses = [torch.tensor([10, 11, 12, 13, 14, 15, 16, 17, 1]), torch.tensor([20, 21, 22, 1])]

    torch.manual_seed(123)
    loss_raw, parts_raw = diffusion_all_blocks_step(
        model, prompts, responses, canvas_size=4, num_canvases=4, pad_id=0, eos_id=1,
        max_train_blocks=3, encoder_loss_weight=1.0, pad_seq_len_divisible=1, ce_chunk_size=3, use_self_cond=True,
    )
    torch.manual_seed(123)
    loss_pad, parts_pad = diffusion_all_blocks_step(
        model, prompts, responses, canvas_size=4, num_canvases=4, pad_id=0, eos_id=1,
        max_train_blocks=3, encoder_loss_weight=1.0, pad_seq_len_divisible=32, ce_chunk_size=3, use_self_cond=True,
    )
    assert parts_raw["encoder_tokens"] > 0 and parts_raw["encoder_loss"] > 0.0
    assert parts_pad["encoder_tokens"] == parts_raw["encoder_tokens"]
    torch.testing.assert_close(loss_pad, loss_raw, atol=1e-5, rtol=1e-5)

    # Also verify Gemma4 all-blocks with sliding_window + EncoderARLoss runs cleanly with finite grads
    g4 = Gemma4ForConditionalGeneration(
        Gemma4Config(
            text_config=Gemma4TextConfig(
                vocab_size=64, hidden_size=16, intermediate_size=32, num_hidden_layers=2,
                num_attention_heads=2, num_key_value_heads=1, head_dim=8,
                hidden_size_per_layer_input=4, sliding_window=6,
                layer_types=["sliding_attention", "full_attention"],
            )
        )
    ).train()
    prepare_conversion_training(g4)
    g4_loss, g4_parts = diffusion_all_blocks_step(
        g4, prompts, responses, canvas_size=4, num_canvases=4, pad_id=0, eos_id=1,
        max_train_blocks=3, encoder_loss_weight=1.0, use_self_cond=True,
    )
    assert torch.isfinite(g4_loss) and g4_parts["encoder_loss"] > 0.0
    g4_loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in g4.parameters() if p.grad is not None)


def test_all_blocks_encoder_ar_full_response_coverage_with_zero_leakage():
    """Verify EncoderARLoss covers the final clean response block with strictly zero decoder leakage."""
    from llamafactory.train.diffusion.adapter import _PrecomputedImageFeatures
    from llamafactory.train.diffusion.latent_plan import LPBDConfig, lp_bd_all_blocks_step

    cfg = Qwen3Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
    )
    cfg._attn_implementation = "eager"
    model = Qwen3ForCausalLM(cfg).eval()
    prepare_conversion_training(model)

    prompts = [torch.tensor([2, 3, 4, 5])]
    responses = [torch.tensor([10, 11, 12, 1])]

    with torch.no_grad():
        torch.manual_seed(99)
        _, parts_enc = diffusion_all_blocks_step(
            model,
            prompts,
            responses,
            canvas_size=4,
            num_canvases=2,
            pad_id=0,
            eos_id=1,
            max_train_blocks=2,
            encoder_loss_weight=1.0,
            use_self_cond=True,
        )
        torch.manual_seed(99)
        _, parts_no_enc = diffusion_all_blocks_step(
            model,
            prompts,
            responses,
            canvas_size=4,
            num_canvases=2,
            pad_id=0,
            eos_id=1,
            max_train_blocks=2,
            encoder_loss_weight=0.0,
            use_self_cond=True,
        )
        torch.manual_seed(99)
        _, parts_lpbd = lp_bd_all_blocks_step(
            model,
            prompts,
            responses,
            canvas_size=4,
            num_canvases=2,
            pad_id=0,
            eos_id=1,
            max_train_blocks=2,
            cfg=LPBDConfig(num_slots=2, slot_dim=8, prior_layers=1, num_heads=2, encoder_loss_weight=1.0),
            use_self_cond=True,
        )

    # 4 prompt + 4 response tokens -> 7 causal AR transitions (identical to LP-BD).
    assert parts_enc["encoder_tokens"] == 7
    assert parts_enc["encoder_tokens"] == parts_lpbd["encoder_tokens"]
    # Zero leakage: including the final clean block in clean_prefix must not alter noisy decoder loss.
    assert abs(parts_enc["decoder_loss"] - parts_no_enc["decoder_loss"]) < 1e-5
    # Transformers 5.24+ compatibility: fallback precomputed image container exposes .to_tuple().
    feats = _PrecomputedImageFeatures(pooler_output=(torch.zeros(2, 4),), deepstack_features=[(torch.zeros(2, 4),)])
    assert len(feats.to_tuple()) == 2 and feats["pooler_output"] is feats.pooler_output


def test_workflow_multimodal_truncation_guard_eos_boundary_and_optimizer_selection(tmp_path: Path):
    from types import SimpleNamespace
    from PIL import Image
    from llamafactory.train.diffusion.precision import GpuMasterAdamW, MasterAdamW

    # Create dummy image and JSONL with both multimodal and exact-multiple-length text rows.
    img_path = tmp_path / "img.png"
    Image.new("RGB", (16, 16), color=(255, 0, 0)).save(img_path)
    jsonl = tmp_path / "train.jsonl"
    jsonl.write_text(
        json.dumps({"image": "img.png", "prompt": "describe", "response": "abcd"}) + "\n"
        + json.dumps({"prompt": "hi", "response": "abcd"}) + "\n",
        encoding="utf-8",
    )

    class _DummyTok:
        eos_token_id = 1
        bos_token_id = 2

        def encode(self, s, add_special_tokens=False):
            del add_special_tokens
            return [ord(c) % 30 + 3 for c in s]

    class _DummyProc:
        def apply_chat_template(self, messages, **kwargs):
            del messages, kwargs
            # 12 prompt tokens where positions 3..8 are image tokens (mm_token_type_ids=1).
            # prompt_len=6 would have truncated image tokens 6..8 without P0-3 guard!
            return {
                "input_ids": torch.tensor([[2, 10, 11, 99, 99, 99, 99, 99, 99, 12, 13, 14]]),
                "mm_token_type_ids": torch.tensor([[0, 0, 0, 1, 1, 1, 1, 1, 1, 0, 0, 0]]),
                "pixel_values": torch.zeros((4, 3)),
                "image_grid_thw": torch.tensor([[1, 2, 2]]),
            }

    ds = DiffusionJsonl(str(jsonl), _DummyTok(), prompt_len=6, response_len=16, processor=_DummyProc(), eos_id=1)
    mm_row = ds[0]
    # Must preserve all 6 image tokens (up to index 9) instead of silently truncating to 6!
    assert len(mm_row["prompt"]) == 9
    assert int((mm_row["prompt"] == 99).sum().item()) == 6
    assert len(mm_row["multimodal"]["mm_token_type_ids"]) == 9
    # P2-11: response of length 4 (exact canvas_size multiple) without trailing EOS gets eos_id appended.
    assert int(mm_row["response"][-1].item()) == 1 and len(mm_row["response"]) == 5

    txt_row = ds[1]
    assert int(txt_row["response"][-1].item()) == 1 and len(txt_row["response"]) == 5

    # P1-7: Cross-rank deterministic SC decision balance & sharded wrapper detection
    decisions = [step_self_cond_decision(s, seed=42, prob=0.5) for s in range(1000)]
    assert 440 <= sum(decisions) <= 560
    assert decisions == [step_self_cond_decision(s, seed=42, prob=0.5) for s in range(1000)]

    class FullyShardedDataParallel(torch.nn.Module):
        def __init__(self, module):
            super().__init__()
            self.module = module

    tiny = Qwen3ForCausalLM(
        Qwen3Config(vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1, head_dim=8)
    ).to(torch.bfloat16)
    assert _is_sharded_wrapper(FullyShardedDataParallel(tiny)) is True
    assert _is_sharded_wrapper(tiny) is False

    # P2-10: Single-GPU full BF16 -> MasterAdamW; Multi-GPU DDP full BF16 -> GpuMasterAdamW
    ft_args = SimpleNamespace(diffusion_master_weights=True, finetuning_type="full")
    args_1gpu = Seq2SeqTrainingArguments(output_dir=str(tmp_path / "opt1"), report_to="none", use_cpu=True)
    tr1 = DiffusionTrainer(model=tiny, args=args_1gpu, canvas_size=4, num_canvases=2, pad_id=0, eos_id=1, finetuning_args=ft_args)
    opt1 = tr1.create_optimizer()
    assert isinstance(opt1, MasterAdamW)

    args_ddp = Seq2SeqTrainingArguments(output_dir=str(tmp_path / "opt2"), report_to="none", use_cpu=True)
    args_ddp._n_gpu = 2
    tr2 = DiffusionTrainer(model=tiny, args=args_ddp, canvas_size=4, num_canvases=2, pad_id=0, eos_id=1, finetuning_args=ft_args)
    # Simulate world_size=2 on args for optimizer selection check
    tr2.args = SimpleNamespace(**{k: getattr(args_ddp, k) for k in dir(args_ddp) if not k.startswith("__") and not callable(getattr(args_ddp, k))})
    tr2.args.world_size = 2
    opt2 = tr2.create_optimizer()
    assert isinstance(opt2, GpuMasterAdamW)
