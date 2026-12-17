"""Unit tests for Denoising-Step Hidden-State Recirculation (Recirc-BD)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from llamafactory.train.diffusion.loss import (
    _get_conditioner,
    diffusion_all_blocks_step,
    prepare_conversion_training,
)
from llamafactory.train.diffusion.recirculation import (
    HiddenRecirculator,
    RecircConfig,
    get_recirculator,
    recirc_all_blocks_step,
    recirc_sample_canvas,
    recirc_sample_response,
)


def _tiny_qwen3(device: str = "cpu") -> Qwen3ForCausalLM:
    cfg = Qwen3Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
    )
    cfg._attn_implementation = "sdpa"
    model = Qwen3ForCausalLM(cfg).to(device)
    prepare_conversion_training(model)
    return model


def test_hidden_recirculator_zero_init_zero_state_and_bounded_rms():
    torch.manual_seed(0)
    recirc = HiddenRecirculator(features=32, hidden_dim=64)
    emb = torch.nn.functional.rms_norm(torch.randn(2, 8, 32), (32,), eps=1e-6)
    r = torch.randn(2, 8, 32)

    # Step-0 zero-init identity
    out0 = recirc(emb, r)
    assert recirc.last_delta_rms == 0.0
    torch.testing.assert_close(out0, emb, atol=1e-5, rtol=1e-5)

    # Non-zero weights with r == 0 still yields exact zero delta
    with torch.no_grad():
        recirc.down_proj.weight.fill_(0.25)
    out_zero = recirc(emb, torch.zeros_like(r))
    assert recirc.last_delta_rms == 0.0
    torch.testing.assert_close(out_zero, emb, atol=1e-5, rtol=1e-5)

    # Active r yields non-zero delta while post_norm strictly bounds RMS to 1.0
    out_active = recirc(emb, r * 10.0)
    assert recirc.last_delta_rms > 0.0
    rms = out_active.float().pow(2).mean(dim=-1).sqrt()
    torch.testing.assert_close(rms, torch.ones_like(rms), atol=1e-4, rtol=1e-4)


def test_recirc_step_bit_identical_to_baseline_at_init_and_paired_rng():
    torch.manual_seed(7)
    model = _tiny_qwen3("cpu").eval()
    get_recirculator(model)
    prompts = [torch.tensor([2, 3, 4, 5])]
    responses = [torch.tensor([10, 11, 12, 13, 14, 15, 16, 1])]

    with torch.no_grad():
        torch.manual_seed(2026)
        _, p_base = diffusion_all_blocks_step(
            model,
            prompts,
            responses,
            canvas_size=4,
            num_canvases=4,
            pad_id=0,
            eos_id=1,
            max_train_blocks=4,
            encoder_loss_weight=1.0,
            use_self_cond=True,
            diagnostics=True,
        )
        torch.manual_seed(2026)
        _, p_on = recirc_all_blocks_step(
            model,
            prompts,
            responses,
            canvas_size=4,
            num_canvases=4,
            pad_id=0,
            eos_id=1,
            max_train_blocks=4,
            cfg=RecircConfig(encoder_loss_weight=1.0),
            use_self_cond=True,
            eval_recirc_mode="on",
        )
        torch.manual_seed(2026)
        _, p_zero = recirc_all_blocks_step(
            model,
            prompts,
            responses,
            canvas_size=4,
            num_canvases=4,
            pad_id=0,
            eos_id=1,
            max_train_blocks=4,
            cfg=RecircConfig(encoder_loss_weight=1.0),
            use_self_cond=True,
            eval_recirc_mode="zero",
        )
        torch.manual_seed(2026)
        _, p_no_enc = recirc_all_blocks_step(
            model,
            prompts,
            responses,
            canvas_size=4,
            num_canvases=4,
            pad_id=0,
            eos_id=1,
            max_train_blocks=4,
            cfg=RecircConfig(encoder_loss_weight=0.0),
            use_self_cond=True,
            eval_recirc_mode="on",
        )

    assert p_on["encoder_tokens"] == p_base["encoder_tokens"]
    assert abs(p_on["mean_time"] - p_base["rows"][0]["time"]) < 1e-6
    assert abs(p_on["mean_time"] - p_zero["mean_time"]) < 1e-6
    assert abs(p_on["decoder_loss"] - p_base["decoder_loss"]) < 1e-4
    assert abs(p_zero["decoder_loss"] - p_base["decoder_loss"]) < 1e-4
    # Zero leakage: including final clean block for EncoderARLoss must not alter decoder_loss
    assert abs(p_on["decoder_loss"] - p_no_enc["decoder_loss"]) < 1e-5


def test_recirc_training_gradients_unroll_kv_cache_parity_and_lr_groups():
    devices = ["cpu"]
    if torch.backends.mps.is_available():
        devices.append("mps")

    for dev in devices:
        for unroll in (1, 2):
            torch.manual_seed(17)
            model = _tiny_qwen3(dev).train()
            prompts = [torch.tensor([2, 3, 4, 5], device=dev), torch.tensor([2, 3, 4], device=dev)]
            responses = [
                torch.tensor([10, 11, 12, 13, 14, 15, 16, 1], device=dev),
                torch.tensor([20, 21, 22, 1], device=dev),
            ]
            rc = RecircConfig(
                recirc_ema=0.5,
                recirc_drop_prob=0.0,
                recirc_noise_std=0.05,
                unroll_passes=unroll,
                encoder_loss_weight=1.0,
            )
            loss, parts = recirc_all_blocks_step(
                model,
                prompts,
                responses,
                canvas_size=4,
                num_canvases=4,
                pad_id=0,
                eos_id=1,
                max_train_blocks=4,
                cfg=rc,
                use_self_cond=True,
            )
            assert torch.isfinite(loss) and parts["decoder_loss"] > 0.0 and parts["encoder_loss"] > 0.0
            loss.backward()

            recirc_mod = get_recirculator(model)
            assert any(p.grad is not None and torch.isfinite(p.grad).all() for p in _get_conditioner(model).parameters())
            assert recirc_mod.down_proj.weight.grad is not None
            assert float(recirc_mod.down_proj.weight.grad.abs().max()) > 0.0

    # KV-cache sampling parity and causal effect when recirculator is active
    torch.manual_seed(29)
    model = _tiny_qwen3("cpu").eval()
    recirc_mod = get_recirculator(model)
    with torch.no_grad():
        recirc_mod.down_proj.weight.normal_(mean=0.0, std=0.2)

    prompt = torch.tensor([2, 3, 4, 5])
    for mode in ("on", "zero"):
        torch.manual_seed(999)
        c_full, e_full = recirc_sample_canvas(
            model, prompt, steps=4, canvas_size=4, pad_id=0, recirc_mode=mode, recirc_ema=0.5, early_stop=False, use_kv_cache=False
        )
        torch.manual_seed(999)
        c_kv, e_kv = recirc_sample_canvas(
            model, prompt, steps=4, canvas_size=4, pad_id=0, recirc_mode=mode, recirc_ema=0.5, early_stop=False, use_kv_cache=True
        )
        torch.testing.assert_close(e_kv, e_full, atol=1e-4, rtol=1e-4)
        assert torch.equal(c_kv, c_full)

    # Multi-block KV-cached response generation
    torch.manual_seed(123)
    resp_on = recirc_sample_response(
        model, prompt, max_canvases=3, steps=4, canvas_size=4, pad_id=0, stop_tokens=(1,), recirc_mode="on", early_stop=False, use_kv_cache=True
    )
    torch.manual_seed(123)
    resp_zero = recirc_sample_response(
        model, prompt, max_canvases=3, steps=4, canvas_size=4, pad_id=0, stop_tokens=(1,), recirc_mode="zero", early_stop=False, use_kv_cache=True
    )
    assert resp_on.numel() > 0 and resp_zero.numel() > 0

    # Verify parameter group split in runner script
    script_path = Path(__file__).resolve().parents[2] / "scripts/run_qwen3_recirc_exp.py"
    spec = importlib.util.spec_from_file_location("run_qwen3_recirc_exp", script_path)
    mod = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(mod)
    groups, all_params = mod.build_recirc_param_groups(model, base_lr=5e-5, recirc_lr_mult=10.0)
    assert len(groups) == 2
    assert groups[0]["lr"] == 5e-5 and abs(groups[1]["lr"] - 5e-4) < 1e-12
    assert len(groups[0]["params"]) + len(groups[1]["params"]) == len(all_params)
    assert len(all_params) == sum(1 for p in model.parameters() if p.requires_grad)
