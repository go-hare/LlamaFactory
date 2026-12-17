"""Unit tests for Latent-Plan Block Diffusion (LP-BD): zero leakage, zero-init, SIGReg, and MPS parity."""

from __future__ import annotations

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from llamafactory.train.diffusion.latent_plan import (
    LPBDConfig,
    PlanConditioner,
    _causal_clean_forward,
    extract_prefix_context,
    get_latent_plan_module,
    lp_bd_all_blocks_step,
    lp_bd_sample_canvas,
    sigreg_loss,
)
from llamafactory.train.diffusion.loss import _get_conditioner, prepare_conversion_training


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


def test_plan_conditioner_zero_init_exact_identity():
    torch.manual_seed(0)
    cond = PlanConditioner(hidden_size=32, slot_dim=16, num_heads=4)
    emb = torch.randn(2, 8, 32)
    z = torch.randn(2, 4, 16)
    out = cond(emb, z)
    assert float((out - emb).abs().max().item()) == 0.0


def test_sigreg_distinguishes_isotropic_gaussian_from_collapsed():
    torch.manual_seed(42)
    gauss = torch.randn(256, 32)
    collapsed = torch.zeros(256, 32, requires_grad=True)
    shifted = torch.ones(256, 32) * 3.0

    l_gauss = sigreg_loss(gauss, num_slices=128)
    l_coll = sigreg_loss(collapsed, num_slices=128)
    l_shift = sigreg_loss(shifted, num_slices=128)

    assert float(l_gauss) < 0.05
    assert float(l_coll) > float(l_gauss) * 5.0
    assert float(l_shift) > float(l_gauss) * 5.0
    # Verify smooth finite gradient even on shifted non-zero collapsed points
    shifted_g = (torch.ones(64, 32) * 0.5).requires_grad_(True)
    sigreg_loss(shifted_g, num_slices=64).backward()
    assert torch.isfinite(shifted_g.grad).all() and float(shifted_g.grad.abs().max()) > 0.0


def test_prior_context_has_strict_zero_future_leakage():
    torch.manual_seed(7)
    model = _tiny_qwen3("cpu").eval()
    lp = get_latent_plan_module(model, num_slots=4, slot_dim=16, prior_layers=2, num_heads=4)

    # Prompt (4 tokens) + Block 0 (4 tokens) + Block 1 (4 tokens)
    seq_a = torch.tensor([[2, 3, 4, 5, 10, 11, 12, 13, 20, 21, 22, 23]], dtype=torch.long)
    # Mutate Block 1 completely; prefix [0..8) is identical!
    seq_b = torch.tensor([[2, 3, 4, 5, 10, 11, 12, 13, 50, 51, 52, 53]], dtype=torch.long)
    valid = torch.ones_like(seq_a, dtype=torch.bool)

    with torch.no_grad():
        h_a, _ = _causal_clean_forward(model, seq_a, valid, need_logits=False)
        h_b, _ = _causal_clean_forward(model, seq_b, valid, need_logits=False)

    # Context for Block 1 uses strictly positions < 8
    ctx_a = extract_prefix_context(h_a[0], valid[0], prefix_limit=8)
    ctx_b = extract_prefix_context(h_b[0], valid[0], prefix_limit=8)
    assert float((ctx_a - ctx_b).abs().max().item()) == 0.0

    # Sampled prior plan with same generator must be bit-identical
    gen_a = torch.Generator().manual_seed(99)
    gen_b = torch.Generator().manual_seed(99)
    z_prior_a = lp.prior.sample(ctx_a.unsqueeze(0), steps=4, generator=gen_a)
    z_prior_b = lp.prior.sample(ctx_b.unsqueeze(0), steps=4, generator=gen_b)
    assert float((z_prior_a - z_prior_b).abs().max().item()) == 0.0

    # Meanwhile posterior on Block 1 [8:12] MUST reflect the mutated tokens
    z_post_a = lp.posterior(h_a[:, 8:12])
    z_post_b = lp.posterior(h_b[:, 8:12])
    assert float((z_post_a - z_post_b).abs().max().item()) > 1e-3


def test_lp_bd_training_step_gradients_and_sampling_modes():
    devices = ["cpu"]
    if torch.backends.mps.is_available():
        devices.append("mps")

    for dev in devices:
        torch.manual_seed(11)
        model = _tiny_qwen3(dev).train()
        lp_cfg = LPBDConfig(
            num_slots=4,
            slot_dim=16,
            prior_layers=2,
            num_heads=4,
            fm_loss_weight=1.0,
            sigreg_weight=0.05,
            encoder_loss_weight=0.5,
            prior_prob=0.35,
            zero_prob=0.15,
            posterior_noise_std=0.1,
            prior_sample_steps=2,
            train_prior=True,
        )
        prompts = [torch.tensor([2, 3, 4, 5], device=dev), torch.tensor([2, 3, 4], device=dev)]
        responses = [
            torch.tensor([10, 11, 12, 13, 14, 15, 16, 1], device=dev),
            torch.tensor([20, 21, 22, 1], device=dev),
        ]

        loss, parts = lp_bd_all_blocks_step(
            model,
            prompts,
            responses,
            canvas_size=4,
            num_canvases=4,
            pad_id=0,
            eos_id=1,
            max_train_blocks=3,
            cfg=lp_cfg,
            use_self_cond=True,
        )
        assert torch.isfinite(loss)
        assert parts["decoder_loss"] > 0.0 and parts["fm_loss"] > 0.0 and parts["encoder_loss"] > 0.0
        loss.backward()

        lp_mod = get_latent_plan_module(model)
        # Every major component (backbone, self_conditioner, posterior, conditioner, prior) must receive finite grads.
        assert any(p.grad is not None and torch.isfinite(p.grad).all() for p in _get_conditioner(model).parameters())
        assert any(p.grad is not None and float(p.grad.abs().max()) > 0.0 for p in lp_mod.posterior.parameters())
        assert any(p.grad is not None and float(p.grad.abs().max()) > 0.0 for p in lp_mod.conditioner.parameters())
        assert any(p.grad is not None and float(p.grad.abs().max()) > 0.0 for p in lp_mod.prior.parameters())

        # Sampling modes: prior, oracle, zero, explicit
        model.eval()
        for mode in ("prior", "oracle", "zero"):
            canvas, ent, z_used = lp_bd_sample_canvas(
                model,
                prompts[0],
                steps=3,
                canvas_size=4,
                pad_id=0,
                plan_mode=mode,
                oracle_target=responses[0] if mode == "oracle" else None,
                prior_steps=2,
            )
            assert canvas.shape == (1, 4) and torch.isfinite(ent) and z_used.shape == (1, 1, 4, 16)


def test_lp_bd_plan_delta_ratio_kv_cache_parity_and_lr_groups():
    import importlib.util
    from pathlib import Path

    torch.manual_seed(31)
    model = _tiny_qwen3("cpu").eval()
    lp_mod = get_latent_plan_module(model, num_slots=4, slot_dim=16, prior_layers=2, num_heads=4)
    prompts = [torch.tensor([2, 3, 4, 5])]
    responses = [torch.tensor([10, 11, 12, 1])]
    lp_cfg = LPBDConfig(num_slots=4, slot_dim=16, prior_layers=2, num_heads=4, zero_prob=0.0, prior_prob=0.0)

    # Step 0 zero-init PlanConditioner has exact 0.0 delta ratio.
    with torch.no_grad():
        _, parts0 = lp_bd_all_blocks_step(
            model, prompts, responses, canvas_size=4, num_canvases=2, pad_id=0, eos_id=1, cfg=lp_cfg, use_self_cond=False
        )
    assert parts0["plan_delta_ratio"] == 0.0

    # Once out_proj is non-zero, plan_delta_ratio > 0 and KV-cache sampling matches uncached sampling.
    with torch.no_grad():
        lp_mod.conditioner.out_proj.weight.fill_(0.05)
        _, parts1 = lp_bd_all_blocks_step(
            model, prompts, responses, canvas_size=4, num_canvases=2, pad_id=0, eos_id=1, cfg=lp_cfg, use_self_cond=False
        )
    assert parts1["plan_delta_ratio"] > 0.0

    for mode in ("prior", "zero"):
        torch.manual_seed(1234)
        c_full, e_full, z_full = lp_bd_sample_canvas(
            model, prompts[0], steps=3, canvas_size=4, pad_id=0, plan_mode=mode, prior_steps=2, use_kv_cache=False
        )
        torch.manual_seed(1234)
        c_kv, e_kv, z_kv = lp_bd_sample_canvas(
            model, prompts[0], steps=3, canvas_size=4, pad_id=0, plan_mode=mode, prior_steps=2, use_kv_cache=True
        )
        torch.testing.assert_close(z_kv, z_full, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(e_kv, e_full, atol=1e-4, rtol=1e-4)
        assert torch.equal(c_kv, c_full)

    # Verify separate 10x LR parameter group builder in experiment runner.
    script_path = Path(__file__).resolve().parents[2] / "scripts/run_qwen3_lp_bd_exp.py"
    spec = importlib.util.spec_from_file_location("run_qwen3_lp_bd_exp", script_path)
    mod = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(mod)
    groups, all_params = mod.build_optimizer_param_groups(model, base_lr=1e-4, plan_lr_mult=10.0)
    assert len(groups) == 2
    assert groups[0]["lr"] == 1e-4 and groups[1]["lr"] == 1e-3
    assert len(groups[0]["params"]) + len(groups[1]["params"]) == len(all_params)
    assert len(all_params) == sum(1 for p in model.parameters() if p.requires_grad)
