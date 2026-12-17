#!/usr/bin/env python3
"""Controlled local M1 Max (MPS/CPU) experiment testing LP-BD vs DiffusionGemma on Factorization Error.

Constructs a strictly held-out multi-branch coherent block task where every prompt has K=4
equally valid coherent 32-token branches. Under token-independent marginal decoding, 1-to-4-step
block diffusion suffers severe intra-block branch mixing (Factorization Error). LP-BD commits to
one branch via a low-dim continuous latent plan z_b ~ p_psi(z_b | prompt) before denoising.

Measures on strictly unseen prompts across denoising steps {1, 2, 4, 8, 16}:
  1. Exact Valid Branch Match (%)
  2. Intra-block Branch Coherence (%)
  3. Prior Branch Diversity (unique valid branches covered per prompt across 16 draws; catches mode collapse)
  4. Causal Intervention (z_b = 0 ablation; proves no posterior collapse)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from llamafactory.train.diffusion.latent_plan import (
    LPBDConfig,
    get_latent_plan_module,
    lp_bd_all_blocks_step,
    lp_bd_sample_canvas,
)
from llamafactory.train.diffusion.loss import diffusion_all_blocks_step, prepare_conversion_training
from llamafactory.train.diffusion.sampler import sample_canvas


PAD_ID = 0
EOS_ID = 1
BOS_ID = 2
VOCAB_SIZE = 128
CANVAS_SIZE = 16
NUM_BRANCHES = 4
BRANCH_VOCAB = 24
BRANCH_BASE = 8  # tokens [8, 104) partitioned into 4 disjoint 24-token branch vocabularies


def make_branch_response(task_id: int, seed_a: int, seed_b: int, branch: int) -> list[int]:
    """Deterministic coherent 16-token block belonging strictly to ``branch in {0,1,2,3}``."""
    base = BRANCH_BASE + branch * BRANCH_VOCAB
    toks = [base + ((seed_a + seed_b + task_id + i) % BRANCH_VOCAB) for i in range(CANVAS_SIZE - 1)]
    toks.append(EOS_ID)
    return toks


def build_prompt_splits(seed: int = 42):
    rng = torch.Generator().manual_seed(seed)
    all_keys = [(t, a, b) for t in range(8) for a in range(8) for b in range(8)]  # 512 unique prompts
    perm = torch.randperm(len(all_keys), generator=rng).tolist()
    shuffled = [all_keys[i] for i in perm]
    # 448 train prompts, 64 strictly unseen test prompts
    return shuffled[:448], shuffled[448:]


def prompt_tensor(key: tuple[int, int, int], device: torch.device) -> torch.Tensor:
    t, a, b = key
    # Keep prompt tokens in [104, 128) disjoint from branch tokens so structure is crystal clear.
    return torch.tensor([BOS_ID, 104 + t, 112 + a, 120 + b], dtype=torch.long, device=device)


def score_generated_block(key: tuple[int, int, int], gen_tokens: list[int]) -> tuple[bool, float, int, int]:
    """Return (exact_match_any_branch, majority_branch_coherence, exact_branch_or_neg1, coherent_branch_or_neg1)."""
    t, a, b = key
    valid_branches = [make_branch_response(t, a, b, br) for br in range(NUM_BRANCHES)]
    for br, ref in enumerate(valid_branches):
        if gen_tokens == ref:
            return True, 1.0, br, br
    # Measure intra-block branch coherence on body tokens [0..CANVAS_SIZE-2]
    counts = [0] * NUM_BRANCHES
    for tok in gen_tokens[: CANVAS_SIZE - 1]:
        if BRANCH_BASE <= tok < BRANCH_BASE + NUM_BRANCHES * BRANCH_VOCAB:
            counts[(tok - BRANCH_BASE) // BRANCH_VOCAB] += 1
    best_br = max(range(NUM_BRANCHES), key=lambda idx: counts[idx])
    coherence = counts[best_br] / float(CANVAS_SIZE - 1)
    coh_br = best_br if coherence >= 0.8 else -1
    return False, coherence, -1, coh_br


def build_backbone(device: torch.device, seed: int = 123) -> Qwen3ForCausalLM:
    torch.manual_seed(seed)
    cfg = Qwen3Config(
        vocab_size=VOCAB_SIZE,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
    )
    cfg._attn_implementation = "sdpa"
    model = Qwen3ForCausalLM(cfg).to(device)
    prepare_conversion_training(model)
    return model


def train_model(
    mode: str,
    train_keys: list[tuple[int, int, int]],
    *,
    device: torch.device,
    steps: int,
    batch_size: int,
    lr: float,
    lp_cfg: LPBDConfig | None = None,
) -> tuple[Qwen3ForCausalLM, list[dict]]:
    model = build_backbone(device, seed=123)
    if mode == "lp_bd":
        assert lp_cfg is not None
        get_latent_plan_module(
            model,
            num_slots=lp_cfg.num_slots,
            slot_dim=lp_cfg.slot_dim,
            prior_layers=lp_cfg.prior_layers,
            num_heads=lp_cfg.num_heads,
        )
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.95, 0.99), weight_decay=1e-4)
    gen = torch.Generator().manual_seed(2026)
    history: list[dict] = []
    t0 = time.perf_counter()

    model.train()
    for step in range(1, steps + 1):
        idx = torch.randint(0, len(train_keys), (batch_size,), generator=gen).tolist()
        branches = torch.randint(0, NUM_BRANCHES, (batch_size,), generator=gen).tolist()
        prompts = [prompt_tensor(train_keys[i], device) for i in idx]
        responses = [
            torch.tensor(make_branch_response(*train_keys[i], br), dtype=torch.long, device=device)
            for i, br in zip(idx, branches)
        ]

        optimizer.zero_grad(set_to_none=True)
        if mode == "baseline":
            loss, parts = diffusion_all_blocks_step(
                model,
                prompts,
                responses,
                canvas_size=CANVAS_SIZE,
                num_canvases=1,
                pad_id=PAD_ID,
                eos_id=EOS_ID,
                max_train_blocks=1,
                encoder_loss_weight=0.0,
            )
        else:
            assert lp_cfg is not None
            # Warm up prior-feeding after 150 steps so the decoder is not fed untrained random prior plans early on.
            step_cfg = (
                LPBDConfig(**{**lp_cfg.__dict__, "prior_prob": 0.0})
                if (step <= 150 and lp_cfg.prior_prob > 0.0)
                else lp_cfg
            )
            loss, parts = lp_bd_all_blocks_step(
                model,
                prompts,
                responses,
                canvas_size=CANVAS_SIZE,
                num_canvases=1,
                pad_id=PAD_ID,
                eos_id=EOS_ID,
                max_train_blocks=1,
                cfg=step_cfg,
            )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        if step == 1 or step % 100 == 0 or step == steps:
            rec = {"mode": mode, "step": step, "elapsed_s": round(time.perf_counter() - t0, 1), **parts}
            history.append(rec)
            print("TRAIN", json.dumps(rec), flush=True)
    return model, history


@torch.no_grad()
def evaluate_suite(
    model: Qwen3ForCausalLM,
    test_keys: list[tuple[int, int, int]],
    *,
    device: torch.device,
    eval_mode: str,
    step_budgets: tuple[int, ...] = (1, 2, 4, 8, 16),
    num_eval_prompts: int = 32,
) -> dict:
    """Evaluate exact branch match, coherence, and prior branch diversity on unseen prompts."""
    model.eval()
    subset = test_keys[:num_eval_prompts]
    results: dict[str, dict] = {}
    for s in step_budgets:
        torch.manual_seed(777 + s)
        exact_hits = 0
        coh_sum = 0.0
        for idx, key in enumerate(subset):
            p = prompt_tensor(key, device)
            if eval_mode == "baseline":
                canvas, _ = sample_canvas(
                    model, p, steps=s, canvas_size=CANVAS_SIZE, pad_id=PAD_ID, vocab_size=VOCAB_SIZE,
                    early_stop=False, sampler="entropy", temperature=0.7,
                )
            else:
                oracle_tgt = None
                if eval_mode == "oracle":
                    oracle_tgt = torch.tensor(make_branch_response(*key, idx % NUM_BRANCHES), dtype=torch.long, device=device)
                canvas, _, _ = lp_bd_sample_canvas(
                    model, p, steps=s, canvas_size=CANVAS_SIZE, pad_id=PAD_ID, vocab_size=VOCAB_SIZE,
                    early_stop=False, sampler="entropy", temperature=0.7,
                    plan_mode=eval_mode, oracle_target=oracle_tgt, prior_steps=16, plan_cfg_scale=1.0,
                )
            exact, coh, _, _ = score_generated_block(key, canvas[0].tolist())
            exact_hits += int(exact)
            coh_sum += coh
        results[f"steps_{s}"] = {
            "exact_match_pct": round(100.0 * exact_hits / len(subset), 1),
            "coherence_pct": round(100.0 * coh_sum / len(subset), 1),
        }

    # Measure branch diversity (both exact and >=80%-coherent branches) to rigorously detect mode collapse!
    if eval_mode != "oracle":
        div_prompts = subset[:8]
        for check_steps in (1, 4):
            unique_coh_counts = []
            unique_exact_counts = []
            branch_hist = [0] * NUM_BRANCHES
            exact_div_hits = 0
            coh_div_hits = 0
            total_div_draws = len(div_prompts) * 16
            torch.manual_seed(999 + check_steps)
            for key in div_prompts:
                p = prompt_tensor(key, device)
                seen_coh = set()
                seen_exact = set()
                for _ in range(16):
                    if eval_mode == "baseline":
                        canvas, _ = sample_canvas(
                            model, p, steps=check_steps, canvas_size=CANVAS_SIZE, pad_id=PAD_ID, vocab_size=VOCAB_SIZE,
                            early_stop=False, sampler="entropy", temperature=0.7,
                        )
                    else:
                        canvas, _, _ = lp_bd_sample_canvas(
                            model, p, steps=check_steps, canvas_size=CANVAS_SIZE, pad_id=PAD_ID, vocab_size=VOCAB_SIZE,
                            early_stop=False, sampler="entropy", temperature=0.7,
                            plan_mode=eval_mode, prior_steps=16, plan_cfg_scale=1.0,
                        )
                    exact, _, ex_br, coh_br = score_generated_block(key, canvas[0].tolist())
                    if coh_br >= 0:
                        seen_coh.add(coh_br)
                        branch_hist[coh_br] += 1
                        coh_div_hits += 1
                    if exact and ex_br >= 0:
                        seen_exact.add(ex_br)
                        exact_div_hits += 1
                unique_coh_counts.append(len(seen_coh))
                unique_exact_counts.append(len(seen_exact))
            results[f"diversity_at_{check_steps}step"] = {
                "avg_unique_coherent_branches_out_of_4": round(sum(unique_coh_counts) / len(unique_coh_counts), 2),
                "avg_unique_exact_branches_out_of_4": round(sum(unique_exact_counts) / len(unique_exact_counts), 2),
                "coherent_draw_pct": round(100.0 * coh_div_hits / total_div_draws, 1),
                "exact_draw_pct": round(100.0 * exact_div_hits / total_div_draws, 1),
                "global_branch_hist": branch_hist,
            }
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="auto", choices=["auto", "mps", "cpu", "cuda"])
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    args = parser.parse_args()

    if args.device == "auto":
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            device = torch.device("cpu")
    else:
        device = torch.device(args.device)
    print(f"DEVICE: {device} | steps={args.steps} batch={args.batch_size} lr={args.lr}", flush=True)

    train_keys, test_keys = build_prompt_splits()

    print("\n=== [1/2] Training Baseline (Official DiffusionGemma) ===", flush=True)
    base_model, _ = train_model("baseline", train_keys, device=device, steps=args.steps, batch_size=args.batch_size, lr=args.lr)

    print("\n=== [2/2] Training LP-BD (Latent-Plan Block Diffusion) ===", flush=True)
    # Time-Gated Plan Injection (w(t)=t): full plan strength at high noise (t->1), fading cleanly at low noise (t->0)
    # so we keep high SNR for 1-step coherence without inducing low-noise posterior shortcuts!
    lp_cfg = LPBDConfig(
        num_slots=2,
        slot_dim=8,
        prior_layers=3,
        num_heads=2,
        fm_loss_weight=2.0,
        sigreg_weight=0.05,
        encoder_loss_weight=0.0,
        prior_prob=0.25,
        zero_prob=0.15,
        posterior_noise_std=0.10,
        prior_sample_steps=8,
        train_prior=True,
        time_gated_plan=True,
        time_gate_power=1.0,
    )
    lp_model, _ = train_model("lp_bd", train_keys, device=device, steps=args.steps, batch_size=args.batch_size, lr=args.lr, lp_cfg=lp_cfg)

    print("\n=== Evaluating Strictly Unseen Prompts ===", flush=True)
    summary = {
        "device": str(device),
        "steps": args.steps,
        "baseline": evaluate_suite(base_model, test_keys, device=device, eval_mode="baseline"),
        "lp_bd_oracle": evaluate_suite(lp_model, test_keys, device=device, eval_mode="oracle"),
        "lp_bd_prior": evaluate_suite(lp_model, test_keys, device=device, eval_mode="prior"),
        "lp_bd_zero_ablation": evaluate_suite(lp_model, test_keys, device=device, eval_mode="zero"),
    }
    print("\nFINAL_SUMMARY", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
