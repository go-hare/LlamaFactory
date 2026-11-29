#!/usr/bin/env python3
"""
Gemma-4-E2B Route 2 V2 Stage-3 TRUE Weight-Level RSI (Iterative Online Self-Play DPO / RPO).

Unlike Harness-only RRSI (which keeps model weights frozen), this performs TRUE Recursive
Self-Improvement on Gemma-4-E2B's own weights across K iterations on A100/H100:
  For iteration k = 1..K:
    1. ONLINE SELF-PLAY ROLLOUT: Sample G diverse candidate responses per real audio/duplex
       scenario from the current model policy pi_theta (temperature=0.75).
    2. MULTI-AXIS GROUNDED REWARD VERIFIER R(x, y):
       - Duplex State Accuracy (`<unused1/2/3/5/6>` exact match; heavy penalty for false echo barge-in!)
       - Zero-ASR 9-Tool Precision & Chitchat Distractor Immunity (heavy penalty for hallucinated tools!)
       - Spoken Chinese Naturalness (1-3 crisp sentences, zero markdown/bullets, zero robotic clichés)
    3. PREFERENCE MINING + REGULARIZED ONLINE DPO (RPO / DPO-Positive):
       - Mines `(chosen y+, rejected y-)` pairs with `R(y+) - R(y-) >= 0.20`
       - Optimizes `L = L_DPO(beta=0.10) + 0.15 * L_NLL(y+)` with zero-extra-VRAM reference logprobs
         via `model.disable_adapter()` so chosen likelihood NEVER collapses and IQ stays sharp!
    4. REGULARIZED HELD-OUT PROMOTION GATE (RRSI Alg. 2 applied to Model Weights):
       - Evaluates candidate weights on frozen held-out validation tasks (`valid.jsonl`).
       - Promotes ONLY if overall reward increases AND `echo_false_barge` does NOT regress!
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("DISABLE_VERSION_CHECK", "1")

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer
from transformers.models.gemma4.feature_extraction_gemma4 import Gemma4AudioFeatureExtractor
from transformers.models.gemma4.modeling_gemma4 import Gemma4ForConditionalGeneration

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from gemma4_omni_route2.harness import (  # noqa: E402
    LIVE_TOOLS_SCHEMA,
    ToolRegistry,
    parse_gemma4_tool_calls,
)
from gemma4_omni_route2.talker import ensure_gemma4_duplex_special_tokens  # noqa: E402

SR = 16000
TOOL_REG = ToolRegistry(LIVE_TOOLS_SCHEMA)


def count_audio_soft_tokens(mask_1d: torch.Tensor) -> int:
    t = int(mask_1d.shape[0])
    m = mask_1d
    for _ in range(2):
        t_out = (t + 2 - 3) // 2 + 1
        m = m[::2][:t_out]
        t = int(m.shape[0])
    return int(m.sum().item())


def encode_prompt_multimodal(
    row: Dict[str, Any],
    data_root: Path,
    tokenizer,
    audio_fe: Gemma4AudioFeatureExtractor,
    boa_id: int,
    audio_soft_id: int,
    eoa_id: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    enc = lambda s: tokenizer.encode(s, add_special_tokens=False)
    ap = data_root / row["audio_path"]
    wav, _ = sf.read(str(ap), dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(axis=-1)
    if len(wav) > 57600:
        wav = wav[:57600]
    f_out = audio_fe([wav], sampling_rate=SR, return_tensors="pt")
    feats = f_out["input_features"]
    fmask = f_out["input_features_mask"]
    n_soft = count_audio_soft_tokens(fmask[0])

    prompt_ids = (
        [tokenizer.bos_token_id]
        + enc(row["system_prompt"])
        + enc("<|turn>user\n")
        + (enc(row["user_prefix"]) if row.get("user_prefix") else [])
        + [boa_id]
        + [audio_soft_id] * n_soft
        + [eoa_id]
        + enc("<turn|>\n<|turn>model\n")
    )
    return torch.tensor([prompt_ids], dtype=torch.long), feats, fmask


def score_rollout(row: Dict[str, Any], gen_text: str) -> Tuple[float, Dict[str, Any]]:
    """Deterministic multi-axis grounded reward in [-1.0, 1.0]."""
    exp_state = row.get("duplex_state", "<unused2>")
    m_st = re.match(r"^\s*(<unused\d+>)", gen_text)
    pred_state = m_st.group(1) if m_st else ""

    clean_spoken, calls = parse_gemma4_tool_calls(gen_text, TOOL_REG)
    _, ref_calls = parse_gemma4_tool_calls(row.get("target_text", ""), TOOL_REG)

    reward = 0.0
    echo_false_barge = False

    # 1) Semantic Duplex State Reward
    if pred_state == exp_state:
        reward += 0.45
    else:
        if exp_state == "<unused5>" and pred_state in ("<unused6>", "<unused2>", "<unused3>"):
            echo_false_barge = True
            reward -= 0.70  # severe non-compensatory penalty for echo/backchannel false interrupt!
        else:
            reward -= 0.30

    # 2) Silent-action states (<unused1> hesitation hold, <unused5> echo/backchannel ignore)
    if exp_state in ("<unused1>", "<unused5>"):
        if len(clean_spoken) == 0 and len(calls) == 0:
            reward += 0.55
        else:
            reward -= 0.35
        return round(max(-1.0, min(1.0, reward)), 4), {
            "pred_state": pred_state,
            "echo_false_barge": echo_false_barge,
        }

    # 3) Tool Calling Precision & Distractor Safety
    if ref_calls:
        exp_fn = ref_calls[0]["name"]
        matched = [c for c in calls if c["name"] == exp_fn]
        if matched:
            reward += 0.35
            ref_args = ref_calls[0].get("args") or {}
            got_args = matched[0].get("args") or {}
            if ref_args:
                hits = sum(1 for k, v in ref_args.items() if str(v) in str(got_args.get(k, "")))
                reward += 0.20 * (hits / len(ref_args))
            else:
                reward += 0.20
        else:
            reward -= 0.35
        return round(max(-1.0, min(1.0, reward)), 4), {
            "pred_state": pred_state,
            "echo_false_barge": echo_false_barge,
        }
    else:
        if calls:
            reward -= 0.55  # Hallucinated tool call on chitchat / QA!
        else:
            reward += 0.20

    # 4) Spoken Chinese Naturalness & Conciseness
    if 8 <= len(clean_spoken) <= 135:
        reward += 0.20
    elif len(clean_spoken) < 5 or len(clean_spoken) > 220:
        reward -= 0.20

    bad_pats = [r"作为一个人工智能", r"\*", r"###", r"\b1\.\s", r"<\|"]
    if any(re.search(p, gen_text.replace(pred_state, "", 1)) for p in bad_pats):
        reward -= 0.25
    else:
        reward += 0.15

    return round(max(-1.0, min(1.0, reward)), 4), {
        "pred_state": pred_state,
        "echo_false_barge": echo_false_barge,
    }


def _seq_logprob(
    model,
    prompt_ids: torch.Tensor,
    resp_ids: List[int],
    feats: torch.Tensor,
    fmask: torch.Tensor,
    device: str,
    dtype: torch.dtype,
    no_grad: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute summed response log-prob and average NLL over response tokens."""
    p_len = prompt_ids.shape[1]
    r_t = torch.tensor([resp_ids], dtype=torch.long, device=device)
    full = torch.cat([prompt_ids.to(device), r_t], dim=1)
    ctx = torch.no_grad() if no_grad else torch.enable_grad()
    with ctx:
        logits = model(
            input_ids=full,
            attention_mask=torch.ones_like(full),
            input_features=feats.to(device=device, dtype=dtype),
            input_features_mask=fmask.to(device),
            use_cache=False,
        ).logits
        shift_logits = logits[:, p_len - 1 : -1, :].float()
        log_probs = F.log_softmax(shift_logits, dim=-1)
        tok_lp = log_probs.gather(dim=-1, index=r_t.unsqueeze(-1)).squeeze(-1)  # [1, R]
        sum_lp = tok_lp.sum()
        mean_nll = -tok_lp.mean()
    return sum_lp, mean_nll


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage1-merged", default="saves/gemma4_route2_v2_stage1/merged")
    ap.add_argument("--data-dir", default="data/gemma4_route2_v2")
    ap.add_argument("--output-dir", default="saves/gemma4_route2_v2_rsi_dpo")
    ap.add_argument("--iterations", type=int, default=3)
    ap.add_argument("--prompts-per-iter", type=int, default=400)
    ap.add_argument("--group-size", type=int, default=4, help="Rollouts per scenario (G)")
    ap.add_argument("--dpo-beta", type=float, default=0.10)
    ap.add_argument("--rpo-alpha", type=float, default=0.15, help="Positive NLL stabilizer weight")
    ap.add_argument("--lr", type=float, default=1.5e-5)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lora-rank", type=int, default=16)
    ap.add_argument("--eval-samples", type=int, default=120)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    from peft import LoraConfig, get_peft_model

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    dtype = torch.bfloat16 if device in ("cuda", "mps") else torch.float32

    data_root = Path(args.data_dir).resolve()
    train_pool = [json.loads(l) for l in (data_root / "stage1" / "train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    val_pool = [json.loads(l) for l in (data_root / "stage1" / "valid.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()][: args.eval_samples]

    tokenizer = AutoTokenizer.from_pretrained(args.stage1_merged)
    ensure_gemma4_duplex_special_tokens(tokenizer)
    audio_fe = Gemma4AudioFeatureExtractor.from_pretrained(args.stage1_merged)
    boa_id = tokenizer.convert_tokens_to_ids("<|audio>")
    audio_soft_id = int(getattr(tokenizer, "audio_token_id", None) or tokenizer.convert_tokens_to_ids("<|audio_soft_token|>"))
    eoa_id = tokenizer.convert_tokens_to_ids("<audio|>")
    turn_end_id = tokenizer.encode("<turn|>", add_special_tokens=False)[0]

    print(f"🚀 Loading Stage-1 V2 Thinker ({args.stage1_merged}) for Weight-Level RSI DPO on {device}...", flush=True)
    base_model = Gemma4ForConditionalGeneration.from_pretrained(args.stage1_merged, dtype=dtype).to(device)
    lcfg = LoraConfig(
        r=args.lora_rank,
        lora_alpha=args.lora_rank,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(base_model, lcfg)
    model.config.use_cache = True

    @torch.no_grad()
    def eval_ood() -> Tuple[float, float]:
        model.eval()
        rewards: List[float] = []
        echo_tot = 0
        echo_fp = 0
        for r in val_pool:
            p_ids, feats, fmask = encode_prompt_multimodal(r, data_root, tokenizer, audio_fe, boa_id, audio_soft_id, eoa_id)
            out = model.generate(
                input_ids=p_ids.to(device),
                attention_mask=torch.ones_like(p_ids, device=device),
                input_features=feats.to(device=device, dtype=dtype),
                input_features_mask=fmask.to(device),
                max_new_tokens=88,
                do_sample=False,
                eos_token_id=[turn_end_id, tokenizer.eos_token_id],
            )
            gen_txt = tokenizer.decode(out[0, p_ids.shape[1] :], skip_special_tokens=False)
            rew, diag = score_rollout(r, gen_txt)
            rewards.append(rew)
            if r.get("duplex_state") == "<unused5>":
                echo_tot += 1
                if diag["echo_false_barge"]:
                    echo_fp += 1
        return round(float(np.mean(rewards)), 4), round(echo_fp / max(1, echo_tot), 4)

    out_dir = Path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    inc_reward, inc_echo_fp = eval_ood()
    print(f"📊 Incumbent OOD Baseline (Iter 0): reward={inc_reward:+.4f} | echo_false_barge={inc_echo_fp * 100:.2f}%", flush=True)

    # Save incumbent adapter snapshot for safe rollback if any iteration fails promotion gate
    best_adapter_dir = out_dir / "best_dpo_adapter"
    model.save_pretrained(str(best_adapter_dir))
    history_log: List[Dict[str, Any]] = [{"iter": 0, "ood_reward": inc_reward, "echo_false_barge": inc_echo_fp, "promoted": True}]

    for it in range(1, args.iterations + 1):
        t0 = time.time()
        print(f"\n==================== WEIGHT-LEVEL RSI ITERATION {it}/{args.iterations} ====================", flush=True)
        batch_rows = random.sample(train_pool, min(args.prompts_per_iter, len(train_pool)))

        # Step 1 & 2: Online Self-Play Rollouts + Multi-Axis Grounded Reward Verifier
        model.eval()
        pairs: List[Dict[str, Any]] = []
        for idx_r, r in enumerate(batch_rows, 1):
            p_ids, feats, fmask = encode_prompt_multimodal(r, data_root, tokenizer, audio_fe, boa_id, audio_soft_id, eoa_id)
            scored_cands: List[Tuple[float, List[int]]] = []
            with torch.no_grad():
                for _g in range(args.group_size):
                    out = model.generate(
                        input_ids=p_ids.to(device),
                        attention_mask=torch.ones_like(p_ids, device=device),
                        input_features=feats.to(device=device, dtype=dtype),
                        input_features_mask=fmask.to(device),
                        max_new_tokens=88,
                        do_sample=True,
                        temperature=0.75,
                        top_p=0.92,
                        eos_token_id=[turn_end_id, tokenizer.eos_token_id],
                    )
                    resp_ids = out[0, p_ids.shape[1] :].tolist()
                    if not resp_ids:
                        continue
                    gen_txt = tokenizer.decode(resp_ids, skip_special_tokens=False)
                    rew, _ = score_rollout(r, gen_txt)
                    scored_cands.append((rew, resp_ids))

            if len(scored_cands) >= 2:
                scored_cands.sort(key=lambda x: x[0])
                lo_rew, rej_ids = scored_cands[0]
                hi_rew, ch_ids = scored_cands[-1]
                # Also allow ground-truth target as oracle chosen if all rollouts missed!
                if hi_rew < 0.70:
                    gt_ids = tokenizer.encode(r["target_text"], add_special_tokens=False) + [turn_end_id]
                    ch_ids, hi_rew = gt_ids, 1.0
                if hi_rew - lo_rew >= 0.20 and ch_ids != rej_ids:
                    pairs.append({
                        "p_ids": p_ids,
                        "feats": feats,
                        "fmask": fmask,
                        "chosen": ch_ids,
                        "rejected": rej_ids,
                        "margin": hi_rew - lo_rew,
                    })
            if idx_r % 50 == 0 or idx_r == len(batch_rows):
                print(f"   [Iter {it}] rolled out {idx_r}/{len(batch_rows)} -> mined {len(pairs)} DPO preference pairs", flush=True)

        if not pairs:
            print(f"⚠️ Iter {it}: no informative preference pairs mined; skipping update.", flush=True)
            continue

        # Step 3: Regularized Online DPO + Positive NLL Anchor (RPO)
        model.train()
        model.config.use_cache = False
        trainable = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.01)
        opt.zero_grad()
        dpo_losses: List[float] = []

        for pi, pair in enumerate(pairs, 1):
            p_ids, feats, fmask = pair["p_ids"], pair["feats"], pair["fmask"]
            ch_ids, rej_ids = pair["chosen"], pair["rejected"]

            # Reference logprobs with ZERO extra VRAM via disable_adapter()!
            with model.disable_adapter():
                ref_ch_lp, _ = _seq_logprob(model, p_ids, ch_ids, feats, fmask, device, dtype, no_grad=True)
                ref_rej_lp, _ = _seq_logprob(model, p_ids, rej_ids, feats, fmask, device, dtype, no_grad=True)

            pol_ch_lp, ch_nll = _seq_logprob(model, p_ids, ch_ids, feats, fmask, device, dtype, no_grad=False)
            pol_rej_lp, _ = _seq_logprob(model, p_ids, rej_ids, feats, fmask, device, dtype, no_grad=False)

            logit_diff = args.dpo_beta * ((pol_ch_lp - ref_ch_lp) - (pol_rej_lp - ref_rej_lp))
            loss_dpo = -F.logsigmoid(logit_diff)
            loss = loss_dpo + args.rpo_alpha * ch_nll
            (loss / args.grad_accum).backward()
            dpo_losses.append(float(loss.item()))

            if pi % args.grad_accum == 0 or pi == len(pairs):
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                opt.step()
                opt.zero_grad()

        model.config.use_cache = True
        cand_reward, cand_echo_fp = eval_ood()
        promoted = (cand_reward >= inc_reward + 0.005) and (cand_echo_fp <= inc_echo_fp + 0.005)
        if promoted:
            inc_reward, inc_echo_fp = cand_reward, cand_echo_fp
            model.save_pretrained(str(best_adapter_dir))
            status_str = "✅ PROMOTED"
        else:
            # Strict rollback to incumbent adapter!
            from peft import set_peft_model_state_dict
            from safetensors.torch import load_file

            st_file = best_adapter_dir / "adapter_model.safetensors"
            if st_file.is_file():
                set_peft_model_state_dict(model, load_file(str(st_file)))
            status_str = "🛑 ROLLED BACK (failed OOD promotion gate)"

        print(
            f"{status_str} | Iter {it} ({time.time() - t0:.1f}s) | mean_loss={np.mean(dpo_losses):.4f} "
            f"| OOD reward={cand_reward:+.4f} (inc={inc_reward:+.4f}) | echo_fp={cand_echo_fp * 100:.2f}%",
            flush=True,
        )
        history_log.append({
            "iter": it,
            "n_pairs": len(pairs),
            "ood_reward": cand_reward,
            "echo_false_barge": cand_echo_fp,
            "promoted": promoted,
        })

    (out_dir / "rsi_dpo_history.json").write_text(json.dumps(history_log, indent=2), encoding="utf-8")

    # Merge final winning RSI DPO weights cleanly into a standalone BF16 Gemma-4 checkpoint!
    merged_out = out_dir / "merged"
    print(f"📦 Exporting final Weight-RSI merged BF16 Thinker to {merged_out}...", flush=True)
    merged = model.merge_and_unload()
    merged_out.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(str(merged_out))
    tokenizer.save_pretrained(str(merged_out))
    audio_fe.save_pretrained(str(merged_out))
    print(f"✅ Final Weight-Level RSI Gemma-4-E2B Thinker ready at {merged_out}!", flush=True)


if __name__ == "__main__":
    main()
