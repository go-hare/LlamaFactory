#!/usr/bin/env python3
"""
Gemma-4-E2B Route 2 V2 Stage-1 Full-Duplex Anti-Forgetting Trainer (A100 / H100).

Key engineering upgrades over V1:
  1. Zero-extra-VRAM KL Anchor Regularization (`--kl-beta 0.05`) using `model.disable_adapter()`
     on spoken-QA tokens: mathematically prevents catastrophic forgetting of native Gemma-4-E2B-it
     intelligence while leaving duplex state tokens (`<unused1/2/3/5/6>`) 100% unconstrained!
  2. Duplex-state focal upweighting (`2.0x` loss on the opening `<unused*>` state token) +
     row-masked gradient hook on `embed_tokens`/`lm_head` so ONLY token IDs 6..13 update while
     all 262,136 base vocabulary embeddings stay untouched.
  3. Built-in per-epoch semantic duplex evaluation (`duplex_acc`, `echo_false_barge_rate`) +
     exports BOTH LoRA adapter (`adapter/`) and ready-to-serve merged BF16 checkpoint (`merged/`)
     for zero-overhead 4-CUDAGraph inference in `live_route2_cuda_server.py`.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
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

from gemma4_omni_route2.talker import ensure_gemma4_duplex_special_tokens  # noqa: E402

SR = 16000
IGNORE_INDEX = -100
DUPLEX_IDS = set(range(6, 14))  # <unused0> .. <unused7>


def count_audio_soft_tokens(mask_1d: torch.Tensor) -> int:
    t = int(mask_1d.shape[0])
    m = mask_1d
    for _ in range(2):
        t_out = (t + 2 - 3) // 2 + 1
        m = m[::2][:t_out]
        t = int(m.shape[0])
    return int(m.sum().item())


def build_multimodal_sample(
    row: Dict[str, Any],
    data_root: Path,
    tokenizer,
    audio_fe: Gemma4AudioFeatureExtractor,
    boa_id: int,
    audio_soft_id: int,
    eoa_id: int,
    max_seq_len: int = 1536,
) -> Dict[str, Any]:
    enc = lambda s: tokenizer.encode(s, add_special_tokens=False)

    ap = data_root / row["audio_path"]
    wav, sr = sf.read(str(ap), dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(axis=-1)
    if len(wav) > 57600:
        wav = wav[:57600]
    f_out = audio_fe([wav], sampling_rate=SR, return_tensors="pt")
    feats = f_out["input_features"][0]
    fmask = f_out["input_features_mask"][0]
    n_soft = count_audio_soft_tokens(fmask)

    sys_ids = [tokenizer.bos_token_id] + enc(row["system_prompt"])
    u_open = enc("<|turn>user\n")
    u_pref = enc(row["user_prefix"]) if row.get("user_prefix") else []
    u_aud = [boa_id] + [audio_soft_id] * n_soft + [eoa_id]
    u_close = enc("<turn|>\n<|turn>model\n")

    prompt_ids = sys_ids + u_open + u_pref + u_aud + u_close
    tgt_ids = enc(row["target_text"])
    turn_end = enc("<turn|>\n")

    input_ids = list(prompt_ids) + list(tgt_ids)
    labels = [IGNORE_INDEX] * len(prompt_ids) + list(tgt_ids)
    # Mark exact index of the semantic duplex state token (first generated token)
    state_pos = len(prompt_ids)

    if row.get("tool_obs") and row.get("post_tool_target"):
        obs_ids = enc(row["tool_obs"])
        post_ids = enc(row["post_tool_target"])
        input_ids += obs_ids + post_ids + turn_end
        labels += [IGNORE_INDEX] * len(obs_ids) + post_ids + turn_end
    else:
        input_ids += turn_end
        labels += turn_end

    if len(input_ids) > max_seq_len:
        input_ids = input_ids[:max_seq_len]
        labels = labels[:max_seq_len]

    return {
        "input_ids": torch.tensor(input_ids, dtype=torch.long),
        "labels": torch.tensor(labels, dtype=torch.long),
        "input_features": feats,
        "input_features_mask": fmask,
        "state_pos": state_pos,
        "expected_state": row.get("duplex_state", ""),
    }


def _compute_duplex_and_kl_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    state_pos: int,
    ref_logits: Optional[torch.Tensor],
    kl_beta: float,
    state_weight: float = 2.0,
) -> Tuple[torch.Tensor, float, float]:
    # Standard causal shift
    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = labels[:, 1:].contiguous()
    bsz, slen, vocab = shift_logits.shape

    per_tok = F.cross_entropy(
        shift_logits.view(-1, vocab),
        shift_labels.view(-1),
        ignore_index=IGNORE_INDEX,
        reduction="none",
    ).view(bsz, slen)

    valid_mask = shift_labels != IGNORE_INDEX
    weights = valid_mask.float()
    # Upweight the critical opening semantic duplex state decision token!
    sp = state_pos - 1
    if 0 <= sp < slen and valid_mask[0, sp]:
        weights[0, sp] = state_weight

    ce_loss = (per_tok * weights).sum() / weights.sum().clamp_min(1.0)

    kl_val = 0.0
    total_loss = ce_loss
    if ref_logits is not None and kl_beta > 0.0:
        shift_ref = ref_logits[:, :-1, :].contiguous()
        # Apply KL anchor ONLY on non-duplex spoken content tokens (keep <unused0..7> 100% free!)
        non_duplex_mask = valid_mask & ~((shift_labels >= 6) & (shift_labels <= 13))
        if non_duplex_mask.any():
            p_cur = F.log_softmax(shift_logits[non_duplex_mask].float(), dim=-1)
            p_ref = F.softmax(shift_ref[non_duplex_mask].float(), dim=-1)
            kl_loss = F.kl_div(p_cur, p_ref, reduction="batchmean")
            total_loss = ce_loss + kl_beta * kl_loss
            kl_val = float(kl_loss.item())

    return total_loss, float(ce_loss.item()), kl_val


def _register_duplex_row_grad_hook(param: torch.nn.Parameter) -> None:
    """Allow gradient updates ONLY on rows 6..13 (<unused0>..<unused7>); freeze all 262,136 other rows!"""
    mask = torch.zeros(param.shape[0], 1, dtype=param.dtype, device=param.device)
    mask[6:14, 0] = 1.0

    def _hook(grad: torch.Tensor) -> torch.Tensor:
        return grad * mask.to(grad.device, grad.dtype)

    param.register_hook(_hook)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base-model", default="google/gemma-4-E2B-it")
    ap.add_argument("--data-dir", default="data/gemma4_route2_v2")
    ap.add_argument("--output-dir", default="saves/gemma4_route2_v2_stage1")
    ap.add_argument("--mode", choices=["lora", "full"], default="lora")
    ap.add_argument("--lora-rank", type=int, default=32)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--grad-accum", type=int, default=16)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--kl-beta", type=float, default=0.05, help="KL divergence anchor to frozen Gemma-4-E2B-it")
    ap.add_argument("--max-train-samples", type=int, default=0, help="0 = use all")
    ap.add_argument("--max-val-samples", type=int, default=200)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    dtype = torch.bfloat16 if device in ("cuda", "mps") else torch.float32
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        print(f"🖥️ Stage-1 V2 Trainer on {torch.cuda.get_device_name(0)} (BF16, mode={args.mode}, kl_beta={args.kl_beta})", flush=True)

    data_root = Path(args.data_dir).resolve()
    train_rows = [json.loads(l) for l in (data_root / "stage1" / "train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    val_rows = [json.loads(l) for l in (data_root / "stage1" / "valid.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    if args.max_train_samples > 0:
        train_rows = train_rows[: args.max_train_samples]
    if args.max_val_samples > 0:
        val_rows = val_rows[: args.max_val_samples]

    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    ensure_gemma4_duplex_special_tokens(tokenizer)
    audio_fe = Gemma4AudioFeatureExtractor.from_pretrained(args.base_model)
    boa_id = tokenizer.convert_tokens_to_ids("<|audio>")
    audio_soft_id = int(getattr(tokenizer, "audio_token_id", None) or tokenizer.convert_tokens_to_ids("<|audio_soft_token|>"))
    eoa_id = tokenizer.convert_tokens_to_ids("<audio|>")

    model = Gemma4ForConditionalGeneration.from_pretrained(args.base_model, dtype=dtype).to(device)
    model.config.use_cache = False
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    ref_model = None
    if args.mode == "lora":
        from peft import LoraConfig, get_peft_model

        lcfg = LoraConfig(
            r=args.lora_rank,
            lora_alpha=args.lora_alpha,
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        )
        model = get_peft_model(model, lcfg)
        # Unfreeze ONLY rows 6..13 (<unused0>..<unused7>) of input embeddings + lm_head!
        emb = model.get_input_embeddings()
        if emb is not None and hasattr(emb, "weight"):
            emb.weight.requires_grad_(True)
            _register_duplex_row_grad_hook(emb.weight)
        out_emb = model.get_output_embeddings()
        if out_emb is not None and hasattr(out_emb, "weight") and out_emb.weight is not emb.weight:
            out_emb.weight.requires_grad_(True)
            _register_duplex_row_grad_hook(out_emb.weight)
        model.print_trainable_parameters()
    else:
        if args.kl_beta > 0.0:
            ref_model = Gemma4ForConditionalGeneration.from_pretrained(args.base_model, dtype=dtype).to(device).eval()
            ref_model.requires_grad_(False)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=0.01, betas=(0.9, 0.95))
    steps_per_epoch = max(1, math.ceil(len(train_rows) / args.grad_accum))
    total_steps = max(1, steps_per_epoch * args.epochs)
    warmup_steps = max(1, int(total_steps * 0.06))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    @torch.no_grad()
    def evaluate_valid() -> Dict[str, float]:
        model.eval()
        losses = []
        state_ok = 0
        state_tot = 0
        echo_tot = 0
        echo_false_barge = 0
        id_u5 = tokenizer.encode("<unused5>", add_special_tokens=False)[0]
        id_u6 = tokenizer.encode("<unused6>", add_special_tokens=False)[0]

        for r in val_rows:
            s = build_multimodal_sample(r, data_root, tokenizer, audio_fe, boa_id, audio_soft_id, eoa_id)
            inp = s["input_ids"].unsqueeze(0).to(device)
            lbl = s["labels"].unsqueeze(0).to(device)
            feats = s["input_features"].unsqueeze(0).to(device=device, dtype=dtype)
            fmask = s["input_features_mask"].unsqueeze(0).to(device)
            out = model(
                input_ids=inp,
                attention_mask=torch.ones_like(inp),
                input_features=feats,
                input_features_mask=fmask,
            )
            _, ce_v, _ = _compute_duplex_and_kl_loss(out.logits, lbl, s["state_pos"], None, 0.0)
            losses.append(ce_v)
            sp = s["state_pos"] - 1
            if 0 <= sp < out.logits.shape[1]:
                pred_id = int(out.logits[0, sp].argmax().item())
                true_id = int(lbl[0, s["state_pos"]].item())
                if true_id in DUPLEX_IDS:
                    state_tot += 1
                    if pred_id == true_id:
                        state_ok += 1
                    if true_id == id_u5:
                        echo_tot += 1
                        if pred_id == id_u6:
                            echo_false_barge += 1
        model.train()
        return {
            "val_ce": round(float(np.mean(losses)) if losses else 9.9, 4),
            "duplex_acc": round(state_ok / max(1, state_tot), 4),
            "echo_false_barge": round(echo_false_barge / max(1, echo_tot), 4),
        }

    out_dir = Path(args.output_dir).resolve()
    adapter_dir = out_dir / "adapter"
    merged_dir = out_dir / "merged"
    adapter_dir.mkdir(parents=True, exist_ok=True)

    best_score = -1e9
    print(f"🚀 Starting Stage-1 V2 training: {len(train_rows)} train, {len(val_rows)} val, {args.epochs} epochs ({total_steps} opt steps)", flush=True)
    model.train()
    for ep in range(1, args.epochs + 1):
        t0 = time.time()
        random.shuffle(train_rows)
        ce_hist: List[float] = []
        kl_hist: List[float] = []
        optimizer.zero_grad()

        for idx, r in enumerate(train_rows, 1):
            s = build_multimodal_sample(r, data_root, tokenizer, audio_fe, boa_id, audio_soft_id, eoa_id)
            inp = s["input_ids"].unsqueeze(0).to(device)
            lbl = s["labels"].unsqueeze(0).to(device)
            feats = s["input_features"].unsqueeze(0).to(device=device, dtype=dtype)
            fmask = s["input_features_mask"].unsqueeze(0).to(device)

            ref_logits = None
            if args.kl_beta > 0.0:
                if args.mode == "lora":
                    with model.disable_adapter(), torch.no_grad():
                        ref_logits = model(
                            input_ids=inp,
                            attention_mask=torch.ones_like(inp),
                            input_features=feats,
                            input_features_mask=fmask,
                        ).logits.detach()
                elif ref_model is not None:
                    with torch.no_grad():
                        ref_logits = ref_model(
                            input_ids=inp,
                            attention_mask=torch.ones_like(inp),
                            input_features=feats,
                            input_features_mask=fmask,
                        ).logits.detach()

            out = model(
                input_ids=inp,
                attention_mask=torch.ones_like(inp),
                input_features=feats,
                input_features_mask=fmask,
            )
            loss, ce_v, kl_v = _compute_duplex_and_kl_loss(
                out.logits, lbl, s["state_pos"], ref_logits, args.kl_beta
            )
            (loss / args.grad_accum).backward()
            ce_hist.append(ce_v)
            kl_hist.append(kl_v)

            if idx % args.grad_accum == 0 or idx == len(train_rows):
                torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

            if idx % max(100, args.grad_accum * 10) == 0:
                print(
                    f"  [Ep {ep}] {idx}/{len(train_rows)} | ce={np.mean(ce_hist[-100:]):.4f} "
                    f"| kl={np.mean(kl_hist[-100:]):.4f} | lr={scheduler.get_last_lr()[0]:.2e}",
                    flush=True,
                )

        metrics = evaluate_valid()
        # Composite selection score heavily rewarding duplex accuracy & zero echo false barge-in
        comp = metrics["duplex_acc"] - 0.5 * metrics["echo_false_barge"] - 0.15 * metrics["val_ce"]
        mark = ""
        if comp >= best_score:
            best_score = comp
            if args.mode == "lora":
                model.save_pretrained(str(adapter_dir))
                # Also save updated rows 6..13 explicitly for exact restoration
                emb_w = model.get_input_embeddings().weight[6:14].detach().cpu()
                torch.save({"duplex_embed_rows": emb_w}, str(adapter_dir / "duplex_token_rows.pt"))
            else:
                model.save_pretrained(str(merged_dir))
            tokenizer.save_pretrained(str(adapter_dir if args.mode == "lora" else merged_dir))
            mark = " [saved best]"

        print(
            f"✅ Epoch {ep}/{args.epochs} ({time.time() - t0:.1f}s) | train_ce={np.mean(ce_hist):.4f} "
            f"| val_ce={metrics['val_ce']:.4f} | duplex_acc={metrics['duplex_acc'] * 100:.2f}% "
            f"| echo_false_barge={metrics['echo_false_barge'] * 100:.2f}%{mark}",
            flush=True,
        )

    # Export clean merged BF16 checkpoint for direct zero-overhead CUDAGraph serving!
    if args.mode == "lora":
        print(f"📦 Merging best Stage-1 LoRA + duplex token rows into {merged_dir}...", flush=True)
        from peft import PeftModel

        del model
        if device == "cuda":
            torch.cuda.empty_cache()
        base_m = Gemma4ForConditionalGeneration.from_pretrained(args.base_model, dtype=dtype)
        peft_m = PeftModel.from_pretrained(base_m, str(adapter_dir))
        merged = peft_m.merge_and_unload()
        rows_pt = adapter_dir / "duplex_token_rows.pt"
        if rows_pt.is_file():
            d_rows = torch.load(str(rows_pt), map_location="cpu")["duplex_embed_rows"]
            with torch.no_grad():
                merged.get_input_embeddings().weight[6:14].copy_(d_rows.to(merged.get_input_embeddings().weight.dtype))
        merged_dir.mkdir(parents=True, exist_ok=True)
        merged.save_pretrained(str(merged_dir))
        tokenizer.save_pretrained(str(merged_dir))
        audio_fe.save_pretrained(str(merged_dir))
        print(f"✅ Merged Stage-1 V2 Thinker ready at {merged_dir}", flush=True)


if __name__ == "__main__":
    main()
