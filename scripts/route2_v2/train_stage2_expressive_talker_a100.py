#!/usr/bin/env python3
"""
Gemma-4-E2B Route 2 V2 Stage-2 Two-Phase Expressive Talker Trainer (A100 / H100).

Improvements over V1:
  1. Extracts exact multimodal 1536-dim continuous hidden_states from our Stage-1 V2 Thinker
     and caches them on disk (`feature_cache.pt`) for instant resumption.
  2. Two-Phase Curriculum on A100/H100 (BF16):
     - Phase 2a (Bridge Alignment): Freezes the pristine 200K-dialogue 24L Qwen2 Talker backbone,
       trains ONLY `gemma_norm + input_proj + gate` (`lr=2.5e-4`) until `fusion_gate` locks onto
       Gemma-4's expressive prosody representations.
     - Phase 2b (Top-Layer Expressive Polish): Unfreezes ONLY `layers[20:24] + norm + lm_head + bridge`
       at gentle `lr=2e-5` (protecting bottom 20 articulation layers) so output voice gains warmth,
       natural rhythm, and clean endings without harming pronunciation!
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
from transformers import AutoTokenizer
from transformers.models.gemma4.feature_extraction_gemma4 import Gemma4AudioFeatureExtractor
from transformers.models.gemma4.modeling_gemma4 import Gemma4ForConditionalGeneration

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from gemma4_omni_route2 import (  # noqa: E402
    Cosy2StreamingVocoder,
    Gemma4SpeechGenerator,
    TalkerStreamSession,
    ensure_gemma4_duplex_special_tokens,
)
from gemma4_omni_route2.harness import sanitize_spoken_text  # noqa: E402

SR = 16000


def count_audio_soft_tokens(mask_1d: torch.Tensor) -> int:
    t = int(mask_1d.shape[0])
    m = mask_1d
    for _ in range(2):
        t_out = (t + 2 - 3) // 2 + 1
        m = m[::2][:t_out]
        t = int(m.shape[0])
    return int(m.sum().item())


@torch.no_grad()
def extract_v2_hidden_states(
    jsonl_path: Path,
    data_root: Path,
    thinker: Gemma4ForConditionalGeneration,
    tokenizer,
    audio_fe: Gemma4AudioFeatureExtractor,
    device: str,
    dtype: torch.dtype,
    max_items: int = 0,
) -> List[Dict[str, Any]]:
    rows = [json.loads(l) for l in jsonl_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    if max_items > 0:
        rows = rows[:max_items]

    enc = lambda s: tokenizer.encode(s, add_special_tokens=False)
    boa_id = tokenizer.convert_tokens_to_ids("<|audio>")
    audio_soft_id = int(getattr(tokenizer, "audio_token_id", None) or tokenizer.convert_tokens_to_ids("<|audio_soft_token|>"))
    eoa_id = tokenizer.convert_tokens_to_ids("<audio|>")

    out: List[Dict[str, Any]] = []
    t0 = time.time()
    for i, r in enumerate(rows, 1):
        ap = data_root / r["audio_path"]
        wav, _ = sf.read(str(ap), dtype="float32")
        if wav.ndim > 1:
            wav = wav.mean(axis=-1)
        if len(wav) > 57600:
            wav = wav[:57600]
        f_out = audio_fe([wav], sampling_rate=SR, return_tensors="pt")
        feats = f_out["input_features"].to(device=device, dtype=dtype)
        fmask = f_out["input_features_mask"].to(device)
        n_soft = count_audio_soft_tokens(fmask[0])

        prefix_ids = (
            [tokenizer.bos_token_id]
            + enc(r["system_prompt"])
            + enc("<|turn>user\n")
            + (enc(r["user_prefix"]) if r.get("user_prefix") else [])
            + [boa_id]
            + [audio_soft_id] * n_soft
            + [eoa_id]
            + enc("<turn|>\n<|turn>model\n")
        )
        if r.get("tool_obs"):
            prefix_ids += enc(r["tool_obs"])

        spoken_clean = sanitize_spoken_text(r["spoken_text"])
        if not spoken_clean:
            continue
        spoken_ids = enc(spoken_clean)
        full_ids = prefix_ids + spoken_ids + enc("<turn|>\n")
        span_start = len(prefix_ids)
        span_end = span_start + len(spoken_ids)

        inp = torch.tensor([full_ids], dtype=torch.long, device=device)
        m_out = thinker.model(
            input_ids=inp,
            attention_mask=torch.ones_like(inp),
            input_features=feats,
            input_features_mask=fmask,
            use_cache=False,
        )
        h_all = m_out.last_hidden_state[0]  # [L, 1536]
        # Autoregressive alignment: hidden state at `pos - 1` predicts token at `pos`!
        piece_h = h_all[span_start - 1 : span_end - 1].detach().cpu().to(torch.bfloat16)
        pieces = [tokenizer.decode([tid], skip_special_tokens=False) for tid in spoken_ids]

        out.append({
            "piece_hiddens": piece_h,
            "pieces": pieces,
            "speech_units": r["speech_units"],
            "spoken_text": spoken_clean,
        })
        if i % 500 == 0 or i == len(rows):
            print(f"   extracted {i}/{len(rows)} multimodal hidden states ({time.time() - t0:.1f}s)", flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--thinker-path", default="saves/gemma4_route2_v2_stage1/merged")
    ap.add_argument("--donor-talker", default="ICTNLP/LLaMA-Omni2-1.5B-Bilingual")
    ap.add_argument("--data-dir", default="data/gemma4_route2_v2")
    ap.add_argument("--output-dir", default="saves/gemma4_route2_v2_stage2_talker")
    ap.add_argument("--phase1-epochs", type=int, default=2, help="Bridge-only warmup epochs")
    ap.add_argument("--phase2-epochs", type=int, default=4, help="Top-4-layer expressive polish epochs")
    ap.add_argument("--unfreeze-top-layers", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--lr-bridge", type=float, default=2.5e-4)
    ap.add_argument("--lr-top", type=float, default=2.0e-5)
    ap.add_argument("--max-items", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    dtype = torch.bfloat16 if device in ("cuda", "mps") else torch.float32
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    data_root = Path(args.data_dir).resolve()
    out_dir = Path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_pt = out_dir / "stage2_hidden_cache.pt"

    if cache_pt.is_file():
        print(f"📦 Loading cached Stage-1 V2 hidden states from {cache_pt}...", flush=True)
        cached = torch.load(str(cache_pt), map_location="cpu", weights_only=False)
        train_raw, valid_raw = cached["train"], cached["valid"]
    else:
        print(f"🚀 Extracting frozen 1536-dim hidden states from {args.thinker_path} on {device}...", flush=True)
        tokenizer = AutoTokenizer.from_pretrained(args.thinker_path)
        ensure_gemma4_duplex_special_tokens(tokenizer)
        audio_fe = Gemma4AudioFeatureExtractor.from_pretrained(args.thinker_path)
        thinker = Gemma4ForConditionalGeneration.from_pretrained(args.thinker_path, dtype=dtype).to(device).eval()
        thinker.requires_grad_(False)

        train_raw = extract_v2_hidden_states(
            data_root / "stage2" / "train.jsonl", data_root, thinker, tokenizer, audio_fe, device, dtype, args.max_items
        )
        valid_raw = extract_v2_hidden_states(
            data_root / "stage2" / "valid.jsonl",
            data_root,
            thinker,
            tokenizer,
            audio_fe,
            device,
            dtype,
            min(200, args.max_items) if args.max_items else 200,
        )
        torch.save({"train": train_raw, "valid": valid_raw}, str(cache_pt))
        del thinker
        if device == "cuda":
            torch.cuda.empty_cache()

    print(f"🚀 Loading pristine 24-layer donor Talker ({args.donor_talker})...", flush=True)
    talker = Gemma4SpeechGenerator.from_llama_omni2_pretrained(
        donor_repo_id=args.donor_talker,
        torch_dtype=dtype,
    ).to(device)

    def _align(items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        res = []
        for it in items:
            th, tids = talker.align_pieces_to_tts(it["piece_hiddens"], it["pieces"])
            if th is not None and tids is not None and len(it["speech_units"]) >= 6:
                res.append({
                    "gemma_hidden": th,
                    "tts_ids": tids.cpu(),
                    "speech_units": it["speech_units"],
                    "spoken_text": it["spoken_text"],
                })
        return res

    train_set = _align(train_raw)
    valid_set = _align(valid_raw) or train_set[:8]
    print(f"✅ Aligned Stage-2 Talker sets: train={len(train_set)}, valid={len(valid_set)}", flush=True)

    @torch.no_grad()
    def _eval() -> Tuple[float, float]:
        talker.eval()
        losses, gates = [], []
        for i in range(0, len(valid_set), args.batch_size):
            batch = valid_set[i : i + args.batch_size]
            bh = [x["gemma_hidden"].to(device=device, dtype=dtype) for x in batch]
            bt = [x["tts_ids"].to(device=device) for x in batch]
            bu = [x["speech_units"] for x in batch]
            l, gm = talker.forward_batch_loss(bh, bt, bu)
            losses.append(float(l.item()))
            gates.append(float(gm.item()))
        talker.train()
        return float(np.mean(losses)), float(np.mean(gates))

    best_val = float("inf")

    def _run_phase(phase_name: str, epochs: int, param_groups: List[Dict[str, Any]]) -> None:
        nonlocal best_val
        if epochs <= 0:
            return
        opt = torch.optim.AdamW(param_groups)
        steps_ep = max(1, math.ceil(len(train_set) / (args.batch_size * args.grad_accum)))
        tot_steps = max(1, steps_ep * epochs)
        warm = max(1, int(tot_steps * 0.08))
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt,
            lambda s: (s + 1) / warm if s < warm else 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * (s - warm) / max(1, tot_steps - warm))),
        )
        print(f"\n🔥 [{phase_name}] {epochs} epochs ({tot_steps} opt steps)...", flush=True)
        talker.train()
        for ep in range(1, epochs + 1):
            t0 = time.time()
            random.shuffle(train_set)
            tr_l = []
            opt.zero_grad()
            nb = math.ceil(len(train_set) / args.batch_size)
            for bi in range(nb):
                batch = train_set[bi * args.batch_size : (bi + 1) * args.batch_size]
                bh = [x["gemma_hidden"].to(device=device, dtype=dtype) for x in batch]
                bt = [x["tts_ids"].to(device=device) for x in batch]
                bu = [x["speech_units"] for x in batch]
                loss, _ = talker.forward_batch_loss(bh, bt, bu)
                tr_l.append(float(loss.item()))
                (loss / args.grad_accum).backward()
                if (bi + 1) % args.grad_accum == 0 or (bi + 1) == nb:
                    torch.nn.utils.clip_grad_norm_(talker.parameters(), 1.0)
                    opt.step()
                    sched.step()
                    opt.zero_grad()
            vl, vg = _eval()
            mark = ""
            if vl <= best_val:
                best_val = vl
                talker.save_checkpoint(str(out_dir))
                mark = " [saved best]"
            print(
                f"  [{phase_name} Ep {ep}/{epochs}] train_loss={np.mean(tr_l):.4f} "
                f"| val_loss={vl:.4f} | gate_mean={vg:.3f} | {time.time() - t0:.1f}s{mark}",
                flush=True,
            )

    bridge_params = (
        list(talker.gemma_norm.parameters())
        + list(talker.input_proj.parameters())
        + list(talker.gate.parameters())
    )

    # Phase 2a: Bridge-only alignment (24L backbone 100% frozen!)
    for p in talker.model.parameters():
        p.requires_grad_(False)
    for p in bridge_params:
        p.requires_grad_(True)
    _run_phase(
        "Phase-2a Bridge Warmup",
        args.phase1_epochs,
        [{"params": bridge_params, "lr": args.lr_bridge, "weight_decay": 0.01}],
    )

    # Phase 2b: Unfreeze ONLY top-N layers + final norm + lm_head for expressive human prosody polish!
    n_layers = len(talker.model.model.layers)
    top_start = max(0, n_layers - args.unfreeze_top_layers)
    top_params: List[torch.nn.Parameter] = []
    for li in range(top_start, n_layers):
        for p in talker.model.model.layers[li].parameters():
            p.requires_grad_(True)
            top_params.append(p)
    for mod in (talker.model.model.norm, talker.model.lm_head):
        for p in mod.parameters():
            p.requires_grad_(True)
            top_params.append(p)

    _run_phase(
        f"Phase-2b Top-{args.unfreeze_top_layers}L Expressive Polish",
        args.phase2_epochs,
        [
            {"params": bridge_params, "lr": args.lr_bridge * 0.35, "weight_decay": 0.01},
            {"params": top_params, "lr": args.lr_top, "weight_decay": 0.01},
        ],
    )

    print(f"✅ Stage-2 V2 Expressive Talker saved to {out_dir} (best val_loss={best_val:.4f})", flush=True)


if __name__ == "__main__":
    main()
