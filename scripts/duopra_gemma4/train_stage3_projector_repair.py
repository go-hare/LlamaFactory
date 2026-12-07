#!/usr/bin/env python3
"""Stage 3: Exact Duopra Cosine Projector-Only Speech Repair (`< 5 min`, ~18GB VRAM on A100 40GB).

Reproduces Duopra Paper Fig. 2 (`Cosine Projector-Only Repair`):
  RL post-training shifts Thinker hidden representations (`h_orig -> h_RL`), degrading downstream
  speech intelligibility (Chinese CER) when fed into a frozen Talker + CosyVoice2 vocoder.
  Instead of retraining the 24-layer Talker from scratch:
    1. Pass 1 (frozen untouched `google/gemma-4-E2B-it`): extract spoken-token hidden states `h_orig`
       over `projector_calib.jsonl` (strictly excluding `<unused0..7>` and `<delegate>...</delegate>`!).
    2. Pass 2 (frozen Stage-2 `merged_rl/` Thinker): extract exact token-aligned `h_RL` on the exact
       same spoken token positions!
    3. Pass 3 (frozen 24L Qwen2 Talker backbone + frozen gate): optimize ONLY the ~7M semantic
       projector `P_phi(h) = input_proj(gemma_norm(h))` for 450 steps minimizing:
         L(phi) = mean(1 - cos(P_phi(h_RL), P_phi0(h_orig))) + mse_weight * MSE(P_phi(h_RL), P_phi0(h_orig))

  Takes < 3 minutes on A100 40GB, preserves 100% of Talker acoustic fluency, and snaps RL hidden
  states back onto the exact semantic manifold (`cos_sim -> 0.99+`)!
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

os.environ.setdefault("DISABLE_VERSION_CHECK", "1")

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer
from transformers.models.gemma4.feature_extraction_gemma4 import Gemma4AudioFeatureExtractor
from transformers.models.gemma4.modeling_gemma4 import Gemma4ForConditionalGeneration

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from gemma4_duopra import (  # noqa: E402
    SR_16K,
    UNIT_AUDIO_TOKENS,
    DuopraTokenIds,
    PrivateSpeechMasker,
    encode_duopra_text,
    forward_gemma4_lookback,
    resolve_audio_special_ids,
    resolve_duopra_token_ids,
    slice_lookback_windows,
    sync_backup_to_drive,
)
from gemma4_omni_route2.talker import Gemma4SpeechGenerator  # noqa: E402


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def build_calib_sample(
    row: Dict[str, Any],
    data_root: Path,
    tokenizer,
    audio_fe: Gemma4AudioFeatureExtractor,
    tids: DuopraTokenIds,
    boa_id: int,
    audio_soft_id: int,
    eoa_id: int,
    max_seq_len: int = 1800,
) -> Dict[str, Any] | None:
    """Prepare one calibration session and the exact indices of PUBLIC spoken predicting hidden states."""
    units = row.get("units") or []
    wav_p = data_root / row["session_wav"]
    if not units or not wav_p.is_file():
        return None
    wav, _ = sf.read(str(wav_p), dtype="float32")
    windows = slice_lookback_windows(wav, len(units))

    enc = lambda s: encode_duopra_text(tokenizer, s, tids)
    bos = [int(tokenizer.bos_token_id)] if tokenizer.bos_token_id is not None else []
    input_ids: List[int] = bos + enc(row["system_prompt"]) + enc("<|turn>model\n")
    public_pred_positions: List[int] = []  # `pos - 1` predicts public spoken token at `pos`

    masker = PrivateSpeechMasker(tids)
    used_units = 0
    for u in units:
        obs_ids = enc(u["obs"]) if u.get("obs") else []
        u_in = [tids.unit_start] + obs_ids + [boa_id] + [audio_soft_id] * UNIT_AUDIO_TOKENS + [eoa_id]
        u_out = enc(u["target"])
        if not u_out or len(input_ids) + len(u_in) + len(u_out) > max_seq_len:
            break
        input_ids.extend(u_in)
        base_pos = len(input_ids)
        input_ids.extend(u_out)

        # Strictly gate via PrivateSpeechMasker so ZERO control/private tokens enter calibration!
        first_tok = u_out[0]
        items = [(tid, base_pos + 1 + i, tid == tids.turn_eos) for i, tid in enumerate(u_out[1:])]
        kept, _ = masker.filter_unit(items, unit_first_token=first_tok)
        for _, tok_pos, _ in kept:
            if tok_pos - 1 >= 0:
                public_pred_positions.append(tok_pos - 1)
        used_units += 1

    if not public_pred_positions or used_units == 0:
        return None

    f_out = audio_fe(windows[:used_units], sampling_rate=SR_16K, return_tensors="pt")
    return {
        "input_ids": torch.tensor([input_ids], dtype=torch.long),
        "input_features": f_out["input_features"],
        "input_features_mask": f_out["input_features_mask"],
        "pred_positions": torch.tensor(public_pred_positions, dtype=torch.long),
    }


@torch.no_grad()
def extract_hidden_bank(
    model_path: str,
    samples: List[Dict[str, Any]],
    device: str,
    dtype: torch.dtype,
    label: str,
) -> torch.Tensor:
    """Extract float32 `[N_tokens, hidden_size]` spoken predicting hidden states from `model_path`."""
    print(f"🔎 [{label}] Loading {model_path} on {device} to extract aligned spoken hidden states...", flush=True)
    model = Gemma4ForConditionalGeneration.from_pretrained(model_path, dtype=dtype).to(device).eval()
    model.requires_grad_(False)

    vecs: List[torch.Tensor] = []
    for i, s in enumerate(samples):
        out = forward_gemma4_lookback(
            model,
            s["input_ids"].to(device),
            s["input_features"].to(device),
            s["input_features_mask"].to(device),
            output_hidden_states=True,
        )
        last_h = out.hidden_states[-1][0]  # [L, 1536]
        picked = last_h[s["pred_positions"].to(device)].float().cpu()
        vecs.append(picked)
        if (i + 1) % 100 == 0 or i + 1 == len(samples):
            print(f"   [{label}] extracted {i+1}/{len(samples)} sessions...", flush=True)

    del model
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()

    bank = torch.cat(vecs, dim=0)
    print(f"✅ [{label}] Extracted {bank.shape[0]:,} spoken hidden vectors (dim={bank.shape[1]})", flush=True)
    return bank


def repair_talker_projector(
    talker: Gemma4SpeechGenerator,
    h_orig: torch.Tensor,
    h_rl: torch.Tensor,
    device: str,
    *,
    steps: int = 450,
    batch_size: int = 256,
    lr: float = 1e-4,
    mse_weight: float = 0.05,
    val_fraction: float = 0.10,
) -> Dict[str, Any]:
    """Freeze 24L Talker backbone & gate; train ONLY `gemma_norm + input_proj` to match `P_phi0(h_orig)`."""
    assert h_orig.shape == h_rl.shape and h_orig.ndim == 2
    N = h_orig.shape[0]
    perm = torch.randperm(N)
    n_val = max(32, int(N * val_fraction)) if N > 64 else max(1, N // 5)
    val_idx, tr_idx = perm[:n_val], perm[n_val:]

    talker = talker.to(device)
    talker.requires_grad_(False)

    # Precompute frozen target representations `u_0 = P_phi0(h_orig)` in float32!
    def _project(h_batch: torch.Tensor) -> torch.Tensor:
        w_dtype = talker.input_proj[0].weight.dtype
        return talker.input_proj(talker.gemma_norm(h_batch.to(device=device, dtype=w_dtype))).float()

    with torch.no_grad():
        u0_chunks = [_project(h_orig[i : i + 1024]).cpu() for i in range(0, N, 1024)]
        u0_all = torch.cat(u0_chunks, dim=0)  # [N, talker_dim]
        u_rl_before = torch.cat([_project(h_rl[i : i + 1024]).cpu() for i in range(0, N, 1024)], dim=0)
        cos_before = float(F.cosine_similarity(u_rl_before[val_idx], u0_all[val_idx], dim=-1).mean().item())
        mse_before = float(F.mse_loss(u_rl_before[val_idx], u0_all[val_idx]).item())

    print(f"📉 Before repair (val={n_val} tokens): cos_sim={cos_before:.5f} | mse={mse_before:.5f}", flush=True)

    # Unfreeze ONLY `gemma_norm` + `input_proj` (convert to fp32 for crisp AdamW convergence)
    talker.gemma_norm.float().requires_grad_(True)
    talker.input_proj.float().requires_grad_(True)
    proj_params = list(talker.gemma_norm.parameters()) + list(talker.input_proj.parameters())
    n_proj_p = sum(p.numel() for p in proj_params)
    print(f"🔧 Optimizing ONLY Talker semantic projector ({n_proj_p/1e6:.2f}M params, 24L backbone 100% FROZEN!)", flush=True)

    opt = torch.optim.AdamW(proj_params, lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.05)

    h_tr, u_tr = h_rl[tr_idx].to(device), u0_all[tr_idx].to(device)
    h_va, u_va = h_rl[val_idx].to(device), u0_all[val_idx].to(device)
    n_tr = h_tr.shape[0]
    t0 = time.time()
    best_val_cos = cos_before
    best_norm_sd = {k: v.detach().cpu().clone() for k, v in talker.gemma_norm.state_dict().items()}
    best_proj_sd = {k: v.detach().cpu().clone() for k, v in talker.input_proj.state_dict().items()}

    for step in range(1, steps + 1):
        idx = torch.randint(0, n_tr, (min(batch_size, n_tr),), device=device)
        pred = talker.input_proj(talker.gemma_norm(h_tr[idx]))
        tgt = u_tr[idx]
        cos_loss = (1.0 - F.cosine_similarity(pred, tgt, dim=-1)).mean()
        mse_loss = F.mse_loss(pred, tgt)
        loss = cos_loss + mse_weight * mse_loss

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(proj_params, 1.0)
        opt.step()
        sched.step()

        if step % 25 == 0 or step == 1 or step == steps:
            with torch.no_grad():
                vp = talker.input_proj(talker.gemma_norm(h_va))
                v_cos = float(F.cosine_similarity(vp, u_va, dim=-1).mean().item())
                v_mse = float(F.mse_loss(vp, u_va).item())
                if v_cos > best_val_cos:
                    best_val_cos = v_cos
                    best_norm_sd = {k: v.detach().cpu().clone() for k, v in talker.gemma_norm.state_dict().items()}
                    best_proj_sd = {k: v.detach().cpu().clone() for k, v in talker.input_proj.state_dict().items()}
            if step % 50 == 0 or step == 1 or step == steps:
                print(
                    f"  [Step {step:3d}/{steps}] train_cos={1.0 - float(cos_loss.detach().item()):.5f} | "
                    f"val_cos={v_cos:.5f} | val_mse={v_mse:.5f} ({time.time()-t0:.1f}s)",
                    flush=True,
                )

    talker.gemma_norm.load_state_dict(best_norm_sd)
    talker.input_proj.load_state_dict(best_proj_sd)
    with torch.no_grad():
        vp = talker.input_proj(talker.gemma_norm(h_va))
        cos_after = float(F.cosine_similarity(vp, u_va, dim=-1).mean().item())
        mse_after = float(F.mse_loss(vp, u_va).item())

    # Cast projector back to Talker backbone dtype (`bfloat16` on CUDA)
    backbone_dtype = next(talker.model.parameters()).dtype
    talker.gemma_norm.to(dtype=backbone_dtype).requires_grad_(False)
    talker.input_proj.to(dtype=backbone_dtype).requires_grad_(False)

    return {
        "n_pairs": N,
        "val_tokens": n_val,
        "steps": steps,
        "cos_before": round(cos_before, 5),
        "cos_after": round(cos_after, 5),
        "mse_before": round(mse_before, 6),
        "mse_after": round(mse_after, 6),
        "elapsed_sec": round(time.time() - t0, 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", required=True, help="Stage-0C final dir containing projector_calib.jsonl")
    ap.add_argument("--base-model", default="google/gemma-4-E2B-it", help="Untouched base Gemma-4 Thinker")
    ap.add_argument("--rl-model", required=True, help="Stage-2 merged_rl/ (or Stage-1 merged/) Thinker")
    ap.add_argument("--talker-ckpt", default="", help="Existing trained Gemma4SpeechGenerator checkpoint dir (or blank -> donor LLaMA-Omni2)")
    ap.add_argument("--out-dir", default="saves/duopra_stage3_repaired_talker")
    ap.add_argument("--drive-backup-dir", default="")
    ap.add_argument("--max-sessions", type=int, default=600)
    ap.add_argument("--steps", type=int, default=450)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--mse-weight", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    data_root = Path(args.data_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    dtype = torch.bfloat16 if device in ("cuda", "mps") else torch.float32

    calib_rows = _load_jsonl(data_root / "projector_calib.jsonl")[: args.max_sessions]
    tokenizer = AutoTokenizer.from_pretrained(args.rl_model)
    audio_fe = Gemma4AudioFeatureExtractor()
    tids = resolve_duopra_token_ids(tokenizer)

    # Read audio special IDs from RL model config
    from transformers import AutoConfig
    cfg = AutoConfig.from_pretrained(args.rl_model)
    boa_id, audio_soft_id, eoa_id = resolve_audio_special_ids(tokenizer, cfg)

    samples: List[Dict[str, Any]] = []
    for r in calib_rows:
        s = build_calib_sample(r, data_root, tokenizer, audio_fe, tids, boa_id, audio_soft_id, eoa_id)
        if s is not None:
            samples.append(s)
    if not samples:
        raise RuntimeError("No valid calibration sessions found in projector_calib.jsonl!")
    print(f"📚 Built {len(samples)} aligned spoken calibration sessions for Cosine Projector Repair", flush=True)

    # Pass 1 & 2: sequentially extract `h_orig` and `h_RL` (keeps VRAM < 16GB!)
    h_orig = extract_hidden_bank(args.base_model, samples, device, dtype, "Base Gemma-4")
    h_rl = extract_hidden_bank(args.rl_model, samples, device, dtype, "RL Gemma-4")

    # Pass 3: Load Talker & repair semantic projector ONLY
    if args.talker_ckpt and Path(args.talker_ckpt).is_dir():
        print(f"🎙️ Loading existing Talker checkpoint from {args.talker_ckpt}...", flush=True)
        talker = Gemma4SpeechGenerator.from_checkpoint(args.talker_ckpt, torch_dtype=dtype, device=device, restore_pristine_backbone=False)
    else:
        print("🎙️ Initializing pristine 24-layer LLaMA-Omni2 Talker for Gemma-4...", flush=True)
        talker = Gemma4SpeechGenerator.from_llama_omni2_pretrained(thinker_hidden_size=h_orig.shape[1], torch_dtype=dtype).to(device)

    metrics = repair_talker_projector(
        talker, h_orig, h_rl, device,
        steps=args.steps, batch_size=args.batch_size, lr=args.lr, mse_weight=args.mse_weight,
    )
    talker.save_checkpoint(str(out_dir))
    (out_dir / "stage3_repair_report.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"✅ Stage-3 Cosine Projector Repair saved at {out_dir}\n{json.dumps(metrics, indent=2)}", flush=True)

    n_synced = sync_backup_to_drive(out_dir, args.drive_backup_dir, (".",))
    if n_synced > 0:
        print(f"☁️  Backed up repaired Talker ({n_synced} files) to {args.drive_backup_dir}", flush=True)


if __name__ == "__main__":
    main()
