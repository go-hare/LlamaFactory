#!/usr/bin/env python3
"""Stage 1: Duopra-on-Gemma-4-E2B Unit-Level (1.0s Clock + 1.48s Lookback) Protocol SFT.

Hardware-accelerated for RTX PRO 6000 (96GB Blackwell) / A100 80GB / A100 40GB:
  - TF32 Tensor Cores (`enable_gpu_fast_math`) + CUDA Fused AdamW (`fused=True`) + BF16 SDPA!
  - True GPU micro-batching (`--batch-size 4` on >=75GB GPUs, `--batch-size 1` on 40GB) with
    async multi-worker PyTorch `DataLoader` (`--num-workers 4`, `pin_memory=True`) so WAV I/O
    and mel feature extraction NEVER stall the GPU!
  - `--no-grad-ckpt` on >=75GB GPUs (eliminates ~33% backward activation recomputation overhead!).
  - Frozen USM Conformer executes under `torch.no_grad()` (`encode_lookback_audio_tokens`) slicing
    exact rightmost `25` tokens (`[-25:]`) from `1.48s` (`0.48s` left lookback + `1.00s` unit).
  - Trains LLM LoRA (`r=64`, strictly `language_model.layers.*`) + row-masked `embed_tokens[6:14]`
    ONLY (zero drift on the 262,136 vocab!) + 2.5x focal protocol weighting + `disable_adapter()`
    zero-extra-VRAM KL anchor (`--kl-beta 0.04`).
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

os.environ.setdefault("DISABLE_VERSION_CHECK", "1")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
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
    enable_gpu_fast_math,
    encode_duopra_text,
    forward_gemma4_lookback_selected_logits,
    resolve_audio_special_ids,
    resolve_duopra_token_ids,
    slice_lookback_windows,
    unwrap_gemma4_base,
)

IGNORE_INDEX = -100

STAGE1_PRESETS: Dict[str, Dict[str, Any]] = {
    "custom": {},
    "duplex_base": {
        "lora_r": 32,
        "lora_alpha": 64,
        "lr": 8e-5,
        "embed_lr": 4e-4,
        "epochs": 1.5,
        "eval_steps": 250,
        "save_steps": 500,
        "kl_beta": 0.05,
        "protocol_weight": 2.0,
        "kl_include_speak_first": False,
    },
    "pilot_tool": {
        "lora_r": 32,
        "lora_alpha": 64,
        "lr": 5e-5,
        "embed_lr": 1e-4,
        "max_steps": 180,
        "eval_steps": 60,
        "kl_beta": 0.08,
        "protocol_weight": 2.0,
        "kl_include_speak_first": True,
    },
    "full_tool": {
        "lora_r": 48,
        "lora_alpha": 96,
        "lr": 6e-5,
        "embed_lr": 1.5e-4,
        "epochs": 1.5,
        "kl_beta": 0.06,
        "protocol_weight": 2.0,
        "kl_include_speak_first": True,
    },
}


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _atomic_copy_fsync(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.tmp.{os.getpid()}")
    try:
        with src.open("rb") as f_in, tmp.open("wb") as f_out:
            while True:
                chunk = f_in.read(1024 * 1024)
                if not chunk:
                    break
                f_out.write(chunk)
            f_out.flush()
            os.fsync(f_out.fileno())
        os.replace(tmp, dst)
    except BaseException:
        with contextlib.suppress(OSError):
            if tmp.exists():
                tmp.unlink()
        raise


def sync_stage1_backup_to_drive(
    out_dir: Path,
    drive_backup_dir: str,
    subpaths: Sequence[str],
) -> int:
    if not str(drive_backup_dir or "").strip():
        return 0
    drv = Path(drive_backup_dir).resolve()
    out_resolved = Path(out_dir).resolve()
    if drv == out_resolved:
        return 0
    synced = 0
    for sub in subpaths:
        src = out_resolved / sub
        if src.is_file():
            _atomic_copy_fsync(src, drv / sub)
            synced += 1
        elif src.is_dir():
            for child in sorted(src.rglob("*")):
                if not child.is_file() or ".tmp." in child.name:
                    continue
                rel = child.relative_to(src)
                _atomic_copy_fsync(child, drv / sub / rel)
                synced += 1
    if hasattr(os, "sync"):
        os.sync()
    return synced


def verify_dataset_audio_files(
    rows: Sequence[Dict[str, Any]],
    data_root: Path,
    *,
    max_missing_ratio: float = 0.02,
) -> Tuple[int, int]:
    root = Path(data_root)
    present_count = 0
    missing_count = 0
    missing_samples: List[str] = []
    for row in rows:
        rel = str(row.get("session_wav") or "").strip()
        wav_path = (root / rel) if rel else None
        if wav_path is not None and wav_path.is_file():
            present_count += 1
        else:
            missing_count += 1
            if len(missing_samples) < 5:
                missing_samples.append(rel or "<empty>")
    allowed_missing = max(10, int(len(rows) * max_missing_ratio))
    if present_count == 0 or (missing_count > 0 and missing_count > allowed_missing):
        sample_str = ", ".join(missing_samples)
        raise FileNotFoundError(
            f"Incomplete dataset audio under {root}: "
            f"present={present_count}, missing={missing_count}/{len(rows)} "
            f"(allowed<={allowed_missing}); sample missing: [{sample_str}]"
        )
    return present_count, missing_count


def build_public_spoken_kl_mask(
    labels_1d: torch.Tensor,
    tids: DuopraTokenIds,
    *,
    include_speak_first: bool = False,
) -> torch.Tensor:
    """Build exact per-token KL anchor mask (`bool` tensor matching `labels_1d`).

    `True` ONLY on valid supervised (`labels != -100`) public spoken tokens:
      - `False` on all 8 control IDs (`tids.control_ids`),
      - `False` on ALL tokens inside `<unused6>...<unused7>` (including unclosed spans until `unit_end`/`turn_eos`),
      - `False` on the very first token right after `<unused3>` (`tids.speak`) when `not include_speak_first`
        (raw half-duplex Gemma-4 has never seen `<unused3>`), and `True` when `include_speak_first=True`.
    """
    if labels_1d.ndim != 1:
        raise ValueError(f"Expected 1D labels tensor, got shape {tuple(labels_1d.shape)}")
    vals = labels_1d.detach().cpu().tolist()
    controls = tids.control_ids
    reset_delegate_ids = {tids.unit_end, tids.turn_eos, tids.unit_start, tids.listen}

    mask_list: List[bool] = [False] * len(vals)
    inside_delegate = False
    prev_was_speak = False

    for idx, raw_tok in enumerate(vals):
        tok = int(raw_tok)
        if tok == IGNORE_INDEX or tok < 0:
            inside_delegate = False
            prev_was_speak = False
            continue
        if tok == tids.delegate_open:
            inside_delegate = True
            prev_was_speak = False
            continue
        if tok == tids.delegate_close:
            inside_delegate = False
            prev_was_speak = False
            continue
        if tok == tids.speak:
            inside_delegate = False
            prev_was_speak = True
            continue
        if tok in reset_delegate_ids:
            inside_delegate = False
            prev_was_speak = False
            continue
        if tok in controls:
            prev_was_speak = False
            continue

        first_after_speak = prev_was_speak
        prev_was_speak = False
        if inside_delegate:
            continue
        if first_after_speak and not include_speak_first:
            continue
        mask_list[idx] = True

    return torch.tensor(mask_list, dtype=torch.bool, device=labels_1d.device)


def encode_session_for_sft(
    sess: Dict[str, Any],
    data_root: Path,
    tokenizer,
    audio_fe: Gemma4AudioFeatureExtractor,
    tids: DuopraTokenIds,
    boa_id: int,
    audio_soft_id: int,
    eoa_id: int,
    max_seq_len: int = 2304,
    *,
    include_speak_first: bool = False,
) -> Optional[Dict[str, Any]]:
    """Build single-session tensors `(input_ids[L], labels[L], kl_mask[L], input_features[N,147,128], mask[N,147])`."""
    units = sess.get("units") or []
    if not units:
        return None
    wav_p = data_root / sess["session_wav"]
    if not wav_p.is_file():
        return None
    wav, _ = sf.read(str(wav_p), dtype="float32")
    windows = slice_lookback_windows(wav, len(units))

    enc = lambda s: encode_duopra_text(tokenizer, s, tids)
    bos = [int(tokenizer.bos_token_id)] if tokenizer.bos_token_id is not None else []
    input_ids: List[int] = bos + enc(sess["system_prompt"]) + enc("<|turn>model\n")
    labels: List[int] = [IGNORE_INDEX] * len(input_ids)
    mode_positions: List[Tuple[int, int]] = []

    used_units = 0
    for u in units:
        obs_ids = enc(u["obs"]) if u.get("obs") else []
        u_in = [tids.unit_start] + obs_ids + [boa_id] + [audio_soft_id] * UNIT_AUDIO_TOKENS + [eoa_id]
        u_out = enc(u["target"])
        if not u_out:
            continue
        if len(input_ids) + len(u_in) + len(u_out) > max_seq_len:
            break
        input_ids.extend(u_in)
        labels.extend([IGNORE_INDEX] * len(u_in))
        mode_positions.append((len(input_ids), u_out[0]))
        input_ids.extend(u_out)
        labels.extend(u_out)
        used_units += 1

    if used_units == 0:
        return None

    labels_t = torch.tensor(labels, dtype=torch.long)
    kl_mask_t = build_public_spoken_kl_mask(labels_t, tids, include_speak_first=include_speak_first)
    f_out = audio_fe(windows[:used_units], sampling_rate=SR_16K, return_tensors="pt")
    return {
        "input_ids": torch.tensor(input_ids, dtype=torch.long),
        "labels": labels_t,
        "kl_mask": kl_mask_t,
        "input_features": f_out["input_features"],
        "input_features_mask": f_out["input_features_mask"],
        "mode_positions": mode_positions,
        "used_units": used_units,
    }


class DuopraSFTDataset(Dataset):
    def __init__(
        self,
        rows: List[Dict[str, Any]],
        data_root: Path,
        tokenizer_name_or_path: str,
        tids: DuopraTokenIds,
        boa_id: int,
        audio_soft_id: int,
        eoa_id: int,
        max_seq_len: int,
        *,
        include_speak_first: bool = False,
    ) -> None:
        self.rows = rows
        self.data_root = data_root
        self.tok_path = tokenizer_name_or_path
        self.tids = tids
        self.boa_id = boa_id
        self.audio_soft_id = audio_soft_id
        self.eoa_id = eoa_id
        self.max_seq_len = max_seq_len
        self.include_speak_first = include_speak_first
        self._tok = None
        self._fe = None

    def _ensure_worker_init(self) -> None:
        if self._tok is None:
            self._tok = AutoTokenizer.from_pretrained(self.tok_path)
            self._fe = Gemma4AudioFeatureExtractor()

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> Optional[Dict[str, Any]]:
        self._ensure_worker_init()
        return encode_session_for_sft(
            self.rows[idx], self.data_root, self._tok, self._fe,
            self.tids, self.boa_id, self.audio_soft_id, self.eoa_id,
            max_seq_len=self.max_seq_len,
            include_speak_first=self.include_speak_first,
        )


def collate_sft_batch(
    items: List[Optional[Dict[str, Any]]],
    pad_id: int,
    *,
    tids: Optional[DuopraTokenIds] = None,
    include_speak_first: bool = False,
) -> Optional[Dict[str, Any]]:
    """Right-pad `[B, L_max]` sequences and concatenate `[sum_units, 147, 128]` audio in exact row order."""
    valid = [x for x in items if x is not None]
    if not valid:
        return None
    B = len(valid)
    max_len = max(int(x["input_ids"].shape[0]) for x in valid)
    input_ids = torch.full((B, max_len), pad_id, dtype=torch.long)
    labels = torch.full((B, max_len), IGNORE_INDEX, dtype=torch.long)
    kl_mask = torch.zeros((B, max_len), dtype=torch.bool)
    attention_mask = torch.zeros((B, max_len), dtype=torch.long)

    for i, x in enumerate(valid):
        L = int(x["input_ids"].shape[0])
        input_ids[i, :L] = x["input_ids"]
        labels[i, :L] = x["labels"]
        if "kl_mask" in x:
            kl_mask[i, :L] = x["kl_mask"].to(dtype=torch.bool)
        elif tids is not None:
            kl_mask[i, :L] = build_public_spoken_kl_mask(
                x["labels"], tids, include_speak_first=include_speak_first
            )
        attention_mask[i, :L] = 1

    feats = torch.cat([x["input_features"] for x in valid], dim=0)
    fmask = torch.cat([x["input_features_mask"] for x in valid], dim=0)
    return {
        "input_ids": input_ids,
        "labels": labels,
        "kl_mask": kl_mask,
        "attention_mask": attention_mask,
        "input_features": feats,
        "input_features_mask": fmask,
        "mode_positions": [x["mode_positions"] for x in valid],
    }


def compute_selected_sft_loss(
    flat_logits: torch.Tensor,
    flat_labels: torch.Tensor,
    tids: DuopraTokenIds,
    ref_flat_logits: Optional[torch.Tensor],
    kl_beta: float,
    protocol_weight: float = 2.5,
    flat_kl_mask: Optional[torch.Tensor] = None,
    *,
    include_speak_first: bool = False,
) -> Tuple[torch.Tensor, float, float]:
    """Focal protocol CE loss + public-spoken KL anchor operating ONLY on valid `[M, V]` logits."""
    if flat_labels.numel() == 0:
        return flat_logits.sum() * 0.0, 0.0, 0.0

    per_tok_ce = F.cross_entropy(flat_logits.float(), flat_labels, reduction="none")

    ctrl_ids = sorted(tids.control_ids)
    ctrl_t = torch.tensor(ctrl_ids, device=flat_labels.device, dtype=flat_labels.dtype)
    is_ctrl = torch.isin(flat_labels, ctrl_t)
    weights = torch.where(is_ctrl, torch.full_like(per_tok_ce, protocol_weight), torch.ones_like(per_tok_ce))
    ce_loss = (per_tok_ce * weights).sum() / weights.sum().clamp_min(1.0)

    kl_val = 0.0
    total_loss = ce_loss
    if ref_flat_logits is not None and kl_beta > 0.0:
        if flat_kl_mask is not None:
            kl_m = flat_kl_mask.to(device=flat_labels.device, dtype=torch.bool)
        else:
            kl_m = build_public_spoken_kl_mask(flat_labels, tids, include_speak_first=include_speak_first)
        if bool(kl_m.any()):
            cur_lp = F.log_softmax(flat_logits[kl_m].float(), dim=-1)
            ref_lp = F.log_softmax(ref_flat_logits[kl_m].float(), dim=-1)
            kl = F.kl_div(cur_lp, ref_lp, reduction="batchmean", log_target=True).clamp(min=0.0, max=10.0)
            total_loss = ce_loss + kl_beta * kl
            kl_val = float(kl.detach().item())

    return total_loss, float(ce_loss.detach().item()), kl_val


def install_protocol_row_mask_hook(model, control_ids: List[int]) -> torch.nn.Parameter:
    """Unfreeze ONLY `embed_tokens.weight[6:14]` via gradient row mask (0 drift on 262,136 vocab!)."""
    g4_base = unwrap_gemma4_base(model)
    emb_w = g4_base.get_input_embeddings().weight
    emb_w.requires_grad_(True)
    row_mask = torch.zeros((emb_w.shape[0], 1), dtype=emb_w.dtype, device=emb_w.device)
    for rid in control_ids:
        row_mask[rid, 0] = 1.0

    def _hook(grad: torch.Tensor) -> torch.Tensor:
        return grad * row_mask.to(device=grad.device, dtype=grad.dtype)

    emb_w.register_hook(_hook)
    return emb_w


def save_stage1_adapter(model, tokenizer, emb_w: torch.nn.Parameter, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out_dir))
    tokenizer.save_pretrained(str(out_dir))
    rows = emb_w.detach().cpu()[6:14].clone()
    torch.save({"start_id": 6, "end_id": 14, "rows": rows}, out_dir / "protocol_embed_rows.pt")


def export_merged_bf16(model, tokenizer, emb_w: torch.nn.Parameter, merged_dir: Path) -> None:
    print(f"📦 Merging Stage-1 LoRA + protocol embed rows[6:14] -> {merged_dir}...", flush=True)
    saved_rows = emb_w.detach().cpu()[6:14].clone()
    merged = model.merge_and_unload()
    with torch.no_grad():
        g4_base = unwrap_gemma4_base(merged)
        w = g4_base.get_input_embeddings().weight
        w[6:14].copy_(saved_rows.to(device=w.device, dtype=w.dtype))
        if hasattr(merged, "lm_head") and merged.lm_head.weight.data_ptr() != w.data_ptr():
            merged.lm_head.weight[6:14].copy_(
                saved_rows.to(device=merged.lm_head.weight.device, dtype=merged.lm_head.weight.dtype)
            )
    merged_dir.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(str(merged_dir), safe_serialization=True)
    tokenizer.save_pretrained(str(merged_dir))
    print(f"✅ Merged BF16 Thinker saved at {merged_dir}", flush=True)


def merge_adapter_to_bf16(base_model: str, adapter_dir: Path, merged_dir: Path) -> None:
    adapter_path = Path(adapter_dir)
    embed_rows_path = adapter_path / "protocol_embed_rows.pt"
    if not embed_rows_path.is_file():
        raise FileNotFoundError(f"Missing protocol_embed_rows.pt in adapter dir: {adapter_path}")

    from peft import PeftModel

    try:
        tokenizer = AutoTokenizer.from_pretrained(str(adapter_path))
    except Exception:
        tokenizer = AutoTokenizer.from_pretrained(base_model)

    print(f"♻️  Merging adapter {adapter_path} + {base_model} on CPU (BF16) -> {merged_dir}...", flush=True)
    best_rows = torch.load(embed_rows_path, map_location="cpu")["rows"]
    base_fresh = Gemma4ForConditionalGeneration.from_pretrained(base_model, dtype=torch.bfloat16)
    best_peft = PeftModel.from_pretrained(base_fresh, str(adapter_path))
    with torch.no_grad():
        emb_w_fresh = unwrap_gemma4_base(best_peft).get_input_embeddings().weight
        emb_w_fresh[6:14].copy_(best_rows.to(device=emb_w_fresh.device, dtype=emb_w_fresh.dtype))
    export_merged_bf16(best_peft, tokenizer, emb_w_fresh, Path(merged_dir))
    del best_peft, base_fresh
    gc.collect()


@contextlib.contextmanager
def reference_forward_context(
    model,
    emb_w: Optional[torch.nn.Parameter] = None,
    orig_ctrl_rows: Optional[torch.Tensor] = None,
) -> Iterator[None]:
    """Disable LoRA adapter and temporarily swap `embed_tokens[6:14]` back to `orig_ctrl_rows`."""
    saved_ctrl: Optional[torch.Tensor] = None
    with torch.no_grad():
        if emb_w is not None and orig_ctrl_rows is not None:
            saved_ctrl = emb_w.data[6:14].clone()
            emb_w.data[6:14].copy_(orig_ctrl_rows.to(device=emb_w.device, dtype=emb_w.dtype))
        try:
            if hasattr(model, "disable_adapter"):
                with model.disable_adapter():
                    yield
            else:
                yield
        finally:
            if emb_w is not None and saved_ctrl is not None:
                emb_w.data[6:14].copy_(saved_ctrl)


@torch.no_grad()
def evaluate_valid_id(
    model,
    valid_loader: DataLoader,
    tids: DuopraTokenIds,
    device: str,
    max_batches: int = 64,
    *,
    emb_w: Optional[torch.nn.Parameter] = None,
    orig_ctrl_rows: Optional[torch.Tensor] = None,
    protocol_weight: float = 2.5,
    include_speak_first: bool = False,
) -> Dict[str, float]:
    model.eval()
    losses: List[float] = []
    kl_losses: List[float] = []
    listen_ok = listen_tot = 0
    speak_ok = speak_tot = 0
    del_ok = del_tot = 0

    for bi, batch in enumerate(valid_loader):
        if bi >= max_batches:
            break
        if batch is None:
            continue
        ids = batch["input_ids"].to(device, non_blocking=True)
        lbl = batch["labels"].to(device, non_blocking=True)
        amask = batch["attention_mask"].to(device, non_blocking=True)
        feats = batch["input_features"].to(device, non_blocking=True)
        fmask = batch["input_features_mask"].to(device, non_blocking=True)

        shift_lbl = lbl[:, 1:]
        valid_mask = shift_lbl != IGNORE_INDEX
        if not bool(valid_mask.any()):
            continue

        ref_flat_logits = None
        if hasattr(model, "disable_adapter"):
            with reference_forward_context(model, emb_w, orig_ctrl_rows):
                ref_flat_logits = forward_gemma4_lookback_selected_logits(
                    model, ids, valid_mask, feats, fmask, attention_mask=amask
                ).detach()

        flat_logits = forward_gemma4_lookback_selected_logits(
            model, ids, valid_mask, feats, fmask, attention_mask=amask
        )
        flat_lbl = shift_lbl[valid_mask]
        flat_kl_mask = None
        if "kl_mask" in batch:
            flat_kl_mask = batch["kl_mask"].to(device, non_blocking=True)[:, 1:][valid_mask]
        _, ce_v, kl_v = compute_selected_sft_loss(
            flat_logits,
            flat_lbl,
            tids,
            ref_flat_logits,
            1.0 if ref_flat_logits is not None else 0.0,
            protocol_weight=protocol_weight,
            flat_kl_mask=flat_kl_mask,
            include_speak_first=include_speak_first,
        )
        losses.append(ce_v)
        kl_losses.append(kl_v)

        flat_preds = flat_logits.argmax(dim=-1).cpu()
        flat_lbl_cpu = flat_lbl.cpu()
        vm_cpu = valid_mask.cpu()
        idx_map = torch.full_like(vm_cpu, -1, dtype=torch.long)
        idx_map[vm_cpu] = torch.arange(len(flat_preds), dtype=torch.long)
        for row_i, m_list in enumerate(batch["mode_positions"]):
            for pos, true_m in m_list:
                if pos - 1 < idx_map.shape[1]:
                    fi = int(idx_map[row_i, pos - 1].item())
                    if fi >= 0:
                        pm = int(flat_preds[fi].item())
                        if true_m == tids.listen:
                            listen_tot += 1
                            listen_ok += int(pm == tids.listen)
                        elif true_m == tids.speak:
                            speak_tot += 1
                            speak_ok += int(pm == tids.speak)
        d_mask = (flat_lbl_cpu == tids.delegate_open) | (flat_lbl_cpu == tids.delegate_close)
        if bool(d_mask.any()):
            del_tot += int(d_mask.sum().item())
            del_ok += int((flat_preds[d_mask] == flat_lbl_cpu[d_mask]).sum().item())

    model.train()
    tot_m = listen_tot + speak_tot
    return {
        "val_ce": round(float(np.mean(losses)) if losses else 9.9, 4),
        "val_kl": round(float(np.mean(kl_losses)) if kl_losses else 0.0, 4),
        "mode_acc": round((listen_ok + speak_ok) / max(1, tot_m), 4),
        "listen_acc": round(listen_ok / max(1, listen_tot), 4),
        "speak_acc": round(speak_ok / max(1, speak_tot), 4),
        "delegate_tag_acc": round(del_ok / max(1, del_tot), 4),
    }


def resolve_sft_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--preset", choices=list(STAGE1_PRESETS.keys()), default="custom")
    pre_args, _ = pre.parse_known_args(argv)

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--preset",
        choices=list(STAGE1_PRESETS.keys()),
        default="custom",
        help="Low-drift hyperparameter preset (overridden by explicit CLI flags)",
    )
    ap.add_argument("--data-dir", default="")
    ap.add_argument("--base-model", default="google/gemma-4-E2B-it")
    ap.add_argument("--out-dir", default="saves/duopra_stage1_sft")
    ap.add_argument("--drive-backup-dir", default="")
    ap.add_argument(
        "--merge-adapter-dir",
        default="",
        help="Merge saved LoRA adapter + protocol_embed_rows.pt on CPU to <out-dir>/merged without training",
    )
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=1, help="GPU micro-batch size (4 on 96GB PRO 6000 / 80GB A100!)")
    ap.add_argument("--grad-accum", type=int, default=16)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--no-grad-ckpt", action="store_true", help="Disable grad checkpointing on >=75GB GPUs (+33% faster!)")
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--embed-lr", type=float, default=6e-4)
    ap.add_argument("--lora-r", type=int, default=64)
    ap.add_argument("--lora-alpha", type=int, default=128)
    ap.add_argument("--kl-beta", type=float, default=0.04)
    ap.add_argument("--protocol-weight", type=float, default=2.5)
    ap.add_argument(
        "--kl-include-speak-first",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Include token immediately after <unused3> in KL mask (False for raw Gemma-4, True on Duplex-Base)",
    )
    ap.add_argument("--max-seq-len", type=int, default=2304)
    ap.add_argument("--eval-steps", type=int, default=100)
    ap.add_argument("--save-steps", type=int, default=200)
    ap.add_argument("--optim", choices=["auto", "adamw_8bit", "adamw"], default="auto")
    ap.add_argument("--skip-merge", action="store_true")
    ap.add_argument("--seed", type=int, default=42)

    preset_defaults = STAGE1_PRESETS.get(pre_args.preset, {})
    if preset_defaults:
        ap.set_defaults(**preset_defaults)
    args = ap.parse_args(argv)
    if not str(args.merge_adapter_dir).strip() and not str(args.data_dir).strip():
        ap.error("--data-dir is required unless --merge-adapter-dir is set")
    return args


def main() -> None:
    args = resolve_sft_args()

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    if str(args.merge_adapter_dir).strip():
        merge_adapter_to_bf16(
            args.base_model,
            Path(args.merge_adapter_dir).resolve(),
            out_dir / "merged",
        )
        return

    enable_gpu_fast_math()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    data_root = Path(args.data_dir).resolve()

    train_rows = _load_jsonl(data_root / "train.jsonl")
    valid_rows = _load_jsonl(data_root / "valid_id.jsonl")
    present_wavs, missing_wavs = verify_dataset_audio_files(train_rows + valid_rows, data_root)
    print(
        f"📚 Stage-1 Protocol SFT [preset={args.preset}]: train={len(train_rows)} | valid_id={len(valid_rows)} | "
        f"wavs={present_wavs}/{len(train_rows) + len(valid_rows)} (missing={missing_wavs}) | "
        f"bs={args.batch_size} × accum={args.grad_accum} (eff_bs={args.batch_size * args.grad_accum}) | "
        f"lr={args.lr:.2e} embed_lr={args.embed_lr:.2e} r={args.lora_r}/{args.lora_alpha} "
        f"kl_beta={args.kl_beta} spk_first_kl={args.kl_include_speak_first} | "
        f"grad_ckpt={not args.no_grad_ckpt} | workers={args.num_workers}",
        flush=True,
    )

    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    dtype = torch.bfloat16 if device in ("cuda", "mps") else torch.float32

    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    tids = resolve_duopra_token_ids(tokenizer)
    assert encode_duopra_text(tokenizer, "<unused2><unused1>", tids) == [tids.listen, tids.unit_end], (
        "Atomic protocol token encoding check failed!"
    )
    print(f"🔑 Atomic Duopra token IDs verified: {tids}", flush=True)

    print(f"🚀 Loading {args.base_model} ({dtype}) on {device}...", flush=True)
    model = Gemma4ForConditionalGeneration.from_pretrained(args.base_model, dtype=dtype).to(device)
    boa_id, audio_soft_id, eoa_id = resolve_audio_special_ids(tokenizer, model.config)
    pad_id = int(unwrap_gemma4_base(model).config.get_text_config().pad_token_id)

    g4_base = unwrap_gemma4_base(model)
    if getattr(g4_base, "audio_tower", None) is not None:
        g4_base.audio_tower.requires_grad_(False)
    if getattr(g4_base, "embed_audio", None) is not None:
        g4_base.embed_audio.requires_grad_(False)

    model.config.use_cache = False
    if not args.no_grad_ckpt:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    from peft import LoraConfig, get_peft_model

    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.05,
        bias="none",
        target_modules=r".*language_model\.layers\.\d+\.(self_attn\.(q|k|v|o)_proj|mlp\.(gate|up|down)_proj)$",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_cfg)
    emb_w = install_protocol_row_mask_hook(model, list(range(6, 14)))
    orig_ctrl_rows = emb_w.detach()[6:14].clone()

    lora_params = [p for p in model.parameters() if p.requires_grad and p is not emb_w]
    param_groups = [
        {"params": lora_params, "lr": args.lr, "weight_decay": 0.01},
        {"params": [emb_w], "lr": args.embed_lr, "weight_decay": 0.0},
    ]

    opt_label = "AdamW"
    if args.optim in ("auto", "adamw_8bit") and device == "cuda":
        try:
            import bitsandbytes as bnb
            optimizer = bnb.optim.AdamW8bit(param_groups, betas=(0.9, 0.95))
            opt_label = "AdamW8bit"
        except Exception:
            if args.optim == "adamw_8bit":
                raise
            optimizer = torch.optim.AdamW(param_groups, betas=(0.9, 0.95), fused=(device == "cuda"))
            opt_label = "AdamW(fused)" if device == "cuda" else "AdamW"
    else:
        try:
            optimizer = torch.optim.AdamW(param_groups, betas=(0.9, 0.95), fused=(device == "cuda"))
            opt_label = "AdamW(fused)" if device == "cuda" else "AdamW"
        except Exception:
            optimizer = torch.optim.AdamW(param_groups, betas=(0.9, 0.95))

    n_train_trainable = sum(p.numel() for p in lora_params) + 8 * emb_w.shape[1]
    print(f"🔧 Trainable params: {n_train_trainable/1e6:.2f}M (LoRA r={args.lora_r} + 8 embed rows) | optim={opt_label}", flush=True)

    train_ds = DuopraSFTDataset(
        train_rows,
        data_root,
        args.base_model,
        tids,
        boa_id,
        audio_soft_id,
        eoa_id,
        args.max_seq_len,
        include_speak_first=args.kl_include_speak_first,
    )
    valid_ds = DuopraSFTDataset(
        valid_rows,
        data_root,
        args.base_model,
        tids,
        boa_id,
        audio_soft_id,
        eoa_id,
        args.max_seq_len,
        include_speak_first=args.kl_include_speak_first,
    )
    collate_fn = lambda items: collate_sft_batch(
        items,
        pad_id=pad_id,
        tids=tids,
        include_speak_first=args.kl_include_speak_first,
    )

    nw = max(0, int(args.num_workers))
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=nw,
        pin_memory=(device == "cuda"),
        collate_fn=collate_fn,
        persistent_workers=(nw > 0),
        prefetch_factor=2 if nw > 0 else None,
    )
    valid_loader = DataLoader(
        valid_ds,
        batch_size=max(1, args.batch_size),
        shuffle=False,
        num_workers=min(2, nw),
        pin_memory=(device == "cuda"),
        collate_fn=collate_fn,
    )

    eff_bs = args.batch_size * args.grad_accum
    steps_per_epoch = max(1, len(train_rows) // max(1, eff_bs))
    total_steps = args.max_steps if args.max_steps > 0 else max(1, int(math.ceil(steps_per_epoch * args.epochs)))
    warmup_steps = max(10, int(0.05 * total_steps))

    def _lr_mult(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_mult)

    best_val_ce = 1e9
    global_step = 0
    micro_step = 0
    ce_buf: List[float] = []
    kl_buf: List[float] = []
    t0 = time.time()
    step_t0 = time.time()
    history: List[Dict[str, Any]] = []

    model.train()
    optimizer.zero_grad(set_to_none=True)

    epoch_idx = 0
    while global_step < total_steps:
        epoch_idx += 1
        for batch in train_loader:
            if global_step >= total_steps:
                break
            if batch is None:
                continue

            ids = batch["input_ids"].to(device, non_blocking=True)
            lbl = batch["labels"].to(device, non_blocking=True)
            amask = batch["attention_mask"].to(device, non_blocking=True)
            feats = batch["input_features"].to(device, non_blocking=True)
            fmask = batch["input_features_mask"].to(device, non_blocking=True)

            shift_lbl = lbl[:, 1:]
            valid_mask = shift_lbl != IGNORE_INDEX
            if not bool(valid_mask.any()):
                continue
            flat_lbl = shift_lbl[valid_mask]
            flat_kl_mask = batch["kl_mask"].to(device, non_blocking=True)[:, 1:][valid_mask]

            ref_flat_logits = None
            if args.kl_beta > 0.0:
                with reference_forward_context(model, emb_w, orig_ctrl_rows):
                    ref_flat_logits = forward_gemma4_lookback_selected_logits(
                        model, ids, valid_mask, feats, fmask, attention_mask=amask
                    ).detach()

            cur_flat_logits = forward_gemma4_lookback_selected_logits(
                model, ids, valid_mask, feats, fmask, attention_mask=amask
            )
            loss, ce_v, kl_v = compute_selected_sft_loss(
                cur_flat_logits,
                flat_lbl,
                tids,
                ref_flat_logits,
                args.kl_beta,
                args.protocol_weight,
                flat_kl_mask=flat_kl_mask,
                include_speak_first=args.kl_include_speak_first,
            )
            (loss / float(args.grad_accum)).backward()

            ce_buf.append(ce_v)
            kl_buf.append(kl_v)
            micro_step += 1

            if micro_step % args.grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

                if global_step % 10 == 0 or global_step == 1:
                    peak_gb = (torch.cuda.max_memory_allocated() / (1024**3)) if device == "cuda" else 0.0
                    elapsed = time.time() - t0
                    dt_s = max(0.01, time.time() - step_t0)
                    sps = (10 if global_step > 1 else 1) * eff_bs / dt_s
                    eta_m = (total_steps - global_step) * (dt_s / (10 if global_step > 1 else 1)) / 60.0
                    step_t0 = time.time()
                    cur_lr = scheduler.get_last_lr()[0]
                    print(
                        f"  [Step {global_step:4d}/{total_steps}] ep={epoch_idx} "
                        f"ce={np.mean(ce_buf):.4f} kl={np.mean(kl_buf):.4f} "
                        f"lr={cur_lr:.2e} {sps:.1f} sess/s vram={peak_gb:.1f}GB "
                        f"({elapsed/60:.1f}m | ETA {eta_m:.1f}m)",
                        flush=True,
                    )
                    ce_buf.clear()
                    kl_buf.clear()

                if global_step % args.eval_steps == 0 or global_step == total_steps:
                    metrics = evaluate_valid_id(
                        model,
                        valid_loader,
                        tids,
                        device,
                        emb_w=emb_w,
                        orig_ctrl_rows=orig_ctrl_rows,
                        protocol_weight=args.protocol_weight,
                        include_speak_first=args.kl_include_speak_first,
                    )
                    metrics["step"] = global_step
                    history.append(metrics)
                    (out_dir / "stage1_history.json").write_text(
                        json.dumps(history, indent=2), encoding="utf-8"
                    )
                    print(f"📊 Eval @ step {global_step}: {json.dumps(metrics)}", flush=True)
                    if metrics["val_ce"] < best_val_ce:
                        best_val_ce = metrics["val_ce"]
                        save_stage1_adapter(model, tokenizer, emb_w, out_dir / "best_adapter")
                        print(f"   🏆 New best adapter saved (val_ce={best_val_ce:.4f})", flush=True)
                        n_synced = sync_stage1_backup_to_drive(
                            out_dir,
                            args.drive_backup_dir,
                            ("best_adapter", "stage1_history.json"),
                        )
                        if n_synced > 0:
                            print(
                                f"   ☁️  Synced best_adapter + stage1_history.json ({n_synced} files) -> {args.drive_backup_dir}",
                                flush=True,
                            )
                    else:
                        sync_stage1_backup_to_drive(
                            out_dir,
                            args.drive_backup_dir,
                            ("stage1_history.json",),
                        )

                if global_step % args.save_steps == 0:
                    save_stage1_adapter(model, tokenizer, emb_w, out_dir / f"ckpt_step_{global_step}")

    save_stage1_adapter(model, tokenizer, emb_w, out_dir / "final_adapter")
    (out_dir / "stage1_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")

    n_final_synced = sync_stage1_backup_to_drive(
        out_dir,
        args.drive_backup_dir,
        ("best_adapter", "final_adapter", "stage1_history.json"),
    )
    if n_final_synced > 0:
        print(
            f"☁️  Backed up Stage-1 adapters + metrics ({n_final_synced} files) to {args.drive_backup_dir}",
            flush=True,
        )

    if not args.skip_merge:
        best_p = out_dir / "best_adapter"
        if (best_p / "protocol_embed_rows.pt").is_file():
            del optimizer, scheduler, lora_params, param_groups, emb_w, orig_ctrl_rows, model
            gc.collect()
            if device == "cuda":
                torch.cuda.empty_cache()

            print(f"♻️  Reloading best_adapter ({best_val_ce:.4f}) on CPU for zero-VRAM BF16 merge...", flush=True)
            merge_adapter_to_bf16(args.base_model, best_p, out_dir / "merged")
        else:
            model = model.to("cpu")
            emb_w_cpu = unwrap_gemma4_base(model).get_input_embeddings().weight
            if device == "cuda":
                torch.cuda.empty_cache()
            export_merged_bf16(model, tokenizer, emb_w_cpu, out_dir / "merged")

    print(f"✅ Stage-1 Protocol SFT Complete! Best val_ce={best_val_ce:.4f}", flush=True)


if __name__ == "__main__":
    main()
