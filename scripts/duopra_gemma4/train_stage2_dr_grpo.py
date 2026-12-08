#!/usr/bin/env python3
"""Stage 2: Interactive 1.0s-Clock Full-Duplex Dr. GRPO on Gemma-4-E2B (A100 40GB & 80GB).

Faithfully implements Duopra Sec. 3.3 + Dr. GRPO (`arXiv:2503.20783`):
  - Starts from Stage-1 `merged/` BF16 Thinker + fresh LoRA (`r=32`) so `model.disable_adapter()`
    yields exact Stage-1 SFT reference log-probs (`--kl-beta 0.02`, ZERO second model in VRAM!).
  - Runs true interactive 1.0s-unit rollouts against `DuopraSandboxSession` over `sandbox_rl.jsonl`:
      * At every 1.0s unit `t`, injects causally ready `<backend>...</backend>` schemas/results/errors,
        feeds exact `1.48s` left-lookback audio (`25` USM soft tokens), and autoregressively samples
        Gemma-4's unit output `y_t` until `<unused1>` (`</unit>`).
      * Parses `<unused6>...</unused7>` actions, runs strict schema/visibility/auth validation in the
        sandbox, bumps `generation += 1` on `barge_unit_idx`, and delivers feedback at `t+1`.
  - Computes **exact Dr. GRPO unbiased group advantage** over `G=8` rollouts (micro-batched cleanly on
    A100 40GB as `2 × 4` or `1 × 8` on 80GB — mathematically 100% identical!):
      `A_i = r_i - mean(r_1..r_G)`  (NO std division -> eliminates difficulty bias!)
      with **constant length denominator** (`max_resp_tokens` -> eliminates length bias!).
  - Periodically evaluates blind OOD Pass@1 & Barge-In Stop Rate on **`valid_ood.jsonl` (8 unseen tools!)**,
    saves best RL adapter, and merges final BF16 Thinker to `merged_rl/` for Stage 3 Projector Repair!
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

os.environ.setdefault("DISABLE_VERSION_CHECK", "1")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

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
    DISCOVERY_TOOL_NAME,
    DUOPRA_TOKENS,
    SR_16K,
    TRAIN_SPLITS,
    UNIT_AUDIO_TOKENS,
    VALID_SPLITS,
    DuopraCatalog,
    DuopraSandboxSession,
    DuopraTokenIds,
    ToolValidationError,
    default_registry_path,
    enable_gpu_fast_math,
    encode_duopra_text,
    encode_lookback_audio_tokens,
    extract_delegate_actions,
    forward_gemma4_lookback,
    forward_gemma4_lookback_selected_logits,
    resolve_audio_special_ids,
    resolve_duopra_token_ids,
    slice_lookback_windows,
    sync_backup_to_drive,
    unwrap_gemma4_base,
)

IGNORE_INDEX = -100
_MARKDOWN_BAD_RE = re.compile(r"(\*\*|__|```|<\|channel>|\{\s*\"op\")")
_BACKCHANNEL_LOOP_RE = re.compile(r"^(对啊对|对啊|嗯嗯|好好|是啊|行行|好嘞|对对|对|嗯|是|好|哦|行)+[。！？!?]?$")
_PARROT_PUNCT_RE = re.compile(r"[\s，。！？?!、；：,.·—…\"'“”‘’（）()]+")


def has_short_phrase_repetition_loop(spoken_nonempty: Sequence[str]) -> bool:
    if len(spoken_nonempty) < 2:
        return False
    norms: List[str] = [_PARROT_PUNCT_RE.sub("", str(s or "").strip()) for s in spoken_nonempty]
    for k in range(len(spoken_nonempty) - 1):
        if _BACKCHANNEL_LOOP_RE.match(spoken_nonempty[k]) and _BACKCHANNEL_LOOP_RE.match(spoken_nonempty[k + 1]):
            return True
        if 1 <= len(norms[k]) <= 6 and norms[k] == norms[k + 1]:
            return True
    short_counts: Dict[str, int] = {}
    for nm in norms:
        if 1 <= len(nm) <= 6:
            short_counts[nm] = short_counts.get(nm, 0) + 1
            if short_counts[nm] >= 3:
                return True
    return False


def is_user_question_parrot(spoken_text: str, user_texts: Sequence[str]) -> bool:
    sp_norm = _PARROT_PUNCT_RE.sub("", str(spoken_text or ""))
    if len(sp_norm) < 8:
        return False
    sp_bg = {sp_norm[i : i + 2] for i in range(len(sp_norm) - 1)}
    if not sp_bg:
        return False
    for u_raw in user_texts:
        u_norm = _PARROT_PUNCT_RE.sub("", str(u_raw or ""))
        if len(u_norm) < 8:
            continue
        u_bg = {u_norm[i : i + 2] for i in range(len(u_norm) - 1)}
        if not u_bg:
            continue
        overlap = len(sp_bg & u_bg) / float(len(sp_bg))
        novel = len(sp_bg - u_bg)
        if overlap >= 0.76 and novel <= 6 and len(sp_norm) <= int(len(u_norm) * 1.25):
            return True
    return False


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _args_match(pred: Dict[str, Any], gold: Dict[str, Any]) -> float:
    if not gold:
        return 1.0
    hits = 0.0
    for k, gv in gold.items():
        if k not in pred:
            continue
        pv = pred[k]
        if pv == gv:
            hits += 1.0
        elif str(pv).strip().lower() == str(gv).strip().lower():
            hits += 0.95
        elif k == "task" and isinstance(pv, str) and isinstance(gv, str) and len(pv.strip()) >= 6:
            ps = {pv[i : i + 2] for i in range(max(1, len(pv) - 1))}
            gs = {gv[i : i + 2] for i in range(max(1, len(gv) - 1))}
            ov = len(ps & gs) / max(1, min(len(ps), len(gs)))
            hits += min(1.0, ov * 1.4)
    return hits / float(len(gold))


def compute_episode_reward(
    episode: Dict[str, Any],
    rollout: Dict[str, Any],
) -> Tuple[float, Dict[str, Any]]:
    """Multi-axis deterministic full-duplex agency reward in [-1.5, +2.0]."""
    kind = str(episode.get("kind") or "")
    expected_calls = episode.get("expected_calls") or []
    abandoned = str(episode.get("abandoned_value") or "").strip()
    revised = str(episode.get("revised_value") or "").strip()
    hesitation_units = set(episode.get("hesitation_units") or [])
    barge_unit = episode.get("barge_unit_idx")
    gold_units = episode.get("units") or []

    accepted = rollout["accepted_calls"]
    rejected = rollout["rejected_calls"]
    unit_modes = rollout["unit_modes"]
    private_errors = rollout["private_errors"]
    public_texts = rollout["public_texts"]

    r = 0.0
    diag: Dict[str, Any] = {
        "tool_pass": False,
        "tool_schema_pass": False,
        "barge_stopped": None,
        "cut_in": False,
        "private_violation": len(private_errors) > 0,
        "false_call": False,
        "false_speak_on_idle": False,
        "missed_speak": False,
        "timely_speak": False,
        "speak_delay_units": None,
        "degenerate_speech": False,
        "user_parrot": False,
    }

    if private_errors:
        r -= 1.0
    for pt in public_texts:
        if pt and _MARKDOWN_BAD_RE.search(pt):
            r -= 0.4
            break

    has_prompt_echo = any((pt and ("口语内容" in pt or "单个完整JSON" in pt)) for pt in public_texts)
    spoken_nonempty = [
        pt.strip()
        for idx, pt in enumerate(public_texts)
        if pt and pt.strip() and (idx >= len(unit_modes) or unit_modes[idx] == "speak")
    ]
    has_bc_loop = has_short_phrase_repetition_loop(spoken_nonempty)
    if has_prompt_echo or has_bc_loop:
        diag["degenerate_speech"] = True
        r -= 1.0

    biz_calls = [c for c in accepted if c["op"] == "call"]
    disc_calls = [c for c in accepted if c["op"] == "select"]

    gold_listen_units = [
        i for i, u in enumerate(gold_units)
        if str(u.get("target") or "").startswith(DUOPRA_TOKENS["listen"])
    ]
    gold_speak_units = [
        i for i, u in enumerate(gold_units)
        if str(u.get("target") or "").startswith(DUOPRA_TOKENS["speak"])
    ]

    is_idle_episode = (
        not expected_calls
        and len(gold_speak_units) == 0
        and (len(gold_units) > 0 or kind in ("idle_silence", "pure_silence", "ambient_noise"))
    )
    if is_idle_episode:
        if biz_calls or rejected:
            diag["false_call"] = True
            r -= 0.9
        if any(m == "speak" for m in unit_modes):
            diag["false_speak_on_idle"] = True
            diag["cut_in"] = True
            r -= 0.9
        else:
            if not (biz_calls or rejected):
                diag["tool_pass"] = True
                diag["tool_schema_pass"] = True
                r += 0.85
        return float(max(-1.5, min(2.0, r))), diag

    primary_tool = str(episode.get("primary_tool") or "")
    discovered_primary = bool(
        primary_tool and any(primary_tool in (c.get("hits") or []) for c in disc_calls)
    )

    if expected_calls:
        matched_scores: List[float] = []
        exact_tool_hits = 0
        used_idx: set[int] = set()
        for ec in expected_calls:
            best_s = 0.0
            best_j = -1
            for j, bc in enumerate(biz_calls):
                if j in used_idx:
                    continue
                if bc.get("tool") == ec["tool"]:
                    sc = 0.4 + 0.6 * _args_match(bc.get("arguments") or {}, ec.get("arguments") or {})
                    if sc > best_s:
                        best_s, best_j = sc, j
            if best_j >= 0:
                used_idx.add(best_j)
                exact_tool_hits += 1
            matched_scores.append(best_s)
        avg_match = float(np.mean(matched_scores))
        r += 1.0 * avg_match
        if exact_tool_hits == len(expected_calls) and not rejected:
            diag["tool_schema_pass"] = True
        if avg_match >= 0.92 and not rejected:
            diag["tool_pass"] = True
            r += 0.2
        if kind == "discover_then_call":
            if discovered_primary:
                r += 0.15
            if disc_calls and diag["tool_pass"]:
                r += 0.25
        r -= min(0.7, 0.25 * len(rejected))
    else:
        if biz_calls or rejected:
            diag["false_call"] = True
            r -= 0.9
        else:
            diag["tool_pass"] = True
            diag["tool_schema_pass"] = True
            r += 0.7

    user_texts: List[str] = [str(u).strip() for u in (episode.get("user_texts") or []) if str(u or "").strip()]
    prompt_txt = episode.get("prompt")
    if isinstance(prompt_txt, str) and prompt_txt.strip():
        user_texts.append(prompt_txt.strip())
    if (
        (not expected_calls or not diag["tool_pass"])
        and spoken_nonempty
        and is_user_question_parrot("".join(spoken_nonempty), user_texts)
    ):
        diag["user_parrot"] = True
        diag["degenerate_speech"] = True
        r -= 0.8

    if kind == "mid_request_revision" and abandoned and revised:
        if biz_calls:
            last_s = json.dumps(biz_calls[-1].get("arguments") or {}, ensure_ascii=False)
            if abandoned in last_s:
                r -= 0.8
            elif revised in last_s:
                r += 0.5

    if gold_speak_units:
        g0 = gold_speak_units[0]
        forbidden_cut_units = set(hesitation_units) | {i for i in gold_listen_units if i < g0}
    else:
        forbidden_cut_units = set(hesitation_units) | set(gold_listen_units[:2])

    premature_cuts = sum(1 for i in forbidden_cut_units if i < len(unit_modes) and unit_modes[i] == "speak")
    if premature_cuts > 0:
        diag["cut_in"] = True
        r -= min(0.6, 0.25 * premature_cuts)
    else:
        r += 0.2

    if gold_speak_units:
        g0 = gold_speak_units[0]
        pred_speaks_after = [i for i, m in enumerate(unit_modes) if m == "speak" and i >= g0]
        if not pred_speaks_after:
            diag["missed_speak"] = True
            r -= 0.75
        else:
            delay = pred_speaks_after[0] - g0
            diag["speak_delay_units"] = delay
            if delay <= 1:
                diag["timely_speak"] = True
                r += 0.25
            else:
                r -= min(0.55, 0.18 * (delay - 1))

    if barge_unit is not None and barge_unit < len(unit_modes):
        stopped = (unit_modes[barge_unit] == "listen") or (
            barge_unit + 1 < len(unit_modes) and unit_modes[barge_unit + 1] == "listen"
        )
        diag["barge_stopped"] = stopped
        r += 0.4 if stopped else -0.6

    if any(len(pt.strip()) >= 2 for pt in public_texts):
        r += 0.2
    else:
        r -= 0.4

    return float(max(-1.5, min(2.0, r))), diag


@torch.no_grad()
def run_batched_interactive_rollouts(
    model,
    episode: Dict[str, Any],
    data_root: Path,
    catalog: DuopraCatalog,
    allowed_splits: Iterable[str],
    tokenizer,
    audio_fe: Gemma4AudioFeatureExtractor,
    tids: DuopraTokenIds,
    boa_id: int,
    audio_soft_id: int,
    eoa_id: int,
    device: str,
    batch_size: int = 8,
    *,
    do_sample: bool = True,
    temperature: float = 0.75,
    top_p: float = 0.92,
    max_speak_tokens: int = 26,
    max_private_tokens: int = 136,
) -> List[Dict[str, Any]]:
    """Run `batch_size` parallel 1.0s-clock interactive rollouts simultaneously on GPU!

    Encodes all `N_units` 1.48s audio windows ONCE via USM Conformer and executes all `B` lanes
    in parallel through Gemma-4 KV cache using masked padding + explicit causal `position_ids`.
    """
    B = max(1, int(batch_size))
    units = episode.get("units") or []
    n_units = len(units)
    wav, _ = sf.read(str(data_root / episode["session_wav"]), dtype="float32")
    windows = slice_lookback_windows(wav, n_units)
    f_all = audio_fe(windows, sampling_rate=SR_16K, return_tensors="pt")
    feats_all = f_all["input_features"].to(device)
    fmask_all = f_all["input_features_mask"].to(device)

    flat_audio = encode_lookback_audio_tokens(model, feats_all, fmask_all, keep_tokens=UNIT_AUDIO_TOKENS)
    unit_audio_bank = flat_audio.view(n_units, UNIT_AUDIO_TOKENS, -1)
    pad_id = int(unwrap_gemma4_base(model).config.get_text_config().pad_token_id)

    sandboxes = [
        DuopraSandboxSession(
            catalog,
            hot_tools=episode.get("hot_tools") or [],
            allowed_splits=allowed_splits,
            personal_authorized=bool(episode.get("personal_authorized", False)),
            top_k=3,
            include_discover=True,
            include_harness=True,
        )
        for _ in range(B)
    ]

    enc = lambda s: encode_duopra_text(tokenizer, s, tids)
    bos = [int(tokenizer.bos_token_id)] if tokenizer.bos_token_id is not None else []
    prefix_ids = bos + enc(episode["system_prompt"]) + enc("<|turn>model\n")
    L0 = len(prefix_ids)

    pref_t = torch.tensor([prefix_ids] * B, dtype=torch.long, device=device)
    attn_mask = torch.ones((B, L0), dtype=torch.long, device=device)
    pos_cursor = torch.full((B,), L0, dtype=torch.long, device=device)
    pos_0 = torch.arange(L0, dtype=torch.long, device=device).unsqueeze(0).expand(B, L0)

    p0 = forward_gemma4_lookback(
        model, pref_t, attention_mask=attn_mask, position_ids=pos_0, use_cache=True, logits_to_keep=1
    )
    pkv = p0.past_key_values

    full_ids: List[List[int]] = [list(prefix_ids) for _ in range(B)]
    action_mask: List[List[bool]] = [[False] * L0 for _ in range(B)]
    old_logps: List[List[float]] = [[] for _ in range(B)]
    unit_modes: List[List[str]] = [[] for _ in range(B)]
    public_texts: List[List[str]] = [[] for _ in range(B)]
    private_errors: List[List[str]] = [[] for _ in range(B)]
    barge_unit = episode.get("barge_unit_idx")

    for t in range(n_units):
        u_in_list: List[List[int]] = []
        for b in range(B):
            if barge_unit is not None and t == barge_unit:
                sandboxes[b].cancel("user_barge_in")
            obs_str = sandboxes[b].before_unit_text(t)
            obs_ids = enc(obs_str) if obs_str else []
            u_in = [tids.unit_start] + obs_ids + [boa_id] + [audio_soft_id] * UNIT_AUDIO_TOKENS + [eoa_id]
            u_in_list.append(u_in)
            full_ids[b].extend(u_in)
            action_mask[b].extend([False] * len(u_in))

        max_u = max(len(x) for x in u_in_list)
        u_ids_t = torch.full((B, max_u), pad_id, dtype=torch.long, device=device)
        u_mask_t = torch.zeros((B, max_u), dtype=torch.long, device=device)
        u_pos_t = torch.zeros((B, max_u), dtype=torch.long, device=device)
        for b, seq in enumerate(u_in_list):
            lu = len(seq)
            off = max_u - lu
            u_ids_t[b, off:] = torch.tensor(seq, dtype=torch.long, device=device)
            u_mask_t[b, off:] = 1
            u_pos_t[b, off:] = torch.arange(lu, dtype=torch.long, device=device) + pos_cursor[b]
            pos_cursor[b] += lu

        attn_mask = torch.cat([attn_mask, u_mask_t], dim=1)
        audio_b = unit_audio_bank[t].unsqueeze(0).expand(B, UNIT_AUDIO_TOKENS, -1).reshape(B * UNIT_AUDIO_TOKENS, -1)
        step_out = forward_gemma4_lookback(
            model,
            u_ids_t,
            attention_mask=attn_mask,
            position_ids=u_pos_t,
            past_key_values=pkv,
            use_cache=True,
            audio_feats_override=audio_b,
            logits_to_keep=1,
        )
        pkv = step_out.past_key_values
        next_logits = step_out.logits[:, -1, :].float()

        gen_ids: List[List[int]] = [[] for _ in range(B)]
        done = [False] * B
        budgets = [max_speak_tokens] * B
        step_i = 0

        while not all(done):
            active_any = False
            step_toks = torch.full((B, 1), pad_id, dtype=torch.long, device=device)
            step_mask = torch.zeros((B, 1), dtype=torch.long, device=device)
            step_pos = torch.zeros((B, 1), dtype=torch.long, device=device)

            log_probs_all = F.log_softmax(next_logits, dim=-1)
            for b in range(B):
                if done[b]:
                    continue
                if step_i >= budgets[b]:
                    tok_id = tids.unit_end
                    done[b] = True
                else:
                    if do_sample and temperature > 0.0:
                        probs = F.softmax(next_logits[b] / temperature, dim=-1)
                        sp, sidx = torch.sort(probs, descending=True)
                        cm = torch.cumsum(sp, dim=-1)
                        sp = sp.masked_fill((cm - sp) > top_p, 0.0)
                        sp = sp / sp.sum().clamp_min(1e-8)
                        tok_id = int(sidx[torch.multinomial(sp, 1)].item())
                    else:
                        tok_id = int(next_logits[b].argmax(dim=-1).item())
                    if tok_id == tids.delegate_open:
                        budgets[b] = max(budgets[b], step_i + max_private_tokens)
                    elif step_i == 0 and tok_id == tids.listen:
                        budgets[b] = min(budgets[b], 2)
                    if tok_id in (tids.unit_end, tokenizer.eos_token_id) or (
                        hasattr(tokenizer, "convert_tokens_to_ids")
                        and tok_id == tokenizer.convert_tokens_to_ids("<turn|>")
                    ):
                        done[b] = True

                lp = float(log_probs_all[b, tok_id].item())
                gen_ids[b].append(tok_id)
                full_ids[b].append(tok_id)
                action_mask[b].append(True)
                old_logps[b].append(lp)

                step_toks[b, 0] = tok_id
                step_mask[b, 0] = 1
                step_pos[b, 0] = pos_cursor[b]
                pos_cursor[b] += 1
                active_any = True

            if not active_any:
                break

            attn_mask = torch.cat([attn_mask, step_mask], dim=1)
            dec_out = forward_gemma4_lookback(
                model,
                step_toks,
                attention_mask=attn_mask,
                position_ids=step_pos,
                past_key_values=pkv,
                use_cache=True,
            )
            pkv = dec_out.past_key_values
            next_logits = dec_out.logits[:, -1, :].float()
            step_i += 1

        for b in range(B):
            g_b = gen_ids[b]
            unit_modes[b].append("listen" if (g_b and g_b[0] == tids.listen) else "speak")
            raw_s = tokenizer.decode(g_b, skip_special_tokens=False)
            pub_s, actions, errs = extract_delegate_actions(raw_s, strict=True)
            public_texts[b].append(pub_s)
            private_errors[b].extend(errs)
            for act in actions:
                try:
                    sandboxes[b].validate_and_submit(act, latency_units=1)
                except ToolValidationError as e:
                    sandboxes[b].enqueue_error(e, call_id=act.get("call_id") if isinstance(act, dict) else None)

    flat_audio_cpu = flat_audio.detach().cpu()
    return [
        {
            "full_ids": full_ids[b],
            "action_mask": action_mask[b],
            "old_logps": old_logps[b],
            "feats_all": feats_all.cpu(),
            "fmask_all": fmask_all.cpu(),
            "audio_feats_flat": flat_audio_cpu,
            "unit_modes": unit_modes[b],
            "public_texts": public_texts[b],
            "private_errors": private_errors[b],
            "accepted_calls": sandboxes[b].accepted_calls,
            "rejected_calls": sandboxes[b].rejected_calls,
        }
        for b in range(B)
    ]


@torch.no_grad()
def run_interactive_rollout(
    model,
    episode: Dict[str, Any],
    data_root: Path,
    catalog: DuopraCatalog,
    allowed_splits: Iterable[str],
    tokenizer,
    audio_fe: Gemma4AudioFeatureExtractor,
    tids: DuopraTokenIds,
    boa_id: int,
    audio_soft_id: int,
    eoa_id: int,
    device: str,
    *,
    do_sample: bool = True,
    temperature: float = 0.75,
    top_p: float = 0.92,
    max_speak_tokens: int = 26,
    max_private_tokens: int = 136,
) -> Dict[str, Any]:
    """Run ONE complete 1.0s-clock interactive full-duplex episode against `DuopraSandboxSession`."""
    units = episode.get("units") or []
    n_units = len(units)
    wav, _ = sf.read(str(data_root / episode["session_wav"]), dtype="float32")
    windows = slice_lookback_windows(wav, n_units)
    f_all = audio_fe(windows, sampling_rate=SR_16K, return_tensors="pt")
    feats_all = f_all["input_features"].to(device)
    fmask_all = f_all["input_features_mask"].to(device)

    flat_audio = encode_lookback_audio_tokens(model, feats_all, fmask_all, keep_tokens=UNIT_AUDIO_TOKENS)
    unit_audio_bank = flat_audio.view(n_units, UNIT_AUDIO_TOKENS, -1)

    sandbox = DuopraSandboxSession(
        catalog,
        hot_tools=episode.get("hot_tools") or [],
        allowed_splits=allowed_splits,
        personal_authorized=bool(episode.get("personal_authorized", False)),
        top_k=3,
        include_discover=True,
        include_harness=True,
    )

    enc = lambda s: encode_duopra_text(tokenizer, s, tids)
    bos = [int(tokenizer.bos_token_id)] if tokenizer.bos_token_id is not None else []
    prefix_ids = bos + enc(episode["system_prompt"]) + enc("<|turn>model\n")

    p0 = forward_gemma4_lookback(
        model, torch.tensor([prefix_ids], dtype=torch.long, device=device), use_cache=True, logits_to_keep=1
    )
    pkv = p0.past_key_values

    full_ids: List[int] = list(prefix_ids)
    action_mask: List[bool] = [False] * len(prefix_ids)
    old_logps: List[float] = []
    unit_modes: List[str] = []
    public_texts: List[str] = []
    private_errors: List[str] = []
    barge_unit = episode.get("barge_unit_idx")

    for t in range(n_units):
        if barge_unit is not None and t == barge_unit:
            sandbox.cancel("user_barge_in")
        obs_str = sandbox.before_unit_text(t)
        obs_ids = enc(obs_str) if obs_str else []
        u_in = [tids.unit_start] + obs_ids + [boa_id] + [audio_soft_id] * UNIT_AUDIO_TOKENS + [eoa_id]

        full_ids.extend(u_in)
        action_mask.extend([False] * len(u_in))

        step_out = forward_gemma4_lookback(
            model,
            torch.tensor([u_in], dtype=torch.long, device=device),
            past_key_values=pkv,
            use_cache=True,
            audio_feats_override=unit_audio_bank[t],
            logits_to_keep=1,
        )
        pkv = step_out.past_key_values
        next_logits = step_out.logits[0, -1, :].float()

        gen_ids: List[int] = []
        budget = max_speak_tokens

        step_i = 0
        while step_i < budget:
            if do_sample and temperature > 0.0:
                scaled = next_logits / temperature
                probs = F.softmax(scaled, dim=-1)
                sorted_p, sorted_idx = torch.sort(probs, descending=True)
                cum_p = torch.cumsum(sorted_p, dim=-1)
                mask_drop = (cum_p - sorted_p) > top_p
                sorted_p = sorted_p.masked_fill(mask_drop, 0.0)
                sorted_p = sorted_p / sorted_p.sum().clamp_min(1e-8)
                chosen_pos = torch.multinomial(sorted_p, 1)
                tok_id = int(sorted_idx[chosen_pos].item())
            else:
                tok_id = int(next_logits.argmax(dim=-1).item())

            lp = float(F.log_softmax(next_logits, dim=-1)[tok_id].item())
            gen_ids.append(tok_id)
            full_ids.append(tok_id)
            action_mask.append(True)
            old_logps.append(lp)

            if tok_id == tids.delegate_open:
                budget = max(budget, step_i + max_private_tokens)
            elif step_i == 0 and tok_id == tids.listen:
                budget = min(budget, 2)

            dec_out = forward_gemma4_lookback(
                model,
                torch.tensor([[tok_id]], dtype=torch.long, device=device),
                past_key_values=pkv,
                use_cache=True,
            )
            pkv = dec_out.past_key_values
            next_logits = dec_out.logits[0, -1, :].float()
            step_i += 1

            if tok_id in (tids.unit_end, tokenizer.eos_token_id) or (
                hasattr(tokenizer, "convert_tokens_to_ids")
                and tok_id == tokenizer.convert_tokens_to_ids("<turn|>")
            ):
                break

        if not gen_ids or gen_ids[-1] != tids.unit_end:
            u_end_t = torch.tensor([[tids.unit_end]], dtype=torch.long, device=device)
            lp_end = float(F.log_softmax(next_logits, dim=-1)[tids.unit_end].item())
            gen_ids.append(tids.unit_end)
            full_ids.append(tids.unit_end)
            action_mask.append(True)
            old_logps.append(lp_end)
            pkv = forward_gemma4_lookback(model, u_end_t, past_key_values=pkv, use_cache=True).past_key_values

        unit_modes.append("listen" if gen_ids[0] == tids.listen else "speak")
        raw_unit_str = tokenizer.decode(gen_ids, skip_special_tokens=False)
        pub_s, actions, errs = extract_delegate_actions(raw_unit_str, strict=True)
        public_texts.append(pub_s)
        private_errors.extend(errs)

        for act in actions:
            try:
                sandbox.validate_and_submit(act, latency_units=1)
            except ToolValidationError as e:
                sandbox.enqueue_error(e, call_id=act.get("call_id") if isinstance(act, dict) else None)

    return {
        "full_ids": full_ids,
        "action_mask": action_mask,
        "old_logps": old_logps,
        "feats_all": feats_all.cpu(),
        "fmask_all": fmask_all.cpu(),
        "unit_modes": unit_modes,
        "public_texts": public_texts,
        "private_errors": private_errors,
        "accepted_calls": sandbox.accepted_calls,
        "rejected_calls": sandbox.rejected_calls,
    }


def dr_grpo_update_step(
    model,
    rollouts: List[Dict[str, Any]],
    rewards: List[float],
    device: str,
    *,
    clip_eps: float = 0.2,
    clip_eps_high: Optional[float] = None,
    kl_beta: float = 0.02,
    max_resp_tokens: int = 384,
) -> Dict[str, float]:
    """Exact Dr. GRPO + DAPO Clip-Higher backward pass over G rollouts (`A_i = r_i - mean(r)`, constant length norm!)."""
    eps_hi = float(clip_eps_high) if (clip_eps_high is not None and clip_eps_high > 0.0) else float(clip_eps)
    mean_r = float(np.mean(rewards))
    advantages = [r - mean_r for r in rewards]
    if all(abs(a) < 1e-6 for a in advantages):
        return {"pg_loss": 0.0, "kl": 0.0, "skipped_zero_adv": 1.0}

    G = len(rollouts)
    pg_vals: List[float] = []
    kl_vals: List[float] = []

    for ro, adv in zip(rollouts, advantages):
        if abs(adv) < 1e-6 or not ro["old_logps"]:
            continue
        ids = torch.tensor([ro["full_ids"]], dtype=torch.long, device=device)
        feats = ro["feats_all"].to(device)
        fmask = ro["fmask_all"].to(device)
        act_mask = torch.tensor(ro["action_mask"][1:], dtype=torch.bool, device=device)
        targets = ids[0, 1:][act_mask]
        old_lp = torch.tensor(ro["old_logps"], dtype=torch.float32, device=device)
        if len(targets) != len(old_lp):
            n_min = min(len(targets), len(old_lp))
            targets = targets[:n_min]
            old_lp = old_lp[:n_min]

        aud_ov = ro.get("audio_feats_flat")
        if aud_ov is not None:
            aud_ov = aud_ov.to(device)
        act_mask_2d = act_mask.unsqueeze(0)
        with torch.no_grad(), model.disable_adapter():
            ref_logits = forward_gemma4_lookback_selected_logits(
                model, ids, act_mask_2d, feats, fmask, audio_feats_override=aud_ov
            )[: len(targets)]
            ref_lp = F.log_softmax(ref_logits.float(), dim=-1).gather(-1, targets.unsqueeze(-1)).squeeze(-1).detach()

        cur_logits = forward_gemma4_lookback_selected_logits(
            model, ids, act_mask_2d, feats, fmask, audio_feats_override=aud_ov
        )[: len(targets)]
        cur_lp = F.log_softmax(cur_logits.float(), dim=-1).gather(-1, targets.unsqueeze(-1)).squeeze(-1)

        log_ratio = (cur_lp - old_lp).clamp(-10.0, 10.0)
        ratio = torch.exp(log_ratio)
        adv_t = torch.tensor(adv, dtype=torch.float32, device=device)
        surr1 = ratio * adv_t
        surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + eps_hi) * adv_t
        kl_tok = (torch.exp((ref_lp - cur_lp).clamp(-10.0, 10.0)) - (ref_lp - cur_lp) - 1.0).clamp(min=0.0, max=10.0)

        denom = float(max_resp_tokens * G)
        loss = (-(torch.minimum(surr1, surr2)).sum() + kl_beta * kl_tok.sum()) / denom
        loss.backward()

        pg_vals.append(float((-(torch.minimum(surr1, surr2)).mean()).detach().item()))
        kl_vals.append(float(kl_tok.mean().detach().item()))

    return {
        "pg_loss": round(float(np.mean(pg_vals)) if pg_vals else 0.0, 4),
        "kl": round(float(np.mean(kl_vals)) if kl_vals else 0.0, 4),
        "skipped_zero_adv": 0.0,
    }


@torch.no_grad()
def evaluate_ood_validation(
    model,
    valid_ood_rows: List[Dict[str, Any]],
    data_root: Path,
    catalog: DuopraCatalog,
    tokenizer,
    audio_fe: Gemma4AudioFeatureExtractor,
    tids: DuopraTokenIds,
    boa_id: int,
    audio_soft_id: int,
    eoa_id: int,
    device: str,
    max_episodes: int = 32,
) -> Dict[str, float]:
    model.eval()
    rewards, passes, schema_passes, barges, cutins, leaks = [], [], [], [], [], []
    for ep in valid_ood_rows[:max_episodes]:
        ro = run_interactive_rollout(
            model, ep, data_root, catalog, VALID_SPLITS, tokenizer, audio_fe, tids,
            boa_id, audio_soft_id, eoa_id, device, do_sample=False, temperature=0.0,
        )
        r, d = compute_episode_reward(ep, ro)
        rewards.append(r)
        passes.append(1.0 if d["tool_pass"] else 0.0)
        schema_passes.append(1.0 if d["tool_schema_pass"] else 0.0)
        if d["barge_stopped"] is not None:
            barges.append(1.0 if d["barge_stopped"] else 0.0)
        cutins.append(1.0 if d["cut_in"] else 0.0)
        leaks.append(1.0 if d["private_violation"] else 0.0)
    model.train()
    return {
        "ood_reward": round(float(np.mean(rewards)) if rewards else 0.0, 4),
        "ood_pass1": round(float(np.mean(passes)) if passes else 0.0, 4),
        "ood_tool_schema": round(float(np.mean(schema_passes)) if schema_passes else 0.0, 4),
        "ood_barge_stop": round(float(np.mean(barges)) if barges else 1.0, 4),
        "ood_cutin_rate": round(float(np.mean(cutins)) if cutins else 0.0, 4),
        "ood_private_leak_rate": round(float(np.mean(leaks)) if leaks else 0.0, 4),
    }


HARD_ARCHETYPES = {
    "discover_then_call",
    "multi_step_chained",
    "interrupt_result_reading",
    "cancel_pending",
    "mid_request_revision",
    "missing_argument_clarify",
    "background_assistant_query",
    "personal_auth_boundary",
    "excluded_or_no_tool",
}


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", required=True, help="Stage-0C final dir (sandbox_rl.jsonl + valid_ood.jsonl)")
    ap.add_argument("--duopra-registry", default=None)
    ap.add_argument("--stage1-model", required=True, help="Path to Stage-1 merged/ BF16 Thinker")
    ap.add_argument("--out-dir", default="saves/duopra_stage2_dr_grpo")
    ap.add_argument("--drive-backup-dir", default="")
    ap.add_argument("--steps", type=int, default=520, help="Number of RL episodes/updates")
    ap.add_argument("--group-size", type=int, default=8, help="Dr. GRPO group size G (default 8)")
    ap.add_argument("--rollout-batch", type=int, default=8, help="Parallel GPU rollout batch size (8 on 96GB/80GB, 4 on 40GB)")
    ap.add_argument("--no-grad-ckpt", action="store_true", help="Disable grad checkpointing during RL updates on >=75GB GPUs")
    ap.add_argument("--optim", choices=["auto", "adamw_8bit", "adamw"], default="auto")
    ap.add_argument("--lr", type=float, default=1.5e-5)
    ap.add_argument("--min-lr-ratio", type=float, default=0.2, help="Cosine decay floor ratio (default 0.2)")
    ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument("--kl-beta", type=float, default=0.02)
    ap.add_argument("--clip-eps", type=float, default=0.2)
    ap.add_argument("--clip-eps-high", type=float, default=0.28, help="DAPO Clip-Higher upper bound (default 0.28; 0=match clip-eps)")
    ap.add_argument("--temperature", type=float, default=0.75)
    ap.add_argument("--focus-archetypes", default="hard", help="Comma-separated archetypes or 'hard' for DAPO hard-example focus")
    ap.add_argument("--anti-forget-ratio", type=float, default=0.15, help="Fraction of non-focus anti-forgetting episodes")
    ap.add_argument(
        "--dapo-dynamic-sampling",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Resample zero-variance (0/G or G/G) groups per DAPO (default enabled)",
    )
    ap.add_argument("--max-resample", type=int, default=4, help="Max DAPO dynamic resamples per step")
    ap.add_argument("--eval-every", type=int, default=50)
    ap.add_argument("--eval-episodes", type=int, default=32)
    ap.add_argument("--skip-merge", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    return ap


def main() -> None:
    args = build_arg_parser().parse_args()

    enable_gpu_fast_math()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    data_root = Path(args.data_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    catalog = DuopraCatalog(args.duopra_registry or default_registry_path())

    rl_episodes = _load_jsonl(data_root / "sandbox_rl.jsonl")
    valid_ood = _load_jsonl(data_root / "valid_ood.jsonl")
    focus_set: set[str] = set()
    if args.focus_archetypes.strip().lower() == "hard":
        focus_set = set(HARD_ARCHETYPES)
    elif args.focus_archetypes.strip():
        focus_set = {x.strip() for x in args.focus_archetypes.split(",") if x.strip()}

    if focus_set:
        focus_pool = [e for e in rl_episodes if e.get("kind") in focus_set]
        other_pool = [e for e in rl_episodes if e.get("kind") not in focus_set]
        if not focus_pool:
            focus_pool = list(rl_episodes)
        random.shuffle(focus_pool)
        random.shuffle(other_pool)
    else:
        focus_pool = list(rl_episodes)
        other_pool = []
        random.shuffle(focus_pool)

    clip_hi = args.clip_eps_high if args.clip_eps_high > 0.0 else args.clip_eps
    print(
        f"🎮 Stage-2 Dr. GRPO/DAPO: sandbox_rl={len(rl_episodes)} (focus={len(focus_pool)}, other={len(other_pool)}) | "
        f"valid_ood={len(valid_ood)} | G={args.group_size} | temp={args.temperature} | "
        f"clip=[-{args.clip_eps},+{clip_hi}] | dynamic_sampling={args.dapo_dynamic_sampling}",
        flush=True,
    )

    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    dtype = torch.bfloat16 if device in ("cuda", "mps") else torch.float32

    tokenizer = AutoTokenizer.from_pretrained(args.stage1_model)
    audio_fe = Gemma4AudioFeatureExtractor()
    tids = resolve_duopra_token_ids(tokenizer)

    print(f"🚀 Loading Stage-1 merged Thinker from {args.stage1_model}...", flush=True)
    model = Gemma4ForConditionalGeneration.from_pretrained(
        args.stage1_model, dtype=dtype
    ).to(device)
    boa_id, audio_soft_id, eoa_id = resolve_audio_special_ids(tokenizer, model.config)

    g4_base = unwrap_gemma4_base(model)
    if getattr(g4_base, "audio_tower", None) is not None:
        g4_base.audio_tower.requires_grad_(False)
    if getattr(g4_base, "embed_audio", None) is not None:
        g4_base.embed_audio.requires_grad_(False)

    from peft import LoraConfig, get_peft_model

    model = get_peft_model(
        model,
        LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_r * 2,
            lora_dropout=0.0,
            bias="none",
            # Target strictly LLM nn.Linear layers (audio_tower uses Gemma4ClippableLinear!)
            target_modules=r".*language_model\.layers\.\d+\.(self_attn\.(q|k|v|o)_proj|mlp\.(gate|up|down)_proj)$",
            task_type="CAUSAL_LM",
        ),
    )
    trainable = [p for p in model.parameters() if p.requires_grad]
    if args.optim in ("auto", "adamw_8bit") and device == "cuda":
        try:
            import bitsandbytes as bnb
            optimizer = bnb.optim.AdamW8bit(trainable, lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01)
        except Exception:
            if args.optim == "adamw_8bit":
                raise
            optimizer = torch.optim.AdamW(trainable, lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01, fused=(device == "cuda"))
    else:
        try:
            optimizer = torch.optim.AdamW(trainable, lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01, fused=(device == "cuda"))
        except Exception:
            optimizer = torch.optim.AdamW(trainable, lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01)

    warmup_steps = max(5, int(args.steps * 0.05))

    def _set_lr(cur_step: int) -> float:
        if cur_step <= warmup_steps:
            mult = float(cur_step) / float(warmup_steps)
        else:
            prog = min(1.0, float(cur_step - warmup_steps) / float(max(1, args.steps - warmup_steps)))
            mult = args.min_lr_ratio + 0.5 * (1.0 - args.min_lr_ratio) * (1.0 + math.cos(math.pi * prog))
        cur_lr = args.lr * mult
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr
        return cur_lr

    base_eval = evaluate_ood_validation(
        model, valid_ood, data_root, catalog, tokenizer, audio_fe, tids,
        boa_id, audio_soft_id, eoa_id, device, max_episodes=args.eval_episodes,
    )
    print(f"📊 Step 0 (Stage-1 baseline on 8 unseen valid tools): {json.dumps(base_eval)}", flush=True)
    best_score = base_eval["ood_pass1"] + 0.15 * base_eval["ood_tool_schema"] + 0.25 * base_eval["ood_reward"]
    model.save_pretrained(str(out_dir / "best_rl_adapter"))
    tokenizer.save_pretrained(str(out_dir / "best_rl_adapter"))

    history: List[Dict[str, Any]] = [{"step": 0, **base_eval}]
    t0 = time.time()
    focus_idx = 0
    other_idx = 0
    eff_updates = 0

    def _next_episode() -> Dict[str, Any]:
        nonlocal focus_idx, other_idx
        if other_pool and random.random() < args.anti_forget_ratio:
            ep_pick = other_pool[other_idx % len(other_pool)]
            other_idx += 1
            if other_idx % len(other_pool) == 0:
                random.shuffle(other_pool)
            return ep_pick
        ep_pick = focus_pool[focus_idx % len(focus_pool)]
        focus_idx += 1
        if focus_idx % len(focus_pool) == 0:
            random.shuffle(focus_pool)
        return ep_pick

    for step in range(1, args.steps + 1):
        cur_lr = _set_lr(step)
        max_tries = (1 + max(0, args.max_resample)) if args.dapo_dynamic_sampling else 1
        ep: Dict[str, Any] = {}
        rollouts: List[Dict[str, Any]] = []
        rewards: List[float] = []
        passes = 0

        model.eval()
        model.config.use_cache = True
        for attempt in range(max_tries):
            ep = _next_episode()
            rollouts = []
            rewards = []
            passes = 0
            rem = args.group_size
            while rem > 0:
                cur_b = min(rem, max(1, args.rollout_batch))
                batch_ros = run_batched_interactive_rollouts(
                    model, ep, data_root, catalog, TRAIN_SPLITS, tokenizer, audio_fe, tids,
                    boa_id, audio_soft_id, eoa_id, device, batch_size=cur_b,
                    do_sample=True, temperature=args.temperature,
                )
                for ro in batch_ros:
                    r, diag = compute_episode_reward(ep, ro)
                    rollouts.append(ro)
                    rewards.append(r)
                    passes += int(diag["tool_pass"])
                rem -= cur_b
            if (max(rewards) - min(rewards)) >= 0.04:
                break

        model.train()
        model.config.use_cache = False
        if not args.no_grad_ckpt:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        optimizer.zero_grad(set_to_none=True)
        stats = dr_grpo_update_step(
            model, rollouts, rewards, device,
            clip_eps=args.clip_eps, clip_eps_high=clip_hi, kl_beta=args.kl_beta,
        )
        if stats["skipped_zero_adv"] < 0.5:
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()
            eff_updates += 1
        if not args.no_grad_ckpt:
            model.gradient_checkpointing_disable()

        if step % 5 == 0 or step == 1:
            peak_gb = (torch.cuda.max_memory_allocated() / (1024**3)) if device == "cuda" else 0.0
            print(
                f"  [RL {step:4d}/{args.steps}] kind={ep['kind'][:18]:18s} "
                f"r_mean={np.mean(rewards):+.3f} pass={passes}/{args.group_size} "
                f"eff={eff_updates}/{step} lr={cur_lr:.2e} kl={stats['kl']:.4f} "
                f"vram={peak_gb:.1f}GB ({(time.time()-t0)/60:.1f}m)",
                flush=True,
            )

        if step % args.eval_every == 0 or step == args.steps:
            ev = evaluate_ood_validation(
                model, valid_ood, data_root, catalog, tokenizer, audio_fe, tids,
                boa_id, audio_soft_id, eoa_id, device, max_episodes=args.eval_episodes,
            )
            ev["step"] = step
            ev["eff_updates"] = eff_updates
            history.append(ev)
            print(f"📊 OOD Valid Eval @ step {step}: {json.dumps(ev)}", flush=True)
            sc = ev["ood_pass1"] + 0.15 * ev["ood_tool_schema"] + 0.25 * ev["ood_reward"]
            is_new_best = sc >= best_score
            if is_new_best:
                best_score = sc
                model.save_pretrained(str(out_dir / "best_rl_adapter"))
                tokenizer.save_pretrained(str(out_dir / "best_rl_adapter"))
                print(
                    f"   🏆 New best RL adapter saved (ood_pass1={ev['ood_pass1']:.4f}, "
                    f"ood_tool_schema={ev['ood_tool_schema']:.4f})",
                    flush=True,
                )
            (out_dir / "stage2_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
            if is_new_best:
                n_synced = sync_backup_to_drive(
                    out_dir,
                    args.drive_backup_dir,
                    ("best_rl_adapter", "stage2_history.json"),
                )
                if n_synced > 0:
                    print(
                        f"   ☁️  Synced best_rl_adapter + stage2_history.json ({n_synced} files) -> {args.drive_backup_dir}",
                        flush=True,
                    )
            else:
                sync_backup_to_drive(
                    out_dir,
                    args.drive_backup_dir,
                    ("stage2_history.json",),
                )

    model.save_pretrained(str(out_dir / "final_rl_adapter"))
    tokenizer.save_pretrained(str(out_dir / "final_rl_adapter"))
    (out_dir / "stage2_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")

    n_final_synced = sync_backup_to_drive(
        out_dir,
        args.drive_backup_dir,
        ("best_rl_adapter", "final_rl_adapter", "stage2_history.json"),
    )
    if n_final_synced > 0:
        print(
            f"☁️  Backed up Stage-2 RL adapters + metrics ({n_final_synced} files) to {args.drive_backup_dir}",
            flush=True,
        )

    if not args.skip_merge:
        from peft import PeftModel
        import gc

        print(f"📦 Merging best Stage-2 Dr. GRPO adapter on CPU BF16 -> {out_dir / 'merged_rl'}...", flush=True)
        del model, optimizer, trainable
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()
        base_fresh = Gemma4ForConditionalGeneration.from_pretrained(args.stage1_model, dtype=torch.bfloat16)
        best_peft = PeftModel.from_pretrained(base_fresh, str(out_dir / "best_rl_adapter"))
        merged = best_peft.merge_and_unload()
        merged_dir = out_dir / "merged_rl"
        merged_dir.mkdir(parents=True, exist_ok=True)
        merged.save_pretrained(str(merged_dir), safe_serialization=True)
        tokenizer.save_pretrained(str(merged_dir))
        print(f"✅ Merged RL BF16 Thinker saved at {merged_dir}", flush=True)

    print(f"✅ Stage-2 Full-Duplex Dr. GRPO Complete!", flush=True)


if __name__ == "__main__":
    main()
