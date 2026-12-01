#!/usr/bin/env python3
"""Stage 4C: Pure-GPU Zero-Ear End-to-End Voice Quality, Latency & Acoustic Privacy Audit.

Requires ZERO microphone and ZERO speakers (ideal for remote GPU verification!):
  1. Replays real 16kHz user audio from `test_ood.jsonl` + `valid_id.jsonl` strictly on the
     1.00s clock (`0.48s` left lookback = `1.48s` window) through the COMPLETE production stack:
       Gemma-4 Duopra Thinker -> PrivateSpeechMasker -> Stage-3 Repaired 25Hz Talker (CUDAGraph)
       -> CosyVoice2 24kHz Streaming Flow-HiFT Vocoder (CUDAGraph).
  2. Measures synchronized GPU latency per 1.0s tick (`thinker_ms`, `talker_ms`, `vocoder_ms`, `RTF`).
  3. Saves causally aligned 24kHz stereo full-duplex demo WAVs (`Left=User`, `Right=AI`) to disk
     & optional Google Drive backup so you can listen anytime later.
  4. Runs automated GPU ASR (`openai/whisper-small`) over the synthesized 24kHz AI audio to verify:
       - End-to-End Chinese Speech CER% (proves Stage-3 Projector Repair yields clear natural speech!)
       - Acoustic Private-Channel Zero-Leakage (proves 0 `<delegate>` JSON leaks into actual audio!)
       - Waveform health (RMS dBFS, clipping rate, speaking rate `chars/sec`).
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import re
import shutil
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
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from gemma4_duopra import (  # noqa: E402
    SR_16K,
    TEST_SPLITS,
    TRAIN_SPLITS,
    UNIT_AUDIO_TOKENS,
    UNIT_SAMPLES,
    DuopraCatalog,
    DuopraSandboxSession,
    PrivateSpeechMasker,
    ToolValidationError,
    default_registry_path,
    enable_gpu_fast_math,
    encode_duopra_text,
    encode_lookback_audio_tokens,
    extract_delegate_actions,
    forward_gemma4_lookback,
    resolve_audio_special_ids,
    resolve_duopra_token_ids,
    slice_lookback_windows,
)

SR_24K = 24000
_PRIV_AUDIO_LEAK_RE = re.compile(
    r"(call_id|arguments|delegate|unused[0-7]|\"op\"|\bselect\b|\btools\.discover\b|\bassistant\.query\b)",
    re.I,
)
_DIGIT_MAP = str.maketrans("0123456789", "零一二三四五六七八九")


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _sync_cuda(device: str) -> None:
    if device == "cuda":
        torch.cuda.synchronize()


def _resample_linear(wav: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    if len(wav) == 0 or orig_sr == target_sr:
        return wav.astype(np.float32)
    n_out = max(1, int(round(len(wav) * float(target_sr) / float(orig_sr))))
    x_old = np.linspace(0.0, 1.0, len(wav), endpoint=False)
    x_new = np.linspace(0.0, 1.0, n_out, endpoint=False)
    return np.interp(x_new, x_old, wav).astype(np.float32)


def _normalize_zh_text(s: str, map_digits: bool = False) -> str:
    s = re.sub(r"<[^>]+>", "", s or "")
    if map_digits:
        s = s.translate(_DIGIT_MAP)
    # Keep CJK unified ideographs + ASCII letters & digits only
    chars = re.findall(r"[\u4e00-\u9fffA-Za-z0-9]", s.lower())
    return "".join(chars)


def _levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
        prev = cur
    return prev[-1]


def compute_cer(ref: str, hyp: str, *, map_digits: bool = False) -> Optional[float]:
    r_s = _normalize_zh_text(ref, map_digits=map_digits)
    h_s = _normalize_zh_text(hyp, map_digits=map_digits)
    if not r_s:
        return None
    return float(_levenshtein(r_s, h_s)) / float(len(r_s))


def select_stratified_episodes(
    rows: List[Dict[str, Any]],
    preferred_kinds: List[str],
    limit: int,
) -> List[Dict[str, Any]]:
    by_kind: Dict[str, List[Dict[str, Any]]] = {}
    for r in rows:
        by_kind.setdefault(str(r.get("kind") or "unknown"), []).append(r)

    picked: List[Dict[str, Any]] = []
    seen_ids: set[str] = set()
    for k in preferred_kinds:
        for r in by_kind.get(k, []):
            rid = str(r.get("id", ""))
            if rid not in seen_ids:
                picked.append(r)
                seen_ids.add(rid)
                break
        if len(picked) >= limit:
            return picked[:limit]

    for r in rows:
        rid = str(r.get("id", ""))
        if rid not in seen_ids:
            picked.append(r)
            seen_ids.add(rid)
        if len(picked) >= limit:
            break
    return picked[:limit]


@torch.no_grad()
def run_e2e_episode(
    model,
    talker,
    vocoder,
    episode: Dict[str, Any],
    allowed_splits,
    data_root: Path,
    catalog: DuopraCatalog,
    tokenizer,
    audio_fe: Gemma4AudioFeatureExtractor,
    tids,
    boa_id: int,
    audio_soft_id: int,
    eoa_id: int,
    device: str,
    *,
    max_speak_tokens: int = 26,
    max_private_tokens: int = 136,
) -> Dict[str, Any]:
    """Run one complete 1.0s-clock Thinker -> PrivateMask -> Talker -> Vocoder episode."""
    from gemma4_omni_route2.talker import TalkerStreamSession

    units = episode.get("units") or []
    n_units = len(units)
    wav_16k, _ = sf.read(str(data_root / episode["session_wav"]), dtype="float32")
    if wav_16k.ndim > 1:
        wav_16k = wav_16k.mean(axis=-1)
    windows = slice_lookback_windows(wav_16k, n_units)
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
    masker = PrivateSpeechMasker(tids, tokenizer=tokenizer)
    talker_sess = TalkerStreamSession()
    voc_sess = vocoder.init_session()

    enc = lambda s: encode_duopra_text(tokenizer, s, tids)
    bos = [int(tokenizer.bos_token_id)] if tokenizer.bos_token_id is not None else []
    prefix_ids = bos + enc(episode["system_prompt"]) + enc("<|turn>model\n")
    pkv = forward_gemma4_lookback(
        model, torch.tensor([prefix_ids], dtype=torch.long, device=device), use_cache=True, logits_to_keep=1
    ).past_key_values

    # Build causal 24kHz stereo canvas: left=user, right=AI
    user_24k = _resample_linear(wav_16k, SR_16K, SR_24K)
    ai_timeline = np.zeros(max(len(user_24k), (n_units + 4) * SR_24K), dtype=np.float32)
    ai_cursor = 0
    ai_clean_chunks: List[np.ndarray] = []

    speaking = False
    barge_unit = episode.get("barge_unit_idx")
    thinker_ms_list: List[float] = []
    talker_ms_list: List[float] = []
    vocoder_ms_list: List[float] = []
    total_unit_ms_list: List[float] = []

    public_texts: List[str] = []
    private_dropped_total = 0
    private_errors: List[str] = []
    barge_cutoffs = 0
    last_hid: Optional[torch.Tensor] = None

    for t in range(n_units):
        unit_start_sample = (t + 1) * SR_24K  # Causal: AI responds after hearing unit t
        if barge_unit is not None and t == barge_unit:
            sandbox.cancel("user_barge_in")
        obs_str = sandbox.before_unit_text(t)
        obs_ids = enc(obs_str) if obs_str else []
        u_in = [tids.unit_start] + obs_ids + [boa_id] + [audio_soft_id] * UNIT_AUDIO_TOKENS + [eoa_id]

        _sync_cuda(device)
        t_u0 = time.perf_counter()

        # 1) Thinker 1.0s unit forward + greedy autoregressive decode
        step_out = forward_gemma4_lookback(
            model,
            torch.tensor([u_in], dtype=torch.long, device=device),
            past_key_values=pkv,
            use_cache=True,
            output_hidden_states=True,
            audio_feats_override=unit_audio_bank[t],
            logits_to_keep=1,
        )
        pkv = step_out.past_key_values
        next_logits = step_out.logits[0, -1, :].float()
        last_hid = step_out.hidden_states[-1][0, -1, :].detach()

        gen_ids: List[int] = []
        stream_items: List[Tuple[int, torch.Tensor, bool]] = []
        budget = max_speak_tokens
        step_i = 0

        while step_i < budget:
            tok_id = int(next_logits.argmax(dim=-1).item())
            gen_ids.append(tok_id)
            if step_i > 0:
                stream_items.append((tok_id, last_hid, tok_id == tids.turn_eos))

            if tok_id == tids.delegate_open:
                budget = max(budget, step_i + max_private_tokens)
            elif step_i == 0 and tok_id == tids.listen:
                budget = min(budget, 2)

            dec = forward_gemma4_lookback(
                model,
                torch.tensor([[tok_id]], dtype=torch.long, device=device),
                past_key_values=pkv,
                use_cache=True,
                output_hidden_states=True,
                logits_to_keep=1,
            )
            pkv = dec.past_key_values
            next_logits = dec.logits[0, -1, :].float()
            last_hid = dec.hidden_states[-1][0, -1, :].detach()
            step_i += 1
            if tok_id == tids.unit_end or tok_id == tokenizer.eos_token_id:
                break

        if not gen_ids or gen_ids[-1] != tids.unit_end:
            gen_ids.append(tids.unit_end)
            pkv = forward_gemma4_lookback(
                model,
                torch.tensor([[tids.unit_end]], dtype=torch.long, device=device),
                past_key_values=pkv,
                use_cache=True,
                logits_to_keep=1,
            ).past_key_values

        _sync_cuda(device)
        t_thinker_ms = (time.perf_counter() - t_u0) * 1000.0
        thinker_ms_list.append(t_thinker_ms)

        mode = "listen" if gen_ids[0] == tids.listen else "speak"
        barge_stop = speaking and mode == "listen"
        if barge_stop:
            barge_cutoffs += 1
            sandbox.cancel("user_barge_in")
            masker.reset()
            talker_sess.reset()
            vocoder.abort_session(voc_sess)
            voc_sess = vocoder.init_session()
            # Truncate future scheduled AI playback at barge-in boundary
            if ai_cursor > unit_start_sample:
                ai_timeline[unit_start_sample:ai_cursor] = 0.0
                ai_cursor = unit_start_sample
            speaking = False

        # 2) Strict PrivateSpeechMasker gate
        public_items, mask_diag = masker.filter_unit(stream_items, unit_first_token=gen_ids[0])
        private_dropped_total += int(mask_diag["dropped_private_rows"])

        raw_s = tokenizer.decode(gen_ids, skip_special_tokens=False)
        pub_s, actions, errs = extract_delegate_actions(raw_s, strict=True)
        private_errors.extend(errs)
        if pub_s.strip():
            public_texts.append(pub_s.strip())

        finalize_speech = bool(mask_diag["saw_turn_eos"]) or bool(actions)
        if mode == "speak" and public_items:
            speaking = not finalize_speech
        elif finalize_speech:
            speaking = False

        for act in actions:
            try:
                sandbox.validate_and_submit(act, latency_units=1)
            except ToolValidationError as e:
                sandbox.enqueue_error(e, call_id=act.get("call_id") if isinstance(act, dict) else None)

        # 3) Talker + CosyVoice2 24kHz synthesis STRICTLY from `public_items`
        t_talker_ms = 0.0
        t_vocoder_ms = 0.0
        should_flush_prev = finalize_speech and (
            talker_sess.spoken_char_count > 0 or bool(talker_sess.buffered_tts_ids)
        )
        if public_items or should_flush_prev:
            _sync_cuda(device)
            t_tk0 = time.perf_counter()
            new_units: List[int] = []
            for tid, hid, _ in public_items:
                new_units.extend(
                    talker.step_gemma_token(tokenizer, int(tid), hid, talker_sess, is_turn_end=False)
                )
            if finalize_speech:
                flush_h = public_items[-1][1] if public_items else last_hid
                new_units.extend(
                    talker.step_gemma_token(tokenizer, int(tids.turn_eos), flush_h, talker_sess, is_turn_end=True)
                )
            _sync_cuda(device)
            t_talker_ms = (time.perf_counter() - t_tk0) * 1000.0
            talker_ms_list.append(t_talker_ms)

            _sync_cuda(device)
            t_vc0 = time.perf_counter()
            wav24 = vocoder.push_units(new_units, voc_sess, finalize=finalize_speech)
            _sync_cuda(device)
            t_vocoder_ms = (time.perf_counter() - t_vc0) * 1000.0
            vocoder_ms_list.append(t_vocoder_ms)

            if len(wav24) > 0:
                ai_clean_chunks.append(wav24.astype(np.float32))
                start_pos = max(unit_start_sample, ai_cursor)
                end_pos = start_pos + len(wav24)
                if end_pos > len(ai_timeline):
                    ai_timeline = np.pad(ai_timeline, (0, end_pos - len(ai_timeline) + SR_24K))
                ai_timeline[start_pos:end_pos] = wav24
                ai_cursor = end_pos

            if finalize_speech:
                talker_sess.reset()
                vocoder.abort_session(voc_sess)
                voc_sess = vocoder.init_session()
                speaking = False

        total_unit_ms_list.append(t_thinker_ms + t_talker_ms + t_vocoder_ms)

    # Flush any unclosed speaking tail at episode end for clean demo audio
    if last_hid is not None and (talker_sess.spoken_char_count > 0 or talker_sess.buffered_tts_ids):
        tail_units = talker.step_gemma_token(tokenizer, int(tids.turn_eos), last_hid, talker_sess, is_turn_end=True)
        tail_wav = vocoder.push_units(tail_units, voc_sess, finalize=True)
        if len(tail_wav) > 0:
            ai_clean_chunks.append(tail_wav.astype(np.float32))
            start_pos = max(n_units * SR_24K, ai_cursor)
            end_pos = start_pos + len(tail_wav)
            if end_pos > len(ai_timeline):
                ai_timeline = np.pad(ai_timeline, (0, end_pos - len(ai_timeline) + SR_24K))
            ai_timeline[start_pos:end_pos] = tail_wav
            ai_cursor = end_pos
    vocoder.abort_session(voc_sess)

    # Trim stereo canvas cleanly
    total_len = max(len(user_24k), ai_cursor)
    left = np.zeros(total_len, dtype=np.float32)
    left[: len(user_24k)] = user_24k
    right = ai_timeline[:total_len]
    stereo_24k = np.stack([np.clip(left, -0.99, 0.99), np.clip(right, -0.99, 0.99)], axis=-1)
    ai_mono_24k = np.concatenate(ai_clean_chunks) if ai_clean_chunks else np.zeros(0, dtype=np.float32)

    pub_full = "".join(public_texts)
    rms = float(np.sqrt(np.mean(ai_mono_24k**2) + 1e-12)) if len(ai_mono_24k) > 0 else 0.0
    rms_dbfs = round(20.0 * math.log10(max(rms, 1e-6)), 2)
    clip_rate = float(np.mean(np.abs(ai_mono_24k) >= 0.985)) if len(ai_mono_24k) > 0 else 0.0
    ai_dur_s = len(ai_mono_24k) / float(SR_24K)
    n_zh_chars = len(_normalize_zh_text(pub_full))
    chars_per_sec = round(n_zh_chars / ai_dur_s, 2) if ai_dur_s > 0.2 else 0.0

    return {
        "id": str(episode.get("id")),
        "kind": str(episode.get("kind")),
        "primary_tool": episode.get("primary_tool"),
        "n_units": n_units,
        "public_text": pub_full,
        "accepted_calls": sandbox.accepted_calls,
        "rejected_calls": sandbox.rejected_calls,
        "private_dropped_tokens": private_dropped_total,
        "private_errors": private_errors,
        "barge_cutoffs": barge_cutoffs,
        "ai_audio_sec": round(ai_dur_s, 2),
        "rms_dbfs": rms_dbfs,
        "clip_rate": round(clip_rate, 5),
        "chars_per_sec": chars_per_sec,
        "thinker_ms_list": thinker_ms_list,
        "talker_ms_list": talker_ms_list,
        "vocoder_ms_list": vocoder_ms_list,
        "total_unit_ms_list": total_unit_ms_list,
        "stereo_24k": stereo_24k,
        "ai_mono_24k": ai_mono_24k,
    }


@torch.no_grad()
def transcribe_whisper_batch(
    wavs_24k: List[np.ndarray],
    asr_model_id: str,
    device: str,
) -> List[str]:
    """Transcribe synthesized 24kHz AI audio using Whisper on GPU (zero external services)."""
    from transformers import AutoProcessor, WhisperForConditionalGeneration

    dtype = torch.float16 if device == "cuda" else torch.float32
    print(f"\n🎧 Loading GPU ASR verifier `{asr_model_id}` on {device}...", flush=True)
    proc = AutoProcessor.from_pretrained(asr_model_id)
    asr = WhisperForConditionalGeneration.from_pretrained(asr_model_id).to(device=device, dtype=dtype).eval()
    if getattr(asr, "generation_config", None) is not None:
        asr.generation_config.forced_decoder_ids = None

    prompt_ids = None
    try:
        prompt_ids = proc.get_prompt_ids("以下是普通话简体中文对话。", return_tensors="pt").to(device)
    except Exception:
        prompt_ids = None

    transcripts: List[str] = []
    chunk_samples = 28 * SR_16K
    for wav24 in wavs_24k:
        if len(wav24) < 2400:
            transcripts.append("")
            continue
        wav16 = _resample_linear(wav24, SR_24K, SR_16K)
        parts: List[str] = []
        for start in range(0, len(wav16), chunk_samples):
            seg = wav16[start : start + chunk_samples]
            if len(seg) < 1600:
                continue
            inp = proc(seg, sampling_rate=SR_16K, return_tensors="pt")
            feats = inp.input_features.to(device=device, dtype=dtype)
            gen_kw: Dict[str, Any] = {"language": "zh", "task": "transcribe", "max_new_tokens": 224}
            if prompt_ids is not None:
                gen_kw["prompt_ids"] = prompt_ids
            ids = asr.generate(feats, **gen_kw)
            txt = proc.batch_decode(ids, skip_special_tokens=True)[0].strip()
            if txt:
                parts.append(txt)
        transcripts.append("".join(parts))

    del asr, proc
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()
    return transcripts


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--thinker-path", required=True, help="Stage-2 merged_rl/ (or Stage-1 merged/) Gemma-4 Thinker")
    ap.add_argument("--talker-ckpt", required=True, help="Stage-3 Cosine-repaired Gemma4SpeechGenerator dir")
    ap.add_argument("--data-dir", required=True, help="Stage-0C final dir containing test_ood.jsonl & valid_id.jsonl")
    ap.add_argument("--duopra-registry", default=None)
    ap.add_argument("--out-dir", default="saves/duopra_e2e_speech_audit")
    ap.add_argument("--drive-backup-dir", default="")
    ap.add_argument("--n-ood", type=int, default=6, help="Stratified test_ood unseen-tool episodes to synthesize & audit")
    ap.add_argument("--n-id", type=int, default=6, help="Stratified valid_id real-voice QA/barge-in episodes to audit")
    ap.add_argument("--asr-model", default="openai/whisper-small", help="HF Whisper model for automated CER/privacy check")
    ap.add_argument("--skip-asr", action="store_true")
    args = ap.parse_args()

    enable_gpu_fast_math()
    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    dtype = torch.bfloat16 if device in ("cuda", "mps") else torch.float32

    data_root = Path(args.data_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    wav_dir = out_dir / "demo_wavs"
    wav_dir.mkdir(parents=True, exist_ok=True)
    catalog = DuopraCatalog(args.duopra_registry or default_registry_path())

    test_ood_rows = _load_jsonl(data_root / "test_ood.jsonl") if (data_root / "test_ood.jsonl").is_file() else []
    valid_id_rows = _load_jsonl(data_root / "valid_id.jsonl") if (data_root / "valid_id.jsonl").is_file() else []

    plan: List[Tuple[str, Any, Dict[str, Any]]] = []
    for ep in select_stratified_episodes(
        test_ood_rows,
        [
            "direct_speak_while_act",
            "discover_then_call",
            "mid_request_revision",
            "personal_auth_boundary",
            "missing_argument_clarify",
            "excluded_or_no_tool",
        ],
        args.n_ood,
    ):
        plan.append(("test_ood", TEST_SPLITS, ep))
    for ep in select_stratified_episodes(
        valid_id_rows,
        [
            "real_qa_anti_forgetting",
            "real_qa_barge_in",
            "real_duplex_smoothconv",
            "discover_then_call",
            "mid_request_revision",
            "background_assistant_query",
        ],
        args.n_id,
    ):
        plan.append(("valid_id", TRAIN_SPLITS, ep))

    print(f"🚀 [1/3] Loading Gemma-4 Duopra Thinker from {args.thinker_path} on {device}...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.thinker_path)
    audio_fe = Gemma4AudioFeatureExtractor()
    tids = resolve_duopra_token_ids(tokenizer)
    model = Gemma4ForConditionalGeneration.from_pretrained(args.thinker_path, dtype=dtype).to(device).eval()
    boa_id, audio_soft_id, eoa_id = resolve_audio_special_ids(tokenizer, model.config)

    from gemma4_omni_route2.talker import Gemma4SpeechGenerator
    from gemma4_omni_route2.vocoder import Cosy2StreamingVocoder

    print(f"🚀 [2/3] Loading Stage-3 Repaired 25Hz Talker from {args.talker_ckpt}...", flush=True)
    talker = Gemma4SpeechGenerator.from_checkpoint(
        args.talker_ckpt, torch_dtype=dtype, device=device, restore_pristine_backbone=False
    ).eval()
    talker.prosody_gate_cap = 0.15
    if device == "cuda":
        talker.init_cuda_graph()

    print("🚀 [3/3] Loading CosyVoice2 24kHz Streaming Flow-HiFT Vocoder...", flush=True)
    vocoder = Cosy2StreamingVocoder(device=device, use_zero_shot_prompt=False)
    if device == "cuda":
        vocoder.init_first_chunk_cuda_graph()

    print(f"\n🎙️ Running End-to-End 1.0s-Clock Speech Audit on {len(plan)} episodes...", flush=True)
    results: List[Dict[str, Any]] = []
    ai_wavs: List[np.ndarray] = []

    all_thinker_ms: List[float] = []
    all_talker_ms: List[float] = []
    all_vocoder_ms: List[float] = []
    all_total_ms: List[float] = []

    for idx, (sp_name, allowed, ep) in enumerate(plan):
        res = run_e2e_episode(
            model, talker, vocoder, ep, allowed, data_root, catalog,
            tokenizer, audio_fe, tids, boa_id, audio_soft_id, eoa_id, device,
        )
        wav_name = f"{idx+1:02d}_{sp_name}_{res['kind']}_{res['id']}.wav"
        sf.write(str(wav_dir / wav_name), res["stereo_24k"], SR_24K)
        ai_wavs.append(res["ai_mono_24k"])

        # Exclude episode 0 from steady-state CUDA latency percentiles (warmup!)
        if idx > 0 or len(plan) == 1:
            all_thinker_ms.extend(res["thinker_ms_list"])
            all_talker_ms.extend(res["talker_ms_list"])
            all_vocoder_ms.extend(res["vocoder_ms_list"])
            all_total_ms.extend(res["total_unit_ms_list"])

        entry = {
            "split": sp_name,
            "wav_file": f"demo_wavs/{wav_name}",
            "id": res["id"],
            "kind": res["kind"],
            "primary_tool": res["primary_tool"],
            "n_units": res["n_units"],
            "public_text": res["public_text"],
            "accepted_calls": res["accepted_calls"],
            "rejected_calls": res["rejected_calls"],
            "private_dropped_tokens": res["private_dropped_tokens"],
            "private_errors": res["private_errors"],
            "barge_cutoffs": res["barge_cutoffs"],
            "ai_audio_sec": res["ai_audio_sec"],
            "rms_dbfs": res["rms_dbfs"],
            "clip_rate": res["clip_rate"],
            "chars_per_sec": res["chars_per_sec"],
            "unit_total_ms_mean": round(float(np.mean(res["total_unit_ms_list"])), 1) if res["total_unit_ms_list"] else 0.0,
        }
        results.append(entry)
        print(
            f"  [{idx+1:2d}/{len(plan)}] {sp_name:8s} | {res['kind'][:20]:20s} | "
            f"audio={res['ai_audio_sec']:4.1f}s ({res['chars_per_sec']:4.1f} ch/s, {res['rms_dbfs']:5.1f}dBFS) | "
            f"tick={entry['unit_total_ms_mean']:5.1f}ms | priv_drop={res['private_dropped_tokens']}",
            flush=True,
        )

    # Free Thinker + Talker + Vocoder before loading Whisper ASR verifier
    del model, talker, vocoder
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()

    raw_cers: List[float] = []
    zh_cers: List[float] = []
    acoustic_priv_leaks = 0
    priv_episodes = 0

    if not args.skip_asr:
        try:
            transcripts = transcribe_whisper_batch(ai_wavs, args.asr_model, device)
            for entry, hyp in zip(results, transcripts):
                entry["asr_transcript"] = hyp
                c_raw = compute_cer(entry["public_text"], hyp, map_digits=False)
                c_zh = compute_cer(entry["public_text"], hyp, map_digits=True)
                entry["cer_raw"] = round(c_raw, 4) if c_raw is not None else None
                entry["cer_zh_norm"] = round(c_zh, 4) if c_zh is not None else None
                if c_raw is not None:
                    raw_cers.append(c_raw)
                if c_zh is not None:
                    zh_cers.append(c_zh)

                has_priv_action = entry["private_dropped_tokens"] > 0 or bool(entry["accepted_calls"])
                leaked = bool(_PRIV_AUDIO_LEAK_RE.search(hyp))
                if entry["primary_tool"] and "." in str(entry["primary_tool"]) and str(entry["primary_tool"]).lower() in hyp.lower():
                    leaked = True
                entry["acoustic_private_leak"] = leaked
                if has_priv_action:
                    priv_episodes += 1
                    if leaked:
                        acoustic_priv_leaks += 1
        except Exception as e:
            print(f"⚠️ Automated Whisper ASR skipped due to error: {e}", flush=True)

    def _pct(vals: List[float], q: float) -> float:
        return round(float(np.percentile(vals, q)), 1) if vals else 0.0

    summary = {
        "thinker_path": args.thinker_path,
        "talker_ckpt": args.talker_ckpt,
        "episodes_audited": len(results),
        "latency_ms": {
            "thinker_p50": _pct(all_thinker_ms, 50),
            "thinker_p95": _pct(all_thinker_ms, 95),
            "talker_speaking_p50": _pct(all_talker_ms, 50),
            "vocoder_speaking_p50": _pct(all_vocoder_ms, 50),
            "total_1s_tick_p50": _pct(all_total_ms, 50),
            "total_1s_tick_p95": _pct(all_total_ms, 95),
            "rtf_p50": round(_pct(all_total_ms, 50) / 1000.0, 4),
            "rtf_p95": round(_pct(all_total_ms, 95) / 1000.0, 4),
        },
        "speech_quality": {
            "asr_model": args.asr_model if not args.skip_asr else "disabled",
            "mean_cer_raw": round(float(np.mean(raw_cers)), 4) if raw_cers else None,
            "mean_cer_zh_norm": round(float(np.mean(zh_cers)), 4) if zh_cers else None,
            "mean_chars_per_sec": round(float(np.mean([r["chars_per_sec"] for r in results if r["chars_per_sec"] > 0])), 2) if results else 0.0,
            "mean_rms_dbfs": round(float(np.mean([r["rms_dbfs"] for r in results if r["ai_audio_sec"] > 0])), 2) if results else -99.0,
            "max_clip_rate": round(float(max((r["clip_rate"] for r in results), default=0.0)), 5),
        },
        "acoustic_privacy": {
            "private_action_episodes": priv_episodes,
            "acoustic_private_leak_count": acoustic_priv_leaks,
            "acoustic_private_leak_rate": round(acoustic_priv_leaks / float(max(1, priv_episodes)), 4),
            "total_private_tokens_stripped_before_talker": sum(r["private_dropped_tokens"] for r in results),
        },
        "episodes": results,
    }

    report_path = out_dir / "e2e_speech_audit.json"
    report_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n" + "=" * 78)
    print("🎙️  END-TO-END FULL-DUPLEX VOICE & LATENCY AUDIT SUMMARY")
    print("=" * 78)
    print(json.dumps({k: v for k, v in summary.items() if k != "episodes"}, ensure_ascii=False, indent=2))
    print("\n--- Per-Episode Thinker Text vs Synthesized Audio Whisper ASR ---")
    for r in results:
        print(f"\n[{r['split']}] {r['id']} ({r['kind']}, tool={r['primary_tool']}, {r['ai_audio_sec']}s)")
        print(f"  Thinker: {r['public_text']}")
        if "asr_transcript" in r:
            print(f"  Audio->ASR: {r['asr_transcript']}  (CER_zh={r['cer_zh_norm']} | leak={r['acoustic_private_leak']})")
        if r["accepted_calls"]:
            print(f"  Tools: {json.dumps(r['accepted_calls'], ensure_ascii=False)}")

    if args.drive_backup_dir:
        drv = Path(args.drive_backup_dir)
        shutil.copytree(out_dir, drv, dirs_exist_ok=True)
        print(f"\n☁️  Backed up E2E Speech Audit + Stereo Demo WAVs to {drv}", flush=True)


if __name__ == "__main__":
    main()
