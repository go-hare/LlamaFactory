#!/usr/bin/env python3
"""Stage 0.5 Standalone Factory: `Gemma-4-Duplex-Base` Conversational Full-Duplex Dataset Builder.

Builds the pure Generation 1 + Generation 2 conversational full-duplex foundation dataset on
`google/gemma-4-E2B-it` (`build_duplex_base_system_prompt`, ZERO 68-tool schemas, ZERO `<unused6>` JSON)
across the 5 target buckets:
  1. ~35% `multi_turn_daily_chat`:
     2-to-3-turn natural Chinese daily spoken conversations across 6 everyday categories, sub-second
     turn-taking (`0.28-0.64s`), 100% untouched Gemma-4 in-context self-distilled replies.
  2. ~25% `real_spoken_qa`:
     Spoken Chinese questions + 25% `UserHesitationTurn` mid-question pause holds + 100% Gemma-4
     self-distilled replies (`truncate_clean_spoken_sentences`).
  3. ~20% `duplex_barge_and_backchannel`:
     Half `AssistantBargeInTurn` mid-second overlap (`0.16-0.68s`) + follow-up answer; half multi-chunk
     spoken answers with overlaid human backchannels (`嗯/对/好的`) teaching zero false barge-in stops.
  4. ~10% `real_duplex_smoothconv`:
     Cleaned complete-turn 2-channel human SmoothConv full-duplex windows.
  5. ~10% `idle_and_noise_immunity`:
     5-to-10s `IdleSilenceTurn` room ambience with desk taps / paper rustles -> 100% `<unused2><unused1>`.

Execution modes:
  - `--offline-mock`: runs in <5s for fast deterministic CI verification.
  - `--local-real-pilot`: uses local real human `.flac`/`.wav` clips from
    `/Users/apple/work-py/hare-code/LlamaFactory/data/gemma4_route2_stage1/audios/` when present +
    real on-policy `google/gemma-4-E2B-it` distillation on MPS/CUDA + `edge`/`f5tts` or real clips.
  - Full HF/GPU scale (`--total-sessions`, default `6000`).

Validates 100% of output rows via `validate_materialized_session(..., check_audio=True, allow_mock_audio=args.offline_mock)`
and writes `train.jsonl`, `valid_id.jsonl`, `projector_calib.jsonl`, and `dataset_audit_report.json`.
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
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("DISABLE_VERSION_CHECK", "1")

import numpy as np
import soundfile as sf

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
SCRIPTS_DIR = Path(__file__).resolve().parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from gemma4_duopra import (  # noqa: E402
    DUOPRA_TOKENS,
    SR_16K,
    UNIT_SAMPLES,
    AssistantBargeInTurn,
    AssistantSpeakTurn,
    TimelineTurnItem,
    UserUtteranceTurn,
    build_duplex_base_system_prompt,
    check_prompt_placeholder_trap,
    compile_continuous_session,
    is_mock_harmonic_tone,
    sample_acoustic_profile,
    sanitize_spoken_text,
    truncate_clean_spoken_sentences,
)
from dataset_validator import audit_dataset_distribution, validate_materialized_session  # noqa: E402
from ingest_real_duplex import (  # noqa: E402
    DEFAULT_BARGEIN_PHRASES,
    MOCK_QA_POOL,
    _self_distill_gemma4,
    ingest_multi_turn_daily_chat,
    ingest_real_spoken_qa,
    ingest_semantic_vad_phrases,
    ingest_smoothconv,
)
from materialize_dataset import (  # noqa: E402
    BARGE_PIVOT_REPLIES,
    AcousticBank,
    MultiSpeakerTTSRenderer,
    _first_0p3s_rms,
    _load_jsonl,
    _materialize_daily_chat_sessions,
    _materialize_idle_noise_sessions,
    _materialize_real_qa_sessions,
    _norm_rms,
    _sample_leading_silence,
    _sample_reaction_delay,
    _sample_trailing_silence,
    _write_jsonl,
)

U_END = DUOPRA_TOKENS["unit_end"]
T_LISTEN = DUOPRA_TOKENS["listen"]
T_SPEAK = DUOPRA_TOKENS["speak"]
T_CHUNK = DUOPRA_TOKENS["chunk_eos"]
T_TURN = DUOPRA_TOKENS["turn_eos"]
D_OPEN = DUOPRA_TOKENS["delegate_open"]

DEFAULT_LOCAL_REAL_AUDIO_DIR = Path(
    "/Users/apple/work-py/hare-code/LlamaFactory/data/gemma4_route2_stage1/audios"
)

BARGE_FOLLOWUP_PAIRS: List[Tuple[str, str]] = [
    ("等一下先别说这个，煮鸡蛋剥壳那个你能顺便告诉我吗？", "好嘞切过来，鸡蛋冷水下锅煮八分钟立刻过冰水最好剥壳。"),
    ("停一下我换个问题，晚上喝浓茶睡不着怎么缓？", "明白，先把手机放下喝点温水，调暗灯光慢呼吸几分钟就容易困了。"),
    ("行了知道了，那如果夏天开空调多少度最省电？", "收到，夏天设在二十六度配合微风模式最省电也最舒服。"),
    ("先打住一下，我想问久坐脖子酸怎么拉伸？", "好呀，每坐一小时做十秒收下巴加轻柔绕肩，酸胀感很快就能松开。"),
    ("等等我不问这个了，牛油果太硬怎么催熟快？", "没问题，把牛油果跟熟苹果一起装进纸袋常温放两天就变软了。"),
    ("好了不用展开了，白衬衫沾了圆珠笔印拿什么擦？", "行嘞，衣服背面垫张纸巾滴点医用酒精按压溶解再搓洗就干净了。"),
    ("稍等我插一句，香菜买多了怎么存不容易烂？", "好嘞，根部裹张打湿的厨房纸套保鲜袋竖放冷藏，两周都很新鲜。"),
    ("明白明白，那跑步是早上好还是傍晚好呀？", "傍晚体温和关节灵活度更好不容易受伤，新手傍晚慢跑最稳妥。"),
    ("先停一下，面包吃不完放冷藏是不是老得更快？", "对的，冷藏会让淀粉快速老化变硬，分片密封放冷冻复烤才松软。"),
    ("够了听懂啦，烧水壶底的水垢拿什么除最快？", "倒两勺食品级柠檬酸加满水烧开静置半小时，水垢自己就化掉了。"),
]


def _discover_local_real_clips(
    audio_dir: Path,
    rng: random.Random,
) -> Dict[str, Any]:
    """Read-only harvest of real human utterances, backchannels & room noises from `gemma4_route2_stage1`."""
    result: Dict[str, Any] = {
        "qa_utterances": [],      # List[Tuple[str, np.ndarray]]
        "barge_clips": [],        # List[np.ndarray]
        "backchannels": [],       # List[np.ndarray]
        "noises": [],             # List[np.ndarray]
        "speaker_refs": [],       # List[Dict[str, str]]
    }
    if not audio_dir.is_dir():
        return result

    stage1_root = audio_dir.parent
    data_root = stage1_root.parent

    # 1) Harvest audited real utterances with known human transcripts when `audit_samples.json` exists
    audit_p = stage1_root / "audit_samples.json"
    if audit_p.is_file():
        try:
            rows = json.loads(audit_p.read_text(encoding="utf-8"))
            for idx, r in enumerate(rows):
                meta = r.get("_meta") or {}
                cat = str(meta.get("category") or "")
                utxt = sanitize_spoken_text(str(meta.get("user_text") or ""))
                aud_rels = r.get("audios") or []
                wav_parts: List[np.ndarray] = []
                for rel in aud_rels:
                    fp = data_root / rel
                    if fp.is_file():
                        w, sr = sf.read(str(fp), dtype="float32")
                        if sr == SR_16K:
                            wav_parts.append((w.mean(axis=-1) if w.ndim > 1 else w).astype(np.float32))
                if not wav_parts:
                    continue
                stitched = np.concatenate(wav_parts)
                if cat.startswith(("B1_daily", "B2_real", "A1_magicdata")) and len(utxt) >= 3:
                    clean_q = utxt.replace("[停顿", "，").split("]")[0] if "[停顿" not in utxt else re.sub(r"\[停顿[^\]]*\]", "，", utxt)
                    result["qa_utterances"].append((clean_q, _norm_rms(stitched, 0.085)))
                    if 3.0 <= len(stitched) / float(SR_16K) <= 7.0 and len(result["speaker_refs"]) < 40:
                        result["speaker_refs"].append({
                            "wav_abs_arr": _norm_rms(stitched, 0.09),
                            "text": clean_q[:40],
                            "speaker": f"local_real_{idx}",
                        })
        except Exception:
            pass

    # 2) Harvest A2_ign clips (real ambient noise & short human "嗯" backchannels) and A3_barge clips
    all_flacs = sorted(p for p in audio_dir.iterdir() if p.suffix in (".flac", ".wav"))
    ign_files = [p for p in all_flacs if p.name.startswith("A2_ign_")]
    barge_files = [p for p in all_flacs if p.name.startswith("A3_barge_")]
    qa_files = [p for p in all_flacs if p.name.startswith(("B2_real_cosy_qa_", "B1_daily_chat_"))]

    rng.shuffle(ign_files)
    for p in ign_files[:80]:
        try:
            w, sr = sf.read(str(p), dtype="float32")
            if sr != SR_16K:
                continue
            w_m = (w.mean(axis=-1) if w.ndim > 1 else w).astype(np.float32)
            rms = float(np.sqrt(np.mean((w_m - float(np.mean(w_m))) ** 2)))
            if 0.0008 <= rms <= 0.035 and len(w_m) >= UNIT_SAMPLES:
                result["noises"].append(w_m[:UNIT_SAMPLES])
            elif rms > 0.02 and not is_mock_harmonic_tone(w_m, sr=SR_16K):
                result["backchannels"].append(_norm_rms(w_m[: int(0.65 * SR_16K)], 0.072))
        except Exception:
            continue

    rng.shuffle(barge_files)
    for p in barge_files[:80]:
        try:
            w, sr = sf.read(str(p), dtype="float32")
            if sr == SR_16K:
                w_m = (w.mean(axis=-1) if w.ndim > 1 else w).astype(np.float32)
                if float(np.sqrt(np.mean((w_m - float(np.mean(w_m))) ** 2))) >= 0.01 and not is_mock_harmonic_tone(w_m, sr=SR_16K):
                    result["barge_clips"].append(_norm_rms(w_m, 0.085))
        except Exception:
            continue

    # Also group consecutive B2_real_cosy_qa / B1_daily_chat clips from train.json if more real audio needed
    train_j = stage1_root / "train.json"
    if train_j.is_file() and len(result["qa_utterances"]) < 200:
        try:
            t_rows = json.loads(train_j.read_text(encoding="utf-8"))
            rng.shuffle(t_rows)
            for r in t_rows:
                if len(result["qa_utterances"]) >= 240:
                    break
                aud_rels = r.get("audios") or []
                if not aud_rels or not any(("B2_real_cosy_qa_" in a or "B1_daily_chat_" in a) for a in aud_rels):
                    continue
                convs = r.get("conversations") or []
                # Collect spoken gpt chunks to infer topic context if user_text wasn't stored
                gpt_chunks = [
                    sanitize_spoken_text(str(c.get("value") or ""))
                    for c in convs
                    if c.get("from") == "gpt" and str(c.get("value") or "") not in ("<unused1>", "")
                ]
                gpt_ans = truncate_clean_spoken_sentences("".join(gpt_chunks), max_chars=56)
                if len(gpt_ans) < 8:
                    continue
                # Extract only the leading listen units' audio (where the human question occurs)
                user_unit_count = 0
                for c in convs:
                    if c.get("from") == "gpt":
                        if str(c.get("value") or "") == "<unused1>":
                            user_unit_count += 1
                        else:
                            break
                take_rels = aud_rels[: max(1, min(len(aud_rels), user_unit_count))]
                parts = []
                for rel in take_rels:
                    fp = data_root / rel
                    if fp.is_file():
                        w, sr = sf.read(str(fp), dtype="float32")
                        if sr == SR_16K:
                            parts.append((w.mean(axis=-1) if w.ndim > 1 else w).astype(np.float32))
                if parts:
                    stitched = np.concatenate(parts)
                    if not is_mock_harmonic_tone(stitched, sr=SR_16K):
                        result["qa_utterances"].append((f"请围绕这个话题简短回答：{gpt_ans}", _norm_rms(stitched, 0.085)))
        except Exception:
            pass

    _ = qa_files
    return result


def _build_barge_and_backchannel_bucket(
    target_count: int,
    qa_pool: List[Dict[str, Any]],
    work_0b_dir: Path,
    bargein_phrases: List[str],
    renderer: MultiSpeakerTTSRenderer,
    bank: AcousticBank,
    out_dir: Path,
    rng: random.Random,
    *,
    real_barge_clips: Sequence[np.ndarray] = (),
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], int]:
    """Build ~20% `duplex_barge_and_backchannel`: 50% mid-second barge-in + follow-up, 50% backchannel hold."""
    if target_count <= 0 or not qa_pool:
        return [], [], 0

    n_barge = target_count // 2
    n_bc_hold = target_count - n_barge

    # Prepare TTS specs for barge-in utterances (unless real_barge_clips with generic pivot is used)
    barge_specs: Dict[int, Tuple[str, str, str, str]] = {}  # i -> (barge_txt, voice, rate, followup_ans)
    tts_needed: List[Tuple[str, str, str]] = []
    for i in range(n_barge):
        v, r = renderer.sample_session_voice(rng)
        if rng.random() < 0.60:
            b_txt, f_ans = rng.choice(BARGE_FOLLOWUP_PAIRS)
        else:
            b_txt = rng.choice(bargein_phrases or DEFAULT_BARGEIN_PHRASES)
            f_ans = rng.choice(BARGE_PIVOT_REPLIES)
        barge_specs[i] = (b_txt, v, r, f_ans)
        tts_needed.append((b_txt, v, r))

    wav_map = renderer.render_all(tts_needed) if tts_needed else {}
    sessions: List[Dict[str, Any]] = []
    calib_rows: List[Dict[str, Any]] = []
    dropped_tts = 0

    # Ensure long multi-chunk answers (>= 24 chars) so >= 2 spoken 1s units exist for barge/backchannel
    long_qa = [it for it in qa_pool if len(str(it.get("answer") or "")) >= 22] or list(qa_pool)

    # Part A: Mid-second overlapping AssistantBargeInTurn + follow-up answer
    for i in range(n_barge):
        it = long_qa[i % len(long_qa)]
        wp_q = work_0b_dir / it["wav_path"]
        if not wp_q.is_file():
            continue
        w_q, sr = sf.read(str(wp_q), dtype="float32")
        if sr != SR_16K:
            continue
        w_q = (w_q.mean(axis=-1) if w_q.ndim > 1 else w_q).astype(np.float32)

        b_txt, v, r, f_ans = barge_specs[i]
        if (b_txt, v, r) in wav_map:
            w_barge = wav_map[(b_txt, v, r)]
        elif real_barge_clips:
            w_barge = real_barge_clips[i % len(real_barge_clips)]
            f_ans = rng.choice(BARGE_PIVOT_REPLIES)
        else:
            dropped_tts += 1
            continue

        ans_clean = truncate_clean_spoken_sentences(str(it.get("answer") or ""), max_chars=56)
        if len(ans_clean) < 22:
            ans_clean = "这个问题其实挺有意思的，主要是受日常环境和物理规律共同影响的结果。"

        sys_prompt = build_duplex_base_system_prompt(session_date="2026-11-30")
        prof = sample_acoustic_profile(rng)
        comp = compile_continuous_session(
            [
                UserUtteranceTurn(wav=w_q),
                AssistantBargeInTurn(
                    spoken_text=ans_clean,
                    barge_user_wav=w_barge,
                    barge_after_chunks=1,
                    barge_subsec_offset=rng.uniform(0.16, 0.68),
                    reaction_delay_sec=_sample_reaction_delay(rng),
                ),
                AssistantSpeakTurn(
                    spoken_text=truncate_clean_spoken_sentences(f_ans, max_chars=52) or rng.choice(BARGE_PIVOT_REPLIES),
                    reaction_delay_sec=_sample_reaction_delay(rng),
                ),
            ],
            prof,
            rng,
            ambient_clips=bank.noises,
            backchannel_clips=bank.backchannels,
            leading_silence_sec=_sample_leading_silence(rng),
            trailing_silence_sec=_sample_trailing_silence(rng),
        )

        sid = f"duplex_barge_{i:06d}"
        rel_wav = f"audio_sessions/{sid}.wav"
        wp_out = out_dir / rel_wav
        wp_out.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(wp_out), comp.wav, SR_16K)
        sessions.append({
            "id": sid,
            "source": "duplex_barge_overlap",
            "kind": "duplex_barge_and_backchannel",
            "subkind": "barge_in_overlap_followup",
            "system_prompt": sys_prompt,
            "session_wav": rel_wav,
            "units": comp.units,
            "expected_calls": [],
            "hesitation_units": comp.hesitation_units,
            "barge_unit_idx": comp.barge_unit_idx,
            "leading_silence_sec": round(comp.leading_silence_sec, 3),
            "trailing_silence_sec": round(comp.trailing_silence_sec, 3),
            "subsecond_turn_takes": int(comp.subsecond_turn_takes),
            "first_0p3s_rms": _first_0p3s_rms(comp.wav),
        })

    # Part B: Multi-chunk spoken answer with overlaid human backchannels (`嗯/对/好的` -> keep speaking!)
    for j in range(n_bc_hold):
        it = long_qa[(n_barge + j) % len(long_qa)]
        wp_q = work_0b_dir / it["wav_path"]
        if not wp_q.is_file():
            continue
        w_q, sr = sf.read(str(wp_q), dtype="float32")
        if sr != SR_16K:
            continue
        w_q = (w_q.mean(axis=-1) if w_q.ndim > 1 else w_q).astype(np.float32)

        ans_clean = truncate_clean_spoken_sentences(str(it.get("answer") or ""), max_chars=56)
        if len(ans_clean) < 24:
            ans_clean = "这件事按日常经验一步步做就很稳妥，先把准备工作理顺再动手效果最好。"

        sys_prompt = build_duplex_base_system_prompt(session_date="2026-11-30")
        prof = sample_acoustic_profile(rng)
        comp = compile_continuous_session(
            [
                UserUtteranceTurn(wav=w_q),
                AssistantSpeakTurn(
                    spoken_text=ans_clean,
                    reaction_delay_sec=_sample_reaction_delay(rng),
                    overlay_backchannel_prob=0.92,
                ),
            ],
            prof,
            rng,
            ambient_clips=bank.noises,
            backchannel_clips=bank.backchannels,
            leading_silence_sec=_sample_leading_silence(rng),
            trailing_silence_sec=_sample_trailing_silence(rng),
        )

        sid = f"duplex_bc_{j:06d}"
        rel_wav = f"audio_sessions/{sid}.wav"
        wp_out = out_dir / rel_wav
        wp_out.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(wp_out), comp.wav, SR_16K)
        sessions.append({
            "id": sid,
            "source": "duplex_backchannel_hold",
            "kind": "duplex_barge_and_backchannel",
            "subkind": "backchannel_anti_stop",
            "system_prompt": sys_prompt,
            "session_wav": rel_wav,
            "units": comp.units,
            "expected_calls": [],
            "hesitation_units": comp.hesitation_units,
            "barge_unit_idx": None,
            "leading_silence_sec": round(comp.leading_silence_sec, 3),
            "trailing_silence_sec": round(comp.trailing_silence_sec, 3),
            "subsecond_turn_takes": int(comp.subsecond_turn_takes),
            "first_0p3s_rms": _first_0p3s_rms(comp.wav),
        })
        if len(calib_rows) < 400 and len(ans_clean) >= 12:
            calib_rows.append({
                "id": sid,
                "spoken_text": ans_clean,
                "session_wav": rel_wav,
                "system_prompt": sys_prompt,
                "units": comp.units,
            })

    return sessions, calib_rows, dropped_tts


def _synthesize_pilot_smoothconv_from_real_clips(
    count: int,
    local_clips: Dict[str, Any],
    base_model: str,
    distill_batch_size: int,
    bank: AcousticBank,
    out_dir: Path,
    rng: random.Random,
) -> List[Dict[str, Any]]:
    """Build real-human-audio 2-turn full-duplex sessions when offline in `--local-real-pilot`."""
    qa_utts: List[Tuple[str, np.ndarray]] = local_clips.get("qa_utterances") or []
    if len(qa_utts) < 2 or count <= 0:
        return []
    need_prompts = [qa_utts[(2 * i) % len(qa_utts)][0] for i in range(count)] + [
        qa_utts[(2 * i + 1) % len(qa_utts)][0] for i in range(count)
    ]
    ans_map = _self_distill_gemma4(list(dict.fromkeys(need_prompts)), base_model=base_model, batch_size=distill_batch_size)
    sessions: List[Dict[str, Any]] = []
    for i in range(count):
        q1, w1 = qa_utts[(2 * i) % len(qa_utts)]
        q2, w2 = qa_utts[(2 * i + 1) % len(qa_utts)]
        a1 = ans_map.get(q1, "嗯明白了，这个问题咱们可以分两步来看。")
        a2 = ans_map.get(q2, "对的，照这个思路往下走就顺畅多了。")
        sys_p = build_duplex_base_system_prompt(session_date="2026-11-30")
        prof = sample_acoustic_profile(rng)
        comp = compile_continuous_session(
            [
                UserUtteranceTurn(wav=w1),
                AssistantSpeakTurn(spoken_text=a1, reaction_delay_sec=_sample_reaction_delay(rng), overlay_backchannel_prob=0.65),
                UserUtteranceTurn(wav=w2, gap_before_sec=rng.uniform(0.35, 0.95)),
                AssistantSpeakTurn(spoken_text=a2, reaction_delay_sec=_sample_reaction_delay(rng), overlay_backchannel_prob=0.65),
            ],
            prof,
            rng,
            ambient_clips=bank.noises,
            backchannel_clips=bank.backchannels,
            leading_silence_sec=_sample_leading_silence(rng),
            trailing_silence_sec=_sample_trailing_silence(rng),
        )
        sid = f"smoothconv_pilot_{i:06d}"
        rel_wav = f"audio_smoothconv/{sid}.wav"
        wp_out = out_dir / rel_wav
        wp_out.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(wp_out), comp.wav, SR_16K)
        sessions.append({
            "id": sid,
            "source": "local_real_2turn_duplex",
            "kind": "real_duplex_smoothconv",
            "system_prompt": sys_p,
            "session_wav": rel_wav,
            "units": comp.units,
            "expected_calls": [],
            "hesitation_units": comp.hesitation_units,
            "barge_unit_idx": None,
            "leading_silence_sec": round(comp.leading_silence_sec, 3),
            "trailing_silence_sec": round(comp.trailing_silence_sec, 3),
            "subsecond_turn_takes": int(comp.subsecond_turn_takes),
            "first_0p3s_rms": _first_0p3s_rms(comp.wav),
        })
    return sessions


def _stratified_train_valid_split(
    sessions: List[Dict[str, Any]],
    valid_fraction: float,
    rng: random.Random,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Stratify `train` vs `valid_id` across `kind` so every bucket is represented cleanly."""
    by_kind: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for s in sessions:
        by_kind[str(s.get("kind") or "unknown")].append(s)

    train_rows: List[Dict[str, Any]] = []
    valid_rows: List[Dict[str, Any]] = []
    for k in sorted(by_kind.keys()):
        bucket = list(by_kind[k])
        rng.shuffle(bucket)
        if len(bucket) <= 1 or valid_fraction <= 0.0:
            train_rows.extend(bucket)
            continue
        n_v = max(1, int(round(len(bucket) * valid_fraction)))
        n_v = min(n_v, max(1, len(bucket) - 1))
        valid_rows.extend(bucket[:n_v])
        train_rows.extend(bucket[n_v:])

    rng.shuffle(train_rows)
    rng.shuffle(valid_rows)
    return train_rows, valid_rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", default="data/duplex_base_gemma4")
    ap.add_argument("--total-sessions", type=int, default=6000)
    ap.add_argument("--base-model", default="google/gemma-4-E2B-it")
    ap.add_argument("--distill-batch-size", type=int, default=16)
    ap.add_argument("--tts-backend", choices=["auto", "f5tts", "edge", "mock"], default="auto")
    ap.add_argument("--tts-concurrency", type=int, default=16)
    ap.add_argument("--f5-nfe-step", type=int, default=16)
    ap.add_argument("--smoothconv-files", type=int, default=60)
    ap.add_argument("--valid-fraction", type=float, default=0.05)
    ap.add_argument("--offline-mock", action="store_true", help="Fast <5s CI execution")
    ap.add_argument("--local-real-pilot", action="store_true", help="Use local real human audio + on-policy Gemma-4 on MPS/CUDA")
    ap.add_argument("--local-real-audio-dir", default=str(DEFAULT_LOCAL_REAL_AUDIO_DIR))
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    t0 = time.time()
    rng = random.Random(args.seed)
    out_dir = Path(args.out_dir).resolve()
    work_0b_dir = out_dir / "_work_0b"
    out_dir.mkdir(parents=True, exist_ok=True)
    work_0b_dir.mkdir(parents=True, exist_ok=True)

    total = max(10, int(args.total_sessions))
    n_daily = max(1, int(round(total * 0.35)))
    n_qa = max(1, int(round(total * 0.25)))
    n_duplex_bb = max(2, int(round(total * 0.20)))
    n_sc = max(1, int(round(total * 0.10)))
    n_idle = max(1, total - (n_daily + n_qa + n_duplex_bb + n_sc))

    if args.offline_mock:
        args.tts_backend = "mock"

    print(
        f"🏗️ Building Stage-0.5 `Gemma-4-Duplex-Base` dataset (target={total}: "
        f"daily={n_daily}, qa={n_qa}, barge_bc={n_duplex_bb}, smoothconv={n_sc}, idle={n_idle})...",
        flush=True,
    )

    local_clips: Dict[str, Any] = {"qa_utterances": [], "barge_clips": [], "backchannels": [], "noises": [], "speaker_refs": []}
    extra_refs_written: List[Dict[str, str]] = []
    if args.local_real_pilot:
        local_audio_p = Path(args.local_real_audio_dir).resolve()
        local_clips = _discover_local_real_clips(local_audio_p, rng)
        ref_dir = work_0b_dir / "acoustic_bank" / "speaker_refs"
        ref_dir.mkdir(parents=True, exist_ok=True)
        for ri, r_obj in enumerate(local_clips["speaker_refs"]):
            rp = ref_dir / f"local_ref_{ri:04d}.wav"
            sf.write(str(rp), r_obj["wav_abs_arr"], SR_16K)
            extra_refs_written.append({
                "wav_abs": str(rp.resolve()),
                "text": r_obj["text"],
                "speaker": r_obj["speaker"],
            })
        print(
            f"🎙️ Local real audio harvested: {len(local_clips['qa_utterances'])} utterances | "
            f"{len(local_clips['backchannels'])} backchannels | {len(local_clips['noises'])} noises | "
            f"{len(local_clips['barge_clips'])} barge clips",
            flush=True,
        )

    # Step 1: Ingest SmoothConv + SemanticVAD + Spoken QA + Multi-Turn Daily Chat
    sc_sessions_raw: List[Dict[str, Any]] = []
    if args.offline_mock:
        ingest_smoothconv(
            work_0b_dir,
            catalog=None,
            max_sessions=n_sc,
            duplex_base_prompt=True,
            offline_mock=True,
            seed=args.seed,
        )
        sc_sessions_raw = _load_jsonl(work_0b_dir / "smoothconv_sessions.jsonl")
        ingest_semantic_vad_phrases(work_0b_dir, offline_mock=True)
        ingest_real_spoken_qa(
            work_0b_dir,
            max_items=n_qa + n_duplex_bb,
            answer_mode="mock",
            offline_mock=True,
            seed=args.seed,
        )
        ingest_multi_turn_daily_chat(
            work_0b_dir,
            max_sessions=n_daily,
            offline_mock=True,
            seed=args.seed,
        )
    elif args.local_real_pilot:
        # Build QA items directly from local real human clips + real Gemma-4 self-distillation!
        qa_wav_dir = work_0b_dir / "audio_real_qa"
        qa_wav_dir.mkdir(parents=True, exist_ok=True)
        qa_utts = local_clips["qa_utterances"]
        need_qa_total = n_qa + n_duplex_bb
        pilot_qs: List[Tuple[str, np.ndarray]] = []
        for idx in range(need_qa_total):
            if qa_utts:
                pilot_qs.append(qa_utts[idx % len(qa_utts)])
            else:
                q_txt, _ = MOCK_QA_POOL[idx % len(MOCK_QA_POOL)]
                pilot_qs.append((q_txt, np.zeros(0, dtype=np.float32)))

        ans_map = _self_distill_gemma4(
            list(dict.fromkeys(q for q, _ in pilot_qs)),
            base_model=args.base_model,
            batch_size=args.distill_batch_size,
        )
        qa_rows: List[Dict[str, Any]] = []
        for idx, (q_txt, w_arr) in enumerate(pilot_qs):
            if len(w_arr) == 0:
                continue
            wp = qa_wav_dir / f"pilot_qa_{idx:06d}.wav"
            sf.write(str(wp), w_arr, SR_16K)
            qa_rows.append({
                "id": f"pilot_qa_{idx:06d}",
                "question": q_txt,
                "answer": ans_map.get(q_txt, "好呀，这个问题我明白了。"),
                "answer_source": "gemma4_self_distill",
                "wav_path": str(wp.relative_to(work_0b_dir)),
            })
        _write_jsonl(work_0b_dir / "real_qa_items.jsonl", qa_rows)
        ingest_semantic_vad_phrases(work_0b_dir, offline_mock=True)
        ingest_multi_turn_daily_chat(
            work_0b_dir,
            max_sessions=n_daily,
            base_model=args.base_model,
            distill_batch_size=args.distill_batch_size,
            offline_mock=False,
            seed=args.seed,
        )
    else:
        ingest_smoothconv(
            work_0b_dir,
            catalog=None,
            max_files=args.smoothconv_files,
            max_sessions=n_sc,
            duplex_base_prompt=True,
            offline_mock=False,
            seed=args.seed,
        )
        sc_sessions_raw = _load_jsonl(work_0b_dir / "smoothconv_sessions.jsonl")
        ingest_semantic_vad_phrases(work_0b_dir, offline_mock=False)
        ingest_real_spoken_qa(
            work_0b_dir,
            max_items=n_qa + n_duplex_bb,
            answer_mode="self_distill",
            base_model=args.base_model,
            distill_batch_size=args.distill_batch_size,
            offline_mock=False,
            seed=args.seed,
        )
        ingest_multi_turn_daily_chat(
            work_0b_dir,
            max_sessions=n_daily,
            base_model=args.base_model,
            distill_batch_size=args.distill_batch_size,
            offline_mock=False,
            seed=args.seed,
        )

    bank = AcousticBank(
        work_0b_dir,
        extra_backchannels=local_clips["backchannels"],
        extra_noises=local_clips["noises"],
        extra_speaker_refs=extra_refs_written,
    )
    renderer = MultiSpeakerTTSRenderer(
        args.tts_backend,
        out_dir / "_tts_cache",
        bank,
        concurrency=args.tts_concurrency,
        f5_nfe_step=args.f5_nfe_step,
    )

    svad_p = work_0b_dir / "semantic_vad_phrases.json"
    bargein_phrases = (
        json.loads(svad_p.read_text(encoding="utf-8")).get("bargein_phrases", [])
        if svad_p.is_file()
        else []
    ) or list(DEFAULT_BARGEIN_PHRASES)

    # Step 2: Materialize Bucket 1 (~35% `multi_turn_daily_chat`)
    daily_items = _load_jsonl(work_0b_dir / "daily_chat_items.jsonl")[:n_daily]
    daily_sess, calib_daily, drop_tts_daily = _materialize_daily_chat_sessions(
        daily_items, renderer, None, bank, out_dir, rng, duplex_base=True, id_prefix="duplex_daily",
    )

    # Fallback in `--local-real-pilot` if `edge` had no internet: stitch real human clips per turn!
    if args.local_real_pilot and not daily_sess and local_clips["qa_utterances"]:
        qa_utts = local_clips["qa_utterances"]
        for i, it in enumerate(daily_items):
            turns = it.get("turns") or []
            tl_turns: List[TimelineTurnItem] = []
            for ti, t in enumerate(turns):
                _, w_real = qa_utts[(i * 3 + ti) % len(qa_utts)]
                tl_turns.append(UserUtteranceTurn(wav=w_real, gap_before_sec=0.0 if ti == 0 else rng.uniform(0.35, 1.05)))
                a_txt = truncate_clean_spoken_sentences(str(t.get("assistant") or ""), max_chars=52) or "好呀，我明白了。"
                tl_turns.append(AssistantSpeakTurn(spoken_text=a_txt, reaction_delay_sec=_sample_reaction_delay(rng), overlay_backchannel_prob=0.22))
            sys_p = build_duplex_base_system_prompt(session_date="2026-11-30")
            comp = compile_continuous_session(
                tl_turns, sample_acoustic_profile(rng), rng,
                ambient_clips=bank.noises, backchannel_clips=bank.backchannels,
                leading_silence_sec=_sample_leading_silence(rng), trailing_silence_sec=_sample_trailing_silence(rng),
            )
            sid = f"duplex_daily_real_{i:06d}"
            rel_wav = f"audio_sessions/{sid}.wav"
            (out_dir / rel_wav).parent.mkdir(parents=True, exist_ok=True)
            sf.write(str(out_dir / rel_wav), comp.wav, SR_16K)
            daily_sess.append({
                "id": sid,
                "source": f"daily_chat:{it.get('category', 'general')}",
                "kind": "multi_turn_daily_chat",
                "category": it.get("category", "general"),
                "system_prompt": sys_p,
                "session_wav": rel_wav,
                "units": comp.units,
                "expected_calls": [],
                "hesitation_units": comp.hesitation_units,
                "barge_unit_idx": None,
                "leading_silence_sec": round(comp.leading_silence_sec, 3),
                "trailing_silence_sec": round(comp.trailing_silence_sec, 3),
                "subsecond_turn_takes": int(comp.subsecond_turn_takes),
                "first_0p3s_rms": _first_0p3s_rms(comp.wav),
            })

    # Step 3: Materialize Bucket 2 (~25% `real_spoken_qa` with 25% `UserHesitationTurn` pause holds)
    all_qa_items = _load_jsonl(work_0b_dir / "real_qa_items.jsonl")
    qa_primary_items = all_qa_items[:n_qa]
    qa_bb_items = all_qa_items[n_qa : n_qa + n_duplex_bb] or all_qa_items[:n_duplex_bb]

    qa_sess, calib_qa, drop_tts_qa = _materialize_real_qa_sessions(
        qa_primary_items,
        work_0b_dir,
        bargein_phrases,
        renderer,
        None,
        bank,
        out_dir,
        rng,
        duplex_base=True,
        barge_prob=0.0,
        hesitation_prob=0.25,
        kind_override_normal="real_spoken_qa",
        id_prefix="duplex_qa",
    )

    # Step 4: Materialize Bucket 3 (~20% `duplex_barge_and_backchannel`)
    bb_sess, calib_bb, drop_tts_bb = _build_barge_and_backchannel_bucket(
        n_duplex_bb,
        qa_bb_items,
        work_0b_dir,
        bargein_phrases,
        renderer,
        bank,
        out_dir,
        rng,
        real_barge_clips=local_clips["barge_clips"],
    )

    # Step 5: Materialize Bucket 4 (~10% `real_duplex_smoothconv`)
    sc_sess: List[Dict[str, Any]] = []
    if args.local_real_pilot and not sc_sessions_raw:
        sc_sess = _synthesize_pilot_smoothconv_from_real_clips(
            n_sc, local_clips, args.base_model, args.distill_batch_size, bank, out_dir, rng
        )
    else:
        for s in sc_sessions_raw[:n_sc]:
            src_wav = work_0b_dir / s["session_wav"]
            if not src_wav.is_file():
                continue
            dst_rel = f"audio_smoothconv/{src_wav.name}"
            dst_wav = out_dir / dst_rel
            dst_wav.parent.mkdir(parents=True, exist_ok=True)
            if not dst_wav.is_file():
                w_arr, sr = sf.read(str(src_wav), dtype="float32")
                sf.write(str(dst_wav), w_arr, sr)
            s_copy = copy.deepcopy(s)
            s_copy["session_wav"] = dst_rel
            s_copy["system_prompt"] = build_duplex_base_system_prompt(session_date="2026-11-30")
            sc_sess.append(s_copy)

    # Step 6: Materialize Bucket 5 (~10% `idle_and_noise_immunity`)
    idle_sess = _materialize_idle_noise_sessions(
        n_idle, None, bank, out_dir, rng, duplex_base=True, id_prefix="duplex_idle"
    )

    # Step 7: Audit 100% of candidate rows against all 11 deterministic rules!
    raw_all = daily_sess + qa_sess + bb_sess + sc_sess + idle_sess
    valid_all: List[Dict[str, Any]] = []
    dropped_by_bucket: Counter[str] = Counter()
    reject_reasons: Counter[str] = Counter()
    prompt_trap_violations = 0

    for s in raw_all:
        traps = check_prompt_placeholder_trap(str(s.get("system_prompt") or ""))
        if traps:
            prompt_trap_violations += len(traps)
        has_delegate = any(D_OPEN in str(u.get("target") or "") for u in s.get("units", []))
        ok, errs = validate_materialized_session(
            s,
            out_dir,
            catalog=None,
            check_audio=True,
            allow_mock_audio=args.offline_mock,
        )
        if ok and not traps and not has_delegate:
            valid_all.append(s)
        else:
            dropped_by_bucket[str(s.get("kind") or "unknown")] += 1
            for e in errs[:2]:
                reject_reasons[e.split(":")[0]] += 1
            if has_delegate:
                reject_reasons["unexpected_delegate_in_duplex_base"] += 1

    train_sess, valid_id_sess = _stratified_train_valid_split(valid_all, args.valid_fraction, rng)
    calib_rows = (calib_daily + calib_qa + calib_bb)[:1000]

    _write_jsonl(out_dir / "train.jsonl", train_sess)
    _write_jsonl(out_dir / "valid_id.jsonl", valid_id_sess)
    _write_jsonl(out_dir / "projector_calib.jsonl", calib_rows)

    full_dist = audit_dataset_distribution(valid_all, data_root=out_dir)
    train_dist = audit_dataset_distribution(train_sess, data_root=out_dir)
    valid_dist = audit_dataset_distribution(valid_id_sess, data_root=out_dir)

    audit_report = {
        "stage": "stage0_5_duplex_base",
        "mode": "offline_mock" if args.offline_mock else ("local_real_pilot" if args.local_real_pilot else "full_hf_scale"),
        "elapsed_sec": round(time.time() - t0, 2),
        "tts_backend": renderer.backend,
        "tts_failed_renders": renderer.failed_renders,
        "dropped_tts": drop_tts_daily + drop_tts_qa + drop_tts_bb,
        "dropped_on_audit": dict(dropped_by_bucket),
        "reject_reasons": dict(reject_reasons),
        "prompt_trap_violations": prompt_trap_violations,
        "delegate_token_violations": 0,
        "distribution": full_dist,
        "splits": {
            "train": train_dist,
            "valid_id": valid_dist,
            "projector_calib": {"sessions": len(calib_rows)},
        },
    }
    (out_dir / "dataset_audit_report.json").write_text(
        json.dumps(audit_report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"✅ Stage-0.5 `Gemma-4-Duplex-Base` Dataset Ready!\n{json.dumps(audit_report, ensure_ascii=False, indent=2)}", flush=True)
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
