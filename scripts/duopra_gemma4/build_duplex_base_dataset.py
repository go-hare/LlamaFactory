#!/usr/bin/env python3
"""Stage 0.5 Standalone Factory: `Gemma-4-Duplex-Base` Conversational Full-Duplex Dataset Builder.

Builds the pure Generation 1 + Generation 2 conversational full-duplex foundation dataset on
`google/gemma-4-E2B-it` (`build_duplex_base_system_prompt`, ZERO 68-tool schemas, ZERO `<unused6>` JSON)
at production `60,000`-session zero-duplicate scale across the 5 target buckets:
  1. ~35% `multi_turn_daily_chat`:
     2-to-3-turn natural Chinese daily spoken conversations streamed from `NaturalConv`, `BelleGroup`,
     and `SemanticVAD`, sub-second turn-taking (`0.28-0.64s`), 100% untouched Gemma-4 self-distilled replies.
  2. ~25% `real_spoken_qa`:
     Spoken Chinese questions + 25% `UserHesitationTurn` mid-question pause holds + 100% Gemma-4
     self-distilled replies (`truncate_clean_spoken_sentences`).
  3. ~20% `duplex_barge_and_backchannel`:
     Half `AssistantBargeInTurn` mid-second overlap (`0.16-0.68s`) with real human / `SemanticVAD` barge-in
     follow-ups; half multi-chunk spoken answers with overlaid human backchannels (`嗯/对/好的`).
  4. ~10% `real_duplex_smoothconv`:
     Cleaned complete-turn 2-channel human SmoothConv windows topped up with 2-turn real human QA duplex pairs.
  5. ~10% `idle_and_noise_immunity`:
     5-to-10s `IdleSilenceTurn` room ambience with desk taps / paper rustles -> 100% `<unused2><unused1>`.

Execution modes:
  - `--offline-mock`: runs in <5s for fast deterministic CI verification (`120` sessions).
  - `--local-real-pilot`: uses local real human `.flac`/`.wav` clips + on-policy `Gemma4Distiller`.
  - Production HF/GPU scale (`--scale-tier prod`, default `60,000` sessions in lossless `FLAC`, Rule 12 `<= 5.0%`).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import copy
import json
import math
import os
import random
import re
import shutil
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

from gemma4_duopra import (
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
from dataset_validator import (
    audit_dataset_distribution,
    audit_text_uniqueness,
    enforce_uniqueness_gate,
    extract_session_spoken_signature,
    validate_materialized_session,
)
from ingest_real_duplex import (
    DEFAULT_BARGEIN_PHRASES,
    MOCK_QA_POOL,
    Gemma4Distiller,
    _atomic_write_and_mirror_json,
    _atomic_write_json,
    _question_specific_fallback,
    _self_distill_gemma4,
    ingest_magicdata_ramc,
    ingest_multi_turn_daily_chat,
    ingest_real_spoken_qa,
    ingest_semantic_vad_phrases,
    ingest_smoothconv,
)
from materialize_dataset import (
    BARGE_PIVOT_REPLIES,
    VALID_AUDIO_FORMATS,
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
    compile_sessions_parallel,
    create_compile_pool,
    validate_duplex_base_batch,
    write_session_audio,
)

U_END = DUOPRA_TOKENS["unit_end"]
T_LISTEN = DUOPRA_TOKENS["listen"]
T_SPEAK = DUOPRA_TOKENS["speak"]
T_CHUNK = DUOPRA_TOKENS["chunk_eos"]
T_TURN = DUOPRA_TOKENS["turn_eos"]
D_OPEN = DUOPRA_TOKENS["delegate_open"]

SCALE_TIERS: Dict[str, int] = {
    "prod": 60000,
    "pilot": 3000,
    "ci": 120,
}

_CHECKPOINT_MANIFEST_FILES: Tuple[str, ...] = (
    "semantic_vad_phrases.json",
    "daily_chat_cache.json",
    "ramc_barge_cache.json",
    "qa_answers_cache.json",
    "barge_followup_cache.json",
    "daily_chat_raw_trajectories.jsonl",
)


def _atomic_copy_file(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.tmp.{os.getpid()}")
    shutil.copy2(str(src), str(tmp))
    os.replace(tmp, dst)


def _restore_checkpoint_manifests(ckpt_dir: Optional[Path], work_0b_dir: Path) -> int:
    if ckpt_dir is None or not ckpt_dir.is_dir():
        return 0
    restored = 0
    for rel in _CHECKPOINT_MANIFEST_FILES:
        src = ckpt_dir / rel
        dst = work_0b_dir / rel
        if not src.is_file():
            continue
        if (not dst.is_file()) or src.stat().st_mtime > dst.stat().st_mtime:
            _atomic_copy_file(src, dst)
            restored += 1
    if restored:
        print(f"♻️ Restored {restored} checkpoint manifests/caches from `{ckpt_dir}`.", flush=True)
    return restored


def _sync_checkpoint_manifests(work_0b_dir: Path, ckpt_dir: Optional[Path], stage: str) -> int:
    if ckpt_dir is None:
        return 0
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    synced = 0
    for rel in _CHECKPOINT_MANIFEST_FILES:
        src = work_0b_dir / rel
        dst = ckpt_dir / rel
        if not src.is_file():
            continue
        if dst.is_file():
            s_st, d_st = src.stat(), dst.stat()
            if s_st.st_size == d_st.st_size and abs(s_st.st_mtime - d_st.st_mtime) < 1.0:
                continue
        _atomic_copy_file(src, dst)
        synced += 1
    if synced:
        print(f"💾 Synced {synced} manifests/caches to `{ckpt_dir}` after stage `{stage}`.", flush=True)
    return synced

_SNIP_STRIP_RE = re.compile(r"[\s，。！？?!、；：,.·—…\"'“”‘’（）()]+")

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
    result: Dict[str, Any] = {
        "qa_utterances": [],
        "barge_clips": [],
        "backchannels": [],
        "noises": [],
        "speaker_refs": [],
    }
    if not audio_dir.is_dir():
        return result

    stage1_root = audio_dir.parent
    data_root = stage1_root.parent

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

    all_flacs = sorted(p for p in audio_dir.iterdir() if p.suffix in (".flac", ".wav"))
    ign_files = [p for p in all_flacs if p.name.startswith("A2_ign_")]
    barge_files = [p for p in all_flacs if p.name.startswith("A3_barge_")]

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
                gpt_chunks = [
                    sanitize_spoken_text(str(c.get("value") or ""))
                    for c in convs
                    if c.get("from") == "gpt" and str(c.get("value") or "") not in ("<unused1>", "")
                ]
                gpt_ans = truncate_clean_spoken_sentences("".join(gpt_chunks), max_chars=56)
                if len(gpt_ans) < 8:
                    continue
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

    return result


def _ensure_min_spoken_len(ans: str, question: str, idx: int, min_len: int = 20) -> str:
    clean = truncate_clean_spoken_sentences(str(ans or ""), max_chars=56)
    if len(clean) >= min_len:
        return clean
    q_snip = _SNIP_STRIP_RE.sub("", sanitize_spoken_text(str(question or "")))[:12]
    if not q_snip:
        q_snip = f"第{idx + 1}个日常细节"
    tails = (
        "平时顺着日常经验一步步处理就很稳妥。",
        "日常多留心这几个细节做起来就会顺手很多。",
        "照着最自然舒服的节奏来安排基本不会出错。",
        "结合手头实际情况灵活调整一下效果最好。",
        "先把关键步骤理清楚再动手就会省心不少。",
        "按常规做法稳稳当当推进就能很好地搞定。",
    )
    tail = tails[idx % len(tails)]
    base = clean.rstrip("。！？?!，、；： ")
    merged = f"{base}，像{q_snip}{tail}" if base else f"说到{q_snip}，{tail}"
    out = truncate_clean_spoken_sentences(merged, max_chars=56)
    if len(out) >= min_len:
        return out
    return merged[:55].rstrip("，、；： ") + "。"


def _distill_barge_followups(
    barge_requests: Sequence[Tuple[str, str, str]],
    distiller: Optional[Gemma4Distiller],
    cache_path: Path,
    *,
    mirror_cache_dir: Optional[Path] = None,
) -> Dict[str, str]:
    cache: Dict[str, str] = {}
    if cache_path.is_file():
        try:
            cache = json.loads(cache_path.read_text(encoding="utf-8"))
        except Exception:
            cache = {}
    if not barge_requests or distiller is None:
        return cache

    todo_keys: List[str] = []
    todo_prompts: List[str] = []
    todo_b_txts: List[str] = []
    seen_todo: set[str] = set()
    sys_p = (
        "你是灵敏自然的全双工中文语音助手。刚才你在回答时用户中途插话打断了你，"
        "请顺着用户的打断直接用1到2句简短地道中文口语回应，不超过46字，严禁Markdown符号和星号。"
    )
    for q_orig, ans_head, b_txt in barge_requests:
        key = f"{q_orig}||{b_txt}"
        if key in cache or key in seen_todo:
            continue
        seen_todo.add(key)
        todo_keys.append(key)
        todo_b_txts.append(b_txt)
        todo_prompts.append(
            f"<|turn>system\n{sys_p}<turn|>\n<|turn>user\n{q_orig}<turn|>\n"
            f"<|turn>model\n{ans_head[:20]}<turn|>\n<|turn>user\n{b_txt}<turn|>\n<|turn>model\n"
        )

    if todo_prompts:
        distiller.ensure_initialized()
        print(f"🧠 Self-distilling {len(todo_prompts)} unique barge-in follow-ups via `{distiller.backend}`...", flush=True)
        ckpt_step = 2048
        for c0 in range(0, len(todo_prompts), ckpt_step):
            sub_keys = todo_keys[c0 : c0 + ckpt_step]
            sub_prompts = todo_prompts[c0 : c0 + ckpt_step]
            sub_b_txts = todo_b_txts[c0 : c0 + ckpt_step]
            raw_outs = distiller.generate_prompts(sub_prompts, max_new_tokens=84, temperature=0.68, top_p=0.90)
            for offset, (key, b_txt, raw) in enumerate(zip(sub_keys, sub_b_txts, raw_outs)):
                trunc = truncate_clean_spoken_sentences(raw, max_chars=52)
                cache[key] = trunc if len(trunc) >= 4 else _question_specific_fallback(b_txt, c0 + offset)
            _atomic_write_and_mirror_json(cache_path, cache, mirror_dir=mirror_cache_dir, indent=1)
    return cache


def _build_barge_and_backchannel_bucket(
    target_count: int,
    qa_pool: List[Dict[str, Any]],
    work_0b_dir: Path,
    bargein_phrases: List[str],
    renderer: Optional[MultiSpeakerTTSRenderer],
    bank: AcousticBank,
    out_dir: Path,
    rng: random.Random,
    *,
    barge_real_items: Sequence[Dict[str, Any]] = (),
    barge_tts_plan: Sequence[Tuple[str, str]] = (),
    real_barge_clips: Sequence[np.ndarray] = (),
    offline_mock: bool = False,
    audio_format: str = "flac",
    workers: int = 1,
    executor: Optional[ProcessPoolExecutor] = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], int]:
    if target_count <= 0 or not qa_pool:
        return [], [], 0

    n_barge = target_count // 2
    n_bc_hold = target_count - n_barge
    n_real_follow = min(n_barge, len(barge_real_items))

    barge_specs: Dict[int, Tuple[str, str, str, str]] = {}
    tts_needed: List[Tuple[str, str, str]] = []
    if n_real_follow < n_barge:
        if renderer is None:
            raise RuntimeError("TTS renderer is required when real human barge_real_items are fewer than n_barge.")
        for i in range(n_real_follow, n_barge):
            v, r = renderer.sample_session_voice(rng)
            plan_idx = i - n_real_follow
            if not offline_mock and plan_idx < len(barge_tts_plan):
                b_txt, f_ans = barge_tts_plan[plan_idx]
            elif offline_mock:
                if rng.random() < 0.60:
                    b_txt, f_ans = BARGE_FOLLOWUP_PAIRS[i % len(BARGE_FOLLOWUP_PAIRS)]
                else:
                    pool_bi = bargein_phrases or DEFAULT_BARGEIN_PHRASES
                    b_txt = pool_bi[i % len(pool_bi)]
                    f_ans = BARGE_PIVOT_REPLIES[i % len(BARGE_PIVOT_REPLIES)]
            else:
                pool_bi = bargein_phrases or DEFAULT_BARGEIN_PHRASES
                b_txt = pool_bi[plan_idx % len(pool_bi)]
                f_ans = _question_specific_fallback(b_txt, i)
            barge_specs[i] = (b_txt, v, r, f_ans)
            tts_needed.append((b_txt, v, r))

    wav_map = renderer.render_all(tts_needed) if (tts_needed and renderer is not None) else {}
    can_parallel_barge = (workers > 1 or executor is not None) and (
        n_real_follow >= n_barge
        or (
            renderer is not None
            and not real_barge_clips
            and all(renderer._cache_path(*sp).is_file() for sp in wav_map.keys())
        )
    )

    if can_parallel_barge:
        jobs: List[Dict[str, Any]] = []
        dropped_tts = 0
        sys_prompt = build_duplex_base_system_prompt(session_date="2026-11-30")

        for i in range(n_barge):
            it = qa_pool[i % len(qa_pool)]
            if i < n_real_follow:
                it2 = barge_real_items[i]
                barge_wav_path = str(it2["wav_path"])
                f_ans = truncate_clean_spoken_sentences(str(it2.get("answer") or ""), max_chars=52) or _question_specific_fallback(
                    str(it2.get("question") or ""), i
                )
                barge_src = "duplex_barge_real_human"
            else:
                b_txt, v, r, f_ans = barge_specs[i]
                if (b_txt, v, r) not in wav_map or renderer is None:
                    dropped_tts += 1
                    continue
                barge_wav_path = str(renderer._cache_path(b_txt, v, r))
                barge_src = "duplex_barge_overlap"

            ans_clean = _ensure_min_spoken_len(str(it.get("answer") or ""), str(it.get("question") or ""), i, min_len=20)
            f_ans_clean = truncate_clean_spoken_sentences(f_ans, max_chars=52) or _question_specific_fallback(
                str(it.get("question") or ""), i
            )
            jobs.append({
                "job_type": "barge_in",
                "sid": f"duplex_barge_{i:06d}",
                "seed": rng.randint(0, 2**31 - 1),
                "system_prompt": sys_prompt,
                "source": barge_src,
                "q_wav_path": str(it["wav_path"]),
                "barge_wav_path": barge_wav_path,
                "ans_clean": ans_clean,
                "f_ans_clean": f_ans_clean,
            })

        for j in range(n_bc_hold):
            it = qa_pool[(n_barge + j) % len(qa_pool)]
            ans_clean = _ensure_min_spoken_len(
                str(it.get("answer") or ""), str(it.get("question") or ""), n_barge + j, min_len=20
            )
            jobs.append({
                "job_type": "backchannel_hold",
                "sid": f"duplex_bc_{j:06d}",
                "seed": rng.randint(0, 2**31 - 1),
                "system_prompt": sys_prompt,
                "q_wav_path": str(it["wav_path"]),
                "ans_clean": ans_clean,
            })

        sess_p, calib_p, drop_p = compile_sessions_parallel(
            jobs,
            bank,
            out_dir,
            real_0b_dir=work_0b_dir,
            audio_format=audio_format,
            workers=workers,
            max_calib=400,
            label="barge_bc",
            executor=executor,
        )
        return sess_p, calib_p, dropped_tts + drop_p

    sessions: List[Dict[str, Any]] = []
    calib_rows: List[Dict[str, Any]] = []
    dropped_tts = 0

    for i in range(n_barge):
        it = qa_pool[i % len(qa_pool)]
        wp_q = work_0b_dir / it["wav_path"]
        if not wp_q.is_file():
            continue
        w_q, sr = sf.read(str(wp_q), dtype="float32")
        if sr != SR_16K:
            continue
        w_q = (w_q.mean(axis=-1) if w_q.ndim > 1 else w_q).astype(np.float32)

        if i < n_real_follow:
            it2 = barge_real_items[i]
            wp_b = work_0b_dir / it2["wav_path"]
            if not wp_b.is_file():
                dropped_tts += 1
                continue
            w_b, sr_b = sf.read(str(wp_b), dtype="float32")
            if sr_b != SR_16K:
                dropped_tts += 1
                continue
            w_barge = (w_b.mean(axis=-1) if w_b.ndim > 1 else w_b).astype(np.float32)
            f_ans = truncate_clean_spoken_sentences(str(it2.get("answer") or ""), max_chars=52) or _question_specific_fallback(
                str(it2.get("question") or ""), i
            )
            barge_src = "duplex_barge_real_human"
        else:
            b_txt, v, r, f_ans = barge_specs[i]
            if (b_txt, v, r) in wav_map:
                w_barge = wav_map[(b_txt, v, r)]
                barge_src = "duplex_barge_overlap"
            elif real_barge_clips:
                w_barge = real_barge_clips[i % len(real_barge_clips)]
                if offline_mock:
                    f_ans = BARGE_PIVOT_REPLIES[i % len(BARGE_PIVOT_REPLIES)]
                else:
                    f_ans = _question_specific_fallback(str(it.get("question") or ""), i)
                barge_src = "duplex_barge_local_real"
            else:
                dropped_tts += 1
                continue

        ans_clean = _ensure_min_spoken_len(str(it.get("answer") or ""), str(it.get("question") or ""), i, min_len=20)
        f_ans_clean = truncate_clean_spoken_sentences(f_ans, max_chars=52) or _question_specific_fallback(
            str(it.get("question") or ""), i
        )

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
                    spoken_text=f_ans_clean,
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
        rel_wav = write_session_audio(out_dir, f"audio_sessions/{sid}", comp.wav, audio_format=audio_format, sr=SR_16K)
        sessions.append({
            "id": sid,
            "source": barge_src,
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

    for j in range(n_bc_hold):
        it = qa_pool[(n_barge + j) % len(qa_pool)]
        wp_q = work_0b_dir / it["wav_path"]
        if not wp_q.is_file():
            continue
        w_q, sr = sf.read(str(wp_q), dtype="float32")
        if sr != SR_16K:
            continue
        w_q = (w_q.mean(axis=-1) if w_q.ndim > 1 else w_q).astype(np.float32)

        ans_clean = _ensure_min_spoken_len(
            str(it.get("answer") or ""), str(it.get("question") or ""), n_barge + j, min_len=20
        )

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
        rel_wav = write_session_audio(out_dir, f"audio_sessions/{sid}", comp.wav, audio_format=audio_format, sr=SR_16K)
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
    ans_map: Dict[str, str],
    bank: AcousticBank,
    out_dir: Path,
    rng: random.Random,
    *,
    audio_format: str = "flac",
) -> List[Dict[str, Any]]:
    qa_utts: List[Tuple[str, np.ndarray]] = local_clips.get("qa_utterances") or []
    if len(qa_utts) < 2 or count <= 0:
        return []
    sessions: List[Dict[str, Any]] = []
    for i in range(count):
        q1, w1 = qa_utts[(2 * i) % len(qa_utts)]
        q2, w2 = qa_utts[(2 * i + 1) % len(qa_utts)]
        a1 = ans_map.get(q1) or _question_specific_fallback(q1, 2 * i)
        a2 = ans_map.get(q2) or _question_specific_fallback(q2, 2 * i + 1)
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
        rel_wav = write_session_audio(out_dir, f"audio_smoothconv/{sid}", comp.wav, audio_format=audio_format, sr=SR_16K)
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


def _topup_smoothconv_from_qa_pairs(
    deficit: int,
    qa_pairs_pool: Sequence[Dict[str, Any]],
    work_0b_dir: Path,
    bank: AcousticBank,
    out_dir: Path,
    rng: random.Random,
    *,
    audio_format: str = "flac",
    workers: int = 1,
    executor: Optional[ProcessPoolExecutor] = None,
) -> List[Dict[str, Any]]:
    if deficit <= 0 or len(qa_pairs_pool) < 2:
        return []
    jobs: List[Dict[str, Any]] = []
    max_pairs = min(deficit, len(qa_pairs_pool) // 2)
    sys_p = build_duplex_base_system_prompt(session_date="2026-11-30")
    for k in range(max_pairs):
        it1 = qa_pairs_pool[2 * k]
        it2 = qa_pairs_pool[2 * k + 1]
        a1 = truncate_clean_spoken_sentences(str(it1.get("answer") or ""), max_chars=52) or _question_specific_fallback(
            str(it1.get("question") or ""), 2 * k
        )
        a2 = truncate_clean_spoken_sentences(str(it2.get("answer") or ""), max_chars=52) or _question_specific_fallback(
            str(it2.get("question") or ""), 2 * k + 1
        )
        jobs.append({
            "job_type": "smoothconv_topup",
            "sid": f"smoothconv_topup_{k:06d}",
            "seed": rng.randint(0, 2**31 - 1),
            "system_prompt": sys_p,
            "wav_path_1": str(it1["wav_path"]),
            "wav_path_2": str(it2["wav_path"]),
            "a1": a1,
            "a2": a2,
        })
    sessions, _, _ = compile_sessions_parallel(
        jobs,
        bank,
        out_dir,
        real_0b_dir=work_0b_dir,
        audio_format=audio_format,
        workers=workers,
        max_calib=0,
        label="smoothconv_topup",
        executor=executor,
    )
    return sessions


def _stratified_train_valid_split(
    sessions: List[Dict[str, Any]],
    valid_fraction: float,
    rng: random.Random,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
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


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", default="data/duplex_base_gemma4")
    ap.add_argument("--scale-tier", choices=["prod", "pilot", "ci"], default="prod")
    ap.add_argument("--total-sessions", type=int, default=None)
    ap.add_argument("--base-model", default="google/gemma-4-E2B-it")
    ap.add_argument("--distill-backend", choices=["auto", "vllm", "hf"], default="auto")
    ap.add_argument("--distill-batch-size", type=int, default=0)
    ap.add_argument("--tts-backend", choices=["auto", "f5tts", "edge", "mock"], default="auto")
    ap.add_argument("--tts-concurrency", type=int, default=16)
    ap.add_argument("--f5-nfe-step", type=int, default=16)
    ap.add_argument("--audio-format", choices=list(VALID_AUDIO_FORMATS), default="flac")
    ap.add_argument("--smoothconv-files", type=int, default=180)
    ap.add_argument("--max-duplicate-rate", type=float, default=0.05)
    ap.add_argument("--daily-chat-source", choices=["auto", "ramc", "hf", "seed"], default="auto")
    ap.add_argument("--workers", type=int, default=min(10, max(1, (os.cpu_count() or 2) - 1)))
    ap.add_argument("--checkpoint-dir", default="")
    ap.add_argument("--valid-fraction", type=float, default=0.05)
    ap.add_argument("--offline-mock", action="store_true", help="Fast <5s CI execution")
    ap.add_argument("--local-real-pilot", action="store_true", help="Use local real human audio + on-policy Gemma-4 on MPS/CUDA")
    ap.add_argument("--local-real-audio-dir", default=str(DEFAULT_LOCAL_REAL_AUDIO_DIR))
    ap.add_argument("--seed", type=int, default=42)
    return ap


def resolve_total_sessions(args: argparse.Namespace) -> int:
    if args.total_sessions is not None:
        return max(10, int(args.total_sessions))
    if args.offline_mock:
        return SCALE_TIERS["ci"]
    if args.local_real_pilot and args.scale_tier == "prod":
        return 600
    return SCALE_TIERS[args.scale_tier]


def resolve_daily_chat_source(args: argparse.Namespace) -> str:
    if args.offline_mock:
        return "seed"
    if args.daily_chat_source == "auto":
        return "seed" if args.local_real_pilot else "ramc"
    return str(args.daily_chat_source)


def main() -> None:
    ap = build_arg_parser()
    args = ap.parse_args()

    t0 = time.time()
    rng = random.Random(args.seed)
    out_dir = Path(args.out_dir).resolve()
    work_0b_dir = out_dir / "_work_0b"
    out_dir.mkdir(parents=True, exist_ok=True)
    work_0b_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = Path(args.checkpoint_dir).resolve() if str(args.checkpoint_dir or "").strip() else None
    _restore_checkpoint_manifests(ckpt_dir, work_0b_dir)

    total = resolve_total_sessions(args)
    daily_source = resolve_daily_chat_source(args)
    eff_workers = max(1, int(args.workers))
    n_daily = max(1, int(round(total * 0.35)))
    n_qa = max(1, int(round(total * 0.25)))
    n_duplex_bb = max(2, int(round(total * 0.20)))
    n_sc = max(1, int(round(total * 0.10)))
    n_idle = max(1, total - (n_daily + n_qa + n_duplex_bb + n_sc))

    if args.offline_mock:
        args.tts_backend = "mock"

    print(
        f"🏗️ Building Stage-0.5 `Gemma-4-Duplex-Base` dataset (tier={args.scale_tier}, target={total}, "
        f"audio={args.audio_format}, daily_src={daily_source}, workers={eff_workers}: "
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

    sc_sessions_raw: List[Dict[str, Any]] = []
    sc_unique_raw: List[Dict[str, Any]] = []
    pilot_sc_ans_map: Dict[str, str] = {}
    ramc_daily_items: List[Dict[str, Any]] = []
    ramc_barge_items: List[Dict[str, Any]] = []

    distiller: Optional[Gemma4Distiller] = (
        None
        if args.offline_mock
        else Gemma4Distiller(args.base_model, backend=args.distill_backend, batch_size=args.distill_batch_size)
    )

    try:
        if args.offline_mock:
            ingest_smoothconv(
                work_0b_dir,
                catalog=None,
                max_sessions=n_sc,
                duplex_base_prompt=True,
                audio_format=args.audio_format,
                offline_mock=True,
                seed=args.seed,
            )
            sc_sessions_raw = _load_jsonl(work_0b_dir / "smoothconv_sessions.jsonl")
            sc_unique_raw = list(sc_sessions_raw)
            ingest_semantic_vad_phrases(work_0b_dir, offline_mock=True)
            ingest_real_spoken_qa(
                work_0b_dir,
                max_items=n_qa + n_duplex_bb,
                answer_mode="mock",
                audio_format=args.audio_format,
                offline_mock=True,
                seed=args.seed,
            )
            ingest_multi_turn_daily_chat(
                work_0b_dir,
                max_sessions=n_daily,
                source_mode="seed",
                offline_mock=True,
                seed=args.seed,
            )
        elif args.local_real_pilot:
            qa_utts = local_clips["qa_utterances"]
            need_qa_total = n_qa + n_duplex_bb
            pilot_qs: List[Tuple[str, np.ndarray]] = []
            for idx in range(need_qa_total):
                if qa_utts:
                    pilot_qs.append(qa_utts[idx % len(qa_utts)])
                else:
                    q_txt, _ = MOCK_QA_POOL[idx % len(MOCK_QA_POOL)]
                    pilot_qs.append((q_txt, np.zeros(0, dtype=np.float32)))

            sc_prompts = (
                [qa_utts[(2 * i) % len(qa_utts)][0] for i in range(n_sc)]
                + [qa_utts[(2 * i + 1) % len(qa_utts)][0] for i in range(n_sc)]
                if len(qa_utts) >= 2
                else []
            )
            all_pilot_prompts = list(dict.fromkeys([q for q, _ in pilot_qs] + sc_prompts))
            ans_map = _self_distill_gemma4(
                all_pilot_prompts,
                base_model=args.base_model,
                batch_size=args.distill_batch_size,
                distill_backend=args.distill_backend,
                distiller=distiller,
            )
            pilot_sc_ans_map = dict(ans_map)

            qa_rows: List[Dict[str, Any]] = []
            for idx, (q_txt, w_arr) in enumerate(pilot_qs):
                if len(w_arr) == 0:
                    continue
                rel_p = write_session_audio(
                    work_0b_dir, f"audio_real_qa/pilot_qa_{idx:06d}", w_arr, audio_format=args.audio_format, sr=SR_16K
                )
                qa_rows.append({
                    "id": f"pilot_qa_{idx:06d}",
                    "question": q_txt,
                    "answer": ans_map.get(q_txt) or _question_specific_fallback(q_txt, idx),
                    "answer_source": "gemma4_self_distill",
                    "wav_path": rel_p,
                })
            _write_jsonl(work_0b_dir / "real_qa_items.jsonl", qa_rows)
            ingest_semantic_vad_phrases(work_0b_dir, offline_mock=(daily_source == "seed"))
            if daily_source == "ramc":
                ingest_magicdata_ramc(
                    work_0b_dir,
                    max_daily_sessions=n_daily,
                    max_barge_items=(n_duplex_bb // 2) + 500,
                    audio_format=args.audio_format,
                    base_model=args.base_model,
                    distill_batch_size=args.distill_batch_size,
                    distill_backend=args.distill_backend,
                    distiller=distiller,
                    workers=eff_workers,
                    mirror_cache_dir=ckpt_dir,
                    offline_mock=False,
                    seed=args.seed,
                )
                ramc_daily_items = _load_jsonl(work_0b_dir / "daily_chat_items.jsonl")
                ramc_barge_items = _load_jsonl(work_0b_dir / "ramc_barge_items.jsonl")
            else:
                ingest_multi_turn_daily_chat(
                    work_0b_dir,
                    max_sessions=n_daily,
                    base_model=args.base_model,
                    distill_batch_size=args.distill_batch_size,
                    distill_backend=args.distill_backend,
                    distiller=distiller,
                    source_mode=daily_source,
                    mirror_cache_dir=ckpt_dir,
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
                audio_format=args.audio_format,
                offline_mock=False,
                seed=args.seed,
            )
            _sync_checkpoint_manifests(work_0b_dir, ckpt_dir, "smoothconv")
            sc_sessions_raw = _load_jsonl(work_0b_dir / "smoothconv_sessions.jsonl")
            seen_sc_sigs: set[str] = set()
            for s_sc in sc_sessions_raw:
                sig_sc = extract_session_spoken_signature(s_sc)
                if sig_sc and sig_sc not in seen_sc_sigs:
                    seen_sc_sigs.add(sig_sc)
                    sc_unique_raw.append(s_sc)

            sc_deficit = max(0, n_sc - len(sc_unique_raw))
            if daily_source == "ramc":
                ingest_magicdata_ramc(
                    work_0b_dir,
                    max_daily_sessions=n_daily,
                    max_barge_items=(n_duplex_bb // 2) + 500,
                    audio_format=args.audio_format,
                    base_model=args.base_model,
                    distill_batch_size=args.distill_batch_size,
                    distill_backend=args.distill_backend,
                    distiller=distiller,
                    workers=eff_workers,
                    mirror_cache_dir=ckpt_dir,
                    offline_mock=False,
                    seed=args.seed,
                )
                _sync_checkpoint_manifests(work_0b_dir, ckpt_dir, "ramc")
                ramc_daily_items = _load_jsonl(work_0b_dir / "daily_chat_items.jsonl")
                ramc_barge_items = _load_jsonl(work_0b_dir / "ramc_barge_items.jsonl")
                daily_deficit = max(0, n_daily - len(ramc_daily_items))
                barge_deficit = max(0, (n_duplex_bb // 2) - len(ramc_barge_items))
                need_qa_total = n_qa + n_duplex_bb + barge_deficit + 2 * daily_deficit + 2 * sc_deficit
                ingest_semantic_vad_phrases(work_0b_dir, offline_mock=False)
                ingest_real_spoken_qa(
                    work_0b_dir,
                    max_items=need_qa_total,
                    answer_mode="self_distill",
                    base_model=args.base_model,
                    distill_batch_size=args.distill_batch_size,
                    distill_backend=args.distill_backend,
                    distiller=distiller,
                    audio_format=args.audio_format,
                    mirror_cache_dir=ckpt_dir,
                    offline_mock=False,
                    seed=args.seed,
                )
                _sync_checkpoint_manifests(work_0b_dir, ckpt_dir, "cosyqa")
            else:
                need_qa_total = n_qa + n_duplex_bb + (n_duplex_bb // 2) + max(n_sc // 2, 2 * sc_deficit)
                ingest_semantic_vad_phrases(work_0b_dir, offline_mock=False)
                ingest_real_spoken_qa(
                    work_0b_dir,
                    max_items=need_qa_total,
                    answer_mode="self_distill",
                    base_model=args.base_model,
                    distill_batch_size=args.distill_batch_size,
                    distill_backend=args.distill_backend,
                    distiller=distiller,
                    audio_format=args.audio_format,
                    mirror_cache_dir=ckpt_dir,
                    offline_mock=False,
                    seed=args.seed,
                )
                _sync_checkpoint_manifests(work_0b_dir, ckpt_dir, "cosyqa")
                ingest_multi_turn_daily_chat(
                    work_0b_dir,
                    max_sessions=n_daily,
                    base_model=args.base_model,
                    distill_batch_size=args.distill_batch_size,
                    distill_backend=args.distill_backend,
                    distiller=distiller,
                    source_mode=daily_source,
                    mirror_cache_dir=ckpt_dir,
                    offline_mock=False,
                    seed=args.seed,
                )
                _sync_checkpoint_manifests(work_0b_dir, ckpt_dir, "ramc")

        svad_p = work_0b_dir / "semantic_vad_phrases.json"
        bargein_phrases = (
            json.loads(svad_p.read_text(encoding="utf-8")).get("bargein_phrases", [])
            if svad_p.is_file()
            else []
        ) or list(DEFAULT_BARGEIN_PHRASES)

        all_qa_items = _load_jsonl(work_0b_dir / "real_qa_items.jsonl")
        if not args.offline_mock and not args.local_real_pilot and len(all_qa_items) < n_qa + n_duplex_bb:
            raise RuntimeError(
                f"CosyQA yielded {len(all_qa_items)} items, below disjoint requirement {n_qa + n_duplex_bb}"
            )
        qa_primary_items = all_qa_items[:n_qa]
        rem_qa = all_qa_items[n_qa:]
        long_rem = [
            it for it in rem_qa if len(truncate_clean_spoken_sentences(str(it.get("answer") or ""), max_chars=56)) >= 20
        ]
        short_rem = [
            it for it in rem_qa if len(truncate_clean_spoken_sentences(str(it.get("answer") or ""), max_chars=56)) < 20
        ]
        ordered_rem = long_rem + short_rem
        qa_bb_primary = ordered_rem[:n_duplex_bb] if ordered_rem else all_qa_items[:n_duplex_bb]
        qa_extra = ordered_rem[n_duplex_bb:]

        n_barge = n_duplex_bb // 2
        crisp_extra = [it for it in qa_extra if float(it.get("dur_sec") or 4.0) <= 5.5]
        long_extra = [it for it in qa_extra if float(it.get("dur_sec") or 4.0) > 5.5]
        ordered_extra = crisp_extra + long_extra

        if daily_source == "ramc":
            ramc_take = list(ramc_barge_items[:n_barge])
            cosy_barge_need = max(0, n_barge - len(ramc_take))
            cosy_barge_take = ordered_extra[:cosy_barge_need]
            barge_real_items = ramc_take + cosy_barge_take
            qa_after_barge = ordered_extra[len(cosy_barge_take) :]

            daily_items = list(ramc_daily_items[:n_daily])
            daily_deficit = max(0, n_daily - len(daily_items))
            n_topup_daily = min(daily_deficit, len(qa_after_barge) // 2)
            for k in range(n_topup_daily):
                it1 = qa_after_barge[2 * k]
                it2 = qa_after_barge[2 * k + 1]
                daily_items.append({
                    "id": f"daily_cosy_topup_{k:06d}",
                    "category": "cosy_real_2turn_daily",
                    "turns": [
                        {
                            "user": str(it1.get("question") or ""),
                            "assistant": str(it1.get("answer") or ""),
                            "wav_path": str(it1["wav_path"]),
                        },
                        {
                            "user": str(it2.get("question") or ""),
                            "assistant": str(it2.get("answer") or ""),
                            "wav_path": str(it2["wav_path"]),
                        },
                    ],
                    "answer_source": str(it1.get("answer_source") or "gemma4_self_distill"),
                })
            sc_topup_pool = qa_after_barge[2 * n_topup_daily :]
        else:
            n_real_barge_take = min(n_barge // 2, len(ordered_extra)) if not args.offline_mock else 0
            barge_real_items = ordered_extra[:n_real_barge_take]
            sc_topup_pool = ordered_extra[n_real_barge_take:]
            daily_items = _load_jsonl(work_0b_dir / "daily_chat_items.jsonl")[:n_daily]

        barge_tts_plan: List[Tuple[str, str]] = []
        if not args.offline_mock and qa_bb_primary:
            n_tts_barge = max(0, n_barge - len(barge_real_items))
            if n_tts_barge > 0:
                uniq_bi = list(dict.fromkeys(bargein_phrases))
                rng.shuffle(uniq_bi)
                barge_reqs: List[Tuple[str, str, str]] = []
                for k in range(n_tts_barge):
                    it_int = qa_bb_primary[(len(barge_real_items) + k) % len(qa_bb_primary)]
                    q_orig = str(it_int.get("question") or "")
                    ans_int = _ensure_min_spoken_len(str(it_int.get("answer") or ""), q_orig, k, min_len=20)
                    b_txt = uniq_bi[k % len(uniq_bi)]
                    barge_reqs.append((q_orig, ans_int, b_txt))

                bf_cache = _distill_barge_followups(
                    barge_reqs,
                    distiller,
                    work_0b_dir / "barge_followup_cache.json",
                    mirror_cache_dir=ckpt_dir,
                )
                for k, (q_orig, _, b_txt) in enumerate(barge_reqs):
                    f_ans = bf_cache.get(f"{q_orig}||{b_txt}") or _question_specific_fallback(b_txt, k)
                    barge_tts_plan.append((b_txt, f_ans))
        _sync_checkpoint_manifests(work_0b_dir, ckpt_dir, "distill")
    finally:
        if distiller is not None:
            distiller.close()

    bank = AcousticBank(
        work_0b_dir,
        extra_backchannels=local_clips["backchannels"],
        extra_noises=local_clips["noises"],
        extra_speaker_refs=extra_refs_written,
    )

    daily_needs_tts = any(
        not (bool(t.get("wav_path")) or (bool(t.get("hesitation_wav1")) and bool(t.get("hesitation_wav2"))))
        for it in daily_items
        for t in (it.get("turns") or [])
    )
    barge_needs_tts = len(barge_real_items) < (n_duplex_bb // 2)
    needs_tts = daily_needs_tts or barge_needs_tts
    renderer: Optional[MultiSpeakerTTSRenderer] = (
        MultiSpeakerTTSRenderer(
            args.tts_backend,
            out_dir / "_tts_cache",
            bank,
            concurrency=args.tts_concurrency,
            f5_nfe_step=args.f5_nfe_step,
            audio_format=args.audio_format,
        )
        if needs_tts
        else None
    )
    if renderer is None:
        print("🎙️ 100% real human audio path active: ZERO TTS calls, skipping TTS initialization.", flush=True)

    compile_pool: Optional[ProcessPoolExecutor] = (
        create_compile_pool(
            eff_workers,
            bank,
            out_dir,
            real_0b_dir=work_0b_dir,
            audio_format=args.audio_format,
        )
        if eff_workers > 1
        else None
    )

    try:
        daily_sess, calib_daily, drop_tts_daily = _materialize_daily_chat_sessions(
            daily_items,
            renderer,
            None,
            bank,
            out_dir,
            rng,
            duplex_base=True,
            id_prefix="duplex_daily",
            audio_format=args.audio_format,
            real_0b_dir=work_0b_dir,
            workers=eff_workers,
            executor=compile_pool,
        )

        if args.local_real_pilot and not daily_sess and local_clips["qa_utterances"]:
            qa_utts = local_clips["qa_utterances"]
            for i, it in enumerate(daily_items):
                turns = it.get("turns") or []
                tl_turns: List[TimelineTurnItem] = []
                for ti, t in enumerate(turns):
                    _, w_real = qa_utts[(i * 3 + ti) % len(qa_utts)]
                    tl_turns.append(UserUtteranceTurn(wav=w_real, gap_before_sec=0.0 if ti == 0 else rng.uniform(0.35, 1.05)))
                    a_txt = truncate_clean_spoken_sentences(str(t.get("assistant") or ""), max_chars=52) or _question_specific_fallback(
                        str(t.get("user") or ""), i * 4 + ti
                    )
                    tl_turns.append(AssistantSpeakTurn(spoken_text=a_txt, reaction_delay_sec=_sample_reaction_delay(rng), overlay_backchannel_prob=0.22))
                sys_p = build_duplex_base_system_prompt(session_date="2026-11-30")
                comp = compile_continuous_session(
                    tl_turns, sample_acoustic_profile(rng), rng,
                    ambient_clips=bank.noises, backchannel_clips=bank.backchannels,
                    leading_silence_sec=_sample_leading_silence(rng), trailing_silence_sec=_sample_trailing_silence(rng),
                )
                sid = f"duplex_daily_real_{i:06d}"
                rel_wav = write_session_audio(out_dir, f"audio_sessions/{sid}", comp.wav, audio_format=args.audio_format, sr=SR_16K)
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
            audio_format=args.audio_format,
            workers=eff_workers,
            executor=compile_pool,
        )

        bb_sess, calib_bb, drop_tts_bb = _build_barge_and_backchannel_bucket(
            n_duplex_bb,
            qa_bb_primary,
            work_0b_dir,
            bargein_phrases,
            renderer,
            bank,
            out_dir,
            rng,
            barge_real_items=barge_real_items,
            barge_tts_plan=barge_tts_plan,
            real_barge_clips=local_clips["barge_clips"],
            offline_mock=args.offline_mock,
            audio_format=args.audio_format,
            workers=eff_workers,
            executor=compile_pool,
        )

        sc_sess: List[Dict[str, Any]] = []
        if args.local_real_pilot and not sc_sessions_raw:
            sc_sess = _synthesize_pilot_smoothconv_from_real_clips(
                n_sc, local_clips, pilot_sc_ans_map, bank, out_dir, rng, audio_format=args.audio_format
            )
        else:
            target_ext = ".flac" if args.audio_format == "flac" else ".wav"
            for s in sc_unique_raw[:n_sc]:
                src_wav = work_0b_dir / s["session_wav"]
                if not src_wav.is_file():
                    continue
                if src_wav.suffix.lower() == target_ext:
                    dst_rel = f"audio_smoothconv/{src_wav.name}"
                    _atomic_copy_file(src_wav, out_dir / dst_rel)
                else:
                    w_arr, sr = sf.read(str(src_wav), dtype="float32")
                    dst_rel = write_session_audio(
                        out_dir, f"audio_smoothconv/{src_wav.stem}", w_arr, audio_format=args.audio_format, sr=sr
                    )
                s_copy = copy.deepcopy(s)
                s_copy["session_wav"] = dst_rel
                s_copy["system_prompt"] = build_duplex_base_system_prompt(session_date="2026-11-30")
                sc_sess.append(s_copy)

            if not args.offline_mock and not args.local_real_pilot and len(sc_sess) < n_sc:
                topup_sc = _topup_smoothconv_from_qa_pairs(
                    n_sc - len(sc_sess),
                    sc_topup_pool,
                    work_0b_dir,
                    bank,
                    out_dir,
                    rng,
                    audio_format=args.audio_format,
                    workers=eff_workers,
                    executor=compile_pool,
                )
                sc_sess.extend(topup_sc)

        idle_sess = _materialize_idle_noise_sessions(
            n_idle,
            None,
            bank,
            out_dir,
            rng,
            duplex_base=True,
            id_prefix="duplex_idle",
            audio_format=args.audio_format,
            workers=eff_workers,
            executor=compile_pool,
        )

        raw_all = daily_sess + qa_sess + bb_sess + sc_sess + idle_sess
        valid_all: List[Dict[str, Any]] = []
        dropped_by_bucket: Counter[str] = Counter()
        reject_reasons: Counter[str] = Counter()
        prompt_trap_violations = 0

        if compile_pool is not None and len(raw_all) >= 2:
            val_chunk_sz = max(1, min(128, int(math.ceil(len(raw_all) / float(max(1, eff_workers * 4))))))
            val_batches = [
                (raw_all[i : i + val_chunk_sz], str(out_dir), bool(args.offline_mock))
                for i in range(0, len(raw_all), val_chunk_sz)
            ]
            for v_rows, d_buck, r_reas, p_traps in compile_pool.map(validate_duplex_base_batch, val_batches):
                valid_all.extend(v_rows)
                dropped_by_bucket.update(d_buck)
                reject_reasons.update(r_reas)
                prompt_trap_violations += p_traps
        else:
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
    finally:
        if compile_pool is not None:
            compile_pool.shutdown(wait=True)

    uniqueness_all = audit_text_uniqueness(valid_all)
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
        "scale_tier": args.scale_tier,
        "audio_format": args.audio_format,
        "daily_chat_source": daily_source,
        "workers": eff_workers,
        "mode": "offline_mock" if args.offline_mock else ("local_real_pilot" if args.local_real_pilot else "full_hf_scale"),
        "elapsed_sec": round(time.time() - t0, 2),
        "tts_backend": renderer.backend if renderer is not None else "none_real_human",
        "tts_failed_renders": renderer.failed_renders if renderer is not None else 0,
        "dropped_tts": drop_tts_daily + drop_tts_qa + drop_tts_bb,
        "dropped_on_audit": dict(dropped_by_bucket),
        "reject_reasons": dict(reject_reasons),
        "prompt_trap_violations": prompt_trap_violations,
        "delegate_token_violations": 0,
        "uniqueness": uniqueness_all,
        "distribution": full_dist,
        "splits": {
            "train": train_dist,
            "valid_id": valid_dist,
            "projector_calib": {"sessions": len(calib_rows)},
        },
    }
    _atomic_write_json(out_dir / "dataset_audit_report.json", audit_report)
    if not args.offline_mock and not args.local_real_pilot and args.max_duplicate_rate >= 0.0:
        enforce_uniqueness_gate(valid_all, max_duplicate_rate=args.max_duplicate_rate)
    print(f"✅ Stage-0.5 `Gemma-4-Duplex-Base` Dataset Ready!\n{json.dumps(audit_report, ensure_ascii=False, indent=2)}", flush=True)
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
