#!/usr/bin/env python3
"""Stage 0B: Real Chinese Full-Duplex Corpora & Real Human Acoustic Bank Ingestor.

Ingests verified open-source HuggingFace Chinese full-duplex & spoken QA corpora:
  1. `qualialabsAI/SmoothConv` (`edu_10h_2ch`, `edu_20h_2ch`, `none_edu_20h_2ch`):
     - 2-channel 16kHz real human full-duplex dialogues with expert millisecond timestamps
       and turn labels (`complete`, `incomplete`, `backchannel`, `<噪声>`)!
     - Exports:
         * `smoothconv_sessions.jsonl` + continuous 16kHz user-channel WAVs (~12-15% of total SFT)
         * `acoustic_bank/backchannels/` (real human "嗯/对/好" clips for anti-false-barge-in overlays)
         * `acoustic_bank/noises/` (real `<噪声>` 1.0s clips for negative `<|listen|>` robustness)
         * `acoustic_bank/speaker_refs/` (real 3-7s clean clips + transcripts for F5-TTS voice cloning)
  2. `JerryAGENDD/chinese_speech_cosy_audio` (77,396 real Chinese spoken QA pairs: `audio`, `transcript`, `answer`):
     - Streams real human spoken Chinese questions (`--cosy-qa-count`, default 3,800)
     - Generates concise spoken Chinese answers using `--answer-mode`:
         * `hybrid` (recommended): 50% untouched `google/gemma-4-E2B-it` self-distill + 50% local 32B teacher polish
         * `self_distill`: 100% `google/gemma-4-E2B-it` self-distill
         * `dataset`: cleaned `answer` column directly
         * `mock`: fast offline mock for local CI tests
  3. `KE-Team/SemanticVAD-Dataset` (`trainset_15000.json`):
     - Mines authentic Chinese `<打断>` (barge-in) and `<附和>` (backchannel) utterances into `semantic_vad_phrases.json`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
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

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from gemma4_duopra import (  # noqa: E402
    DUOPRA_TOKENS,
    SR_16K,
    UNIT_SAMPLES,
    DuopraCatalog,
    build_duopra_system_prompt,
    default_registry_path,
    sanitize_spoken_text,
)

U_END = DUOPRA_TOKENS["unit_end"]
T_LISTEN = DUOPRA_TOKENS["listen"]
T_SPEAK = DUOPRA_TOKENS["speak"]
T_CHUNK = DUOPRA_TOKENS["chunk_eos"]
T_TURN = DUOPRA_TOKENS["turn_eos"]

_TAG_CLEAN_RE = re.compile(r"<[^>]+>")
_ZH_CHAR_RE = re.compile(r"[\u4e00-\u9fff]")

MOCK_QA_POOL = [
    ("你好呀，你平时都能帮我干点什么呀？", "你好呀，我可以陪你聊天、查天气交通、管日程待办，复杂规划也能帮你一起整理。"),
    ("为什么天空在晴天的时候是蓝色的？", "因为阳光穿过大气层时，蓝光波长短更容易被空气分子散射开，所以天空看起来就是蓝色的。"),
    ("为什么打雷的时候总是先看到闪电再听到雷声？", "因为光速比声速快得多，闪电几乎瞬间传到眼睛，而雷声每秒只传三百多米，所以会慢几秒。"),
    ("切洋葱的时候为什么特别容易流眼泪？", "切开洋葱会释放含硫挥发物质，飘到眼睛表面遇水生成微弱刺激酸，泪腺就会分泌眼泪把它冲走。"),
    ("晚上喝了浓茶睡不着有什么好办法吗？", "别盯着手机越看越精神，可以起身喝点温水，关暗灯光做几分钟深呼吸，慢慢放松就会困了。"),
    ("煮鸡蛋怎么煮才最好剥壳还不散黄？", "冷水下锅水开后中小火煮八分钟，关火立刻捞进冰水里泡两分钟，热胀冷缩壳一剥就掉。"),
    ("猫为什么那么喜欢钻进小纸箱子里？", "纸箱四周封闭能让猫觉得安全又保暖，既方便躲着观察周围，也能缓解它们的紧张情绪。"),
    ("夏天空调开多少度最省电又舒服？", "一般设在二十六到二十七度最合适，配合微风或除湿模式，体感清爽还不容易吹得着凉。"),
    ("手冲咖啡一般用多少度的水比较合适？", "浅烘豆建议用九十到九十二度突出花果香，中深烘用八十六到八十八度，不容易冲出焦苦味。"),
    ("久坐办公脖子酸痛平时怎么缓解比较好？", "每小时起来抬头伸个懒腰，做十秒收下巴和轻柔绕肩，把电脑屏幕垫高到视线平齐效果最好。"),
]

DEFAULT_BACKCHANNEL_PHRASES = ["嗯", "嗯嗯", "对", "对对", "好的", "哦", "明白", "是的", "行"]
DEFAULT_BARGEIN_PHRASES = [
    "等一下，停一下先别说了。",
    "等等，我换个问题问你。",
    "行了行了，我知道了。",
    "先停一下，我想问另一个事。",
    "不对不对，我不是问这个。",
    "好了可以了，说重点就行。",
    "稍等一下，你刚才说慢点。",
    "先打断一下，帮我换个话题吧。",
    "明白明白，后面不用念了。",
    "停一下，我突然想起别的事了。",
    "够了够了，我已经听懂了。",
    "等会儿，我其实想问的是另一件事。",
    "好啦好啦，不用展开讲了。",
    "先别往下说，我插一句啊。",
    "哦知道了，那我换个问法吧。",
    "停一停，这个我刚才查过了。",
]

_DANGLING_TAIL_RE = re.compile(r"(的|了|和|跟|与|或|但|但是|如果|因为|所以|虽然|而且|然后|就是|具体|不|会不|能不|问|环|发|展|项|个|种|些|的呢|，|、)$")


def _resample_1d(wav: np.ndarray, orig_sr: int, target_sr: int = SR_16K) -> np.ndarray:
    arr = np.asarray(wav, dtype=np.float32)
    if orig_sr == target_sr or len(arr) == 0:
        return arr
    try:
        from scipy.signal import resample_poly
        g = math.gcd(orig_sr, target_sr)
        return resample_poly(arr, target_sr // g, orig_sr // g).astype(np.float32)
    except Exception:
        n_out = max(1, int(round(len(arr) * float(target_sr) / float(orig_sr))))
        x_old = np.linspace(0.0, 1.0, len(arr), dtype=np.float32)
        x_new = np.linspace(0.0, 1.0, n_out, dtype=np.float32)
        return np.interp(x_new, x_old, arr).astype(np.float32)


def _norm_rms(wav: np.ndarray, target: float = 0.085) -> np.ndarray:
    arr = np.asarray(wav, dtype=np.float32)
    rms = float(np.sqrt(np.mean(arr**2) + 1e-12))
    if rms < 1e-5:
        return arr
    return np.clip(arr * (target / rms), -0.96, 0.96).astype(np.float32)


def _clean_smoothconv_text(text: str) -> str:
    s = _TAG_CLEAN_RE.sub("", text or "")
    s = re.sub(r"\s+", "", s).strip()
    return sanitize_spoken_text(s)


def _split_text_evenly_across_units(text: str, n_units: int) -> List[str]:
    """Distribute a spoken segment's cleaned Chinese text proportionally across `n_units` 1s slots."""
    s = text.strip()
    if not s or n_units <= 1:
        return [s] if s else []
    per = max(1, int(math.ceil(len(s) / float(n_units))))
    out: List[str] = []
    cur = 0
    for i in range(n_units):
        if cur >= len(s):
            break
        nxt = len(s) if i == n_units - 1 else min(len(s), cur + per)
        out.append(s[cur:nxt])
        cur = nxt
    return [c for c in out if c]


def _synth_mock_wav(seed_text: str, dur_sec: float) -> np.ndarray:
    h = int(hashlib.md5(seed_text.encode("utf-8")).hexdigest()[:8], 16)
    rng = np.random.RandomState(h)
    n = max(int(0.3 * SR_16K), int(round(dur_sec * SR_16K)))
    t = np.arange(n, dtype=np.float32) / float(SR_16K)
    f0 = 145.0 + (h % 95)
    sig = 0.5 * np.sin(2 * np.pi * f0 * t) + 0.25 * np.sin(2 * np.pi * 2 * f0 * t) + 0.02 * rng.randn(n).astype(np.float32)
    env = 0.45 + 0.55 * (np.sin(2 * np.pi * 4.1 * t) ** 2)
    return _norm_rms((sig * env).astype(np.float32), 0.08)


def ingest_smoothconv(
    out_dir: Path,
    catalog: DuopraCatalog,
    *,
    max_files: int = 80,
    max_sessions: int = 1800,
    folders: Tuple[str, ...] = ("edu_10h_2ch", "edu_20h_2ch", "none_edu_20h_2ch"),
    offline_mock: bool = False,
    seed: int = 42,
) -> Dict[str, Any]:
    """Ingest `qualialabsAI/SmoothConv` 2-channel expert-annotated dialogues & real acoustic bank."""
    rng = random.Random(seed)
    bank_dir = out_dir / "acoustic_bank"
    bc_dir = bank_dir / "backchannels"
    noise_dir = bank_dir / "noises"
    ref_dir = bank_dir / "speaker_refs"
    sc_wav_dir = out_dir / "audio_smoothconv"
    for d in (bc_dir, noise_dir, ref_dir, sc_wav_dir):
        d.mkdir(parents=True, exist_ok=True)

    sessions_path = out_dir / "smoothconv_sessions.jsonl"
    bank_meta_path = bank_dir / "bank_index.json"

    bc_index: List[Dict[str, Any]] = []
    noise_index: List[str] = []
    ref_index: List[Dict[str, Any]] = []
    sessions: List[Dict[str, Any]] = []

    train_tool_names = [t["name"] for t in catalog.train_tools]

    if offline_mock:
        # Generate deterministic mock acoustic bank + 2ch rhythm sessions for instant local CI tests
        for i, ph in enumerate(DEFAULT_BACKCHANNEL_PHRASES):
            wp = bc_dir / f"bc_{i:04d}.wav"
            sf.write(str(wp), _synth_mock_wav(f"bc:{ph}", 0.45), SR_16K)
            bc_index.append({"wav_path": str(wp.relative_to(out_dir)), "text": ph})
        for i in range(12):
            wp = noise_dir / f"noise_{i:04d}.wav"
            w = (np.random.RandomState(100 + i).randn(UNIT_SAMPLES).astype(np.float32) * 0.008)
            sf.write(str(wp), w, SR_16K)
            noise_index.append(str(wp.relative_to(out_dir)))
        for i in range(10):
            wp = ref_dir / f"ref_{i:04d}.wav"
            txt = f"你好，这是第{i + 1}号测试参考说话人清晰普通话样本。"
            sf.write(str(wp), _synth_mock_wav(txt, 3.6), SR_16K)
            ref_index.append({"wav_path": str(wp.relative_to(out_dir)), "text": txt, "speaker": f"mock_spk_{i}"})

        for si in range(min(max_sessions, 24)):
            hot = rng.sample(train_tool_names, min(2, len(train_tool_names)))
            sys_p = build_duopra_system_prompt(catalog.format_initial_tools_json(hot), session_date="2026-11-30")
            # 10s mock 2ch dialogue with incomplete pause -> complete -> reply with backchannel
            n_units = 10
            wav_full = np.concatenate([
                _synth_mock_wav(f"sc_u1_{si}", 2.0),
                np.random.RandomState(si).randn(UNIT_SAMPLES).astype(np.float32) * 0.004,
                _synth_mock_wav(f"sc_u2_{si}", 2.0),
                np.random.RandomState(si + 99).randn(UNIT_SAMPLES * 5).astype(np.float32) * 0.004,
            ])[: n_units * UNIT_SAMPLES]
            # Overlay backchannel at unit 6 (while AI speaks)
            bc_w = sf.read(str(out_dir / bc_index[si % len(bc_index)]["wav_path"]), dtype="float32")[0]
            wav_full[6 * UNIT_SAMPLES : 6 * UNIT_SAMPLES + len(bc_w)] += bc_w * 0.7
            wav_full = np.clip(wav_full, -0.98, 0.98).astype(np.float32)
            rel_wav = f"audio_smoothconv/sc_{si:06d}.wav"
            sf.write(str(out_dir / rel_wav), wav_full, SR_16K)
            units = [
                {"obs": "", "target": f"{T_LISTEN}{U_END}"},
                {"obs": "", "target": f"{T_LISTEN}{U_END}"},
                {"obs": "", "target": f"{T_LISTEN}{U_END}"},  # Mid-sentence incomplete pause!
                {"obs": "", "target": f"{T_LISTEN}{U_END}"},
                {"obs": "", "target": f"{T_LISTEN}{U_END}"},
                {"obs": "", "target": f"{T_SPEAK}嗯明白了，这道题其实关键在第一步，{T_CHUNK}{U_END}"},
                {"obs": "", "target": f"{T_SPEAK}先把已知条件列清楚再代入公式，{T_CHUNK}{U_END}"},  # User says backchannel here -> keep speaking!
                {"obs": "", "target": f"{T_SPEAK}算完之后再回头检查一遍单位就稳了。{T_TURN}{U_END}"},
                {"obs": "", "target": f"{T_LISTEN}{U_END}"},
                {"obs": "", "target": f"{T_LISTEN}{U_END}"},
            ]
            sessions.append({
                "id": f"smoothconv_{si:06d}",
                "source": "smoothconv_mock",
                "kind": "real_duplex_smoothconv",
                "system_prompt": sys_p,
                "session_wav": rel_wav,
                "units": units,
                "expected_calls": [],
                "forbidden_values": [],
            })

        sessions_path.write_text("\n".join(json.dumps(s, ensure_ascii=False) for s in sessions) + "\n", encoding="utf-8")
        bank_meta_path.write_text(
            json.dumps({"backchannels": bc_index, "noises": noise_index, "speaker_refs": ref_index}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return {
            "mode": "mock",
            "smoothconv_sessions": len(sessions),
            "backchannels": len(bc_index),
            "noises": len(noise_index),
            "speaker_refs": len(ref_index),
        }

    # Real HuggingFace download via `huggingface_hub`
    from huggingface_hub import HfApi, hf_hub_download

    api = HfApi()
    print(f"📥 Listing `qualialabsAI/SmoothConv` files across {folders}...", flush=True)
    all_repo_files = api.list_repo_files("qualialabsAI/SmoothConv", repo_type="dataset")
    pairs: List[Tuple[str, str]] = []
    file_set = set(all_repo_files)
    for f in all_repo_files:
        if not f.endswith(".json"):
            continue
        if not any(f.startswith(pref + "/") for pref in folders):
            continue
        wav_f = f[:-5] + ".wav"
        if wav_f in file_set:
            pairs.append((f, wav_f))

    # Prioritize Tutoring (`edu_*`) over Social Chat (`none_edu_*`) for cleaner assistant persona!
    edu_pairs = [p for p in pairs if p[0].startswith("edu")]
    other_pairs = [p for p in pairs if not p[0].startswith("edu")]
    rng.shuffle(edu_pairs)
    rng.shuffle(other_pairs)
    chosen = (edu_pairs + other_pairs)[:max_files]
    print(f"   Found {len(pairs)} 2ch pairs ({len(edu_pairs)} tutoring); downloading {len(chosen)} pairs...", flush=True)

    for fi, (json_repo_p, wav_repo_p) in enumerate(chosen):
        if len(sessions) >= max_sessions and len(bc_index) >= 120 and len(noise_index) >= 80 and len(ref_index) >= 120:
            break
        try:
            j_local = hf_hub_download("qualialabsAI/SmoothConv", filename=json_repo_p, repo_type="dataset")
            w_local = hf_hub_download("qualialabsAI/SmoothConv", filename=wav_repo_p, repo_type="dataset")
            meta = json.loads(Path(j_local).read_text(encoding="utf-8"))
            wav_raw, sr = sf.read(w_local, dtype="float32")
            if wav_raw.ndim != 2 or wav_raw.shape[1] < 2:
                continue
            ch0 = _resample_1d(wav_raw[:, 0], sr, SR_16K)
            ch1 = _resample_1d(wav_raw[:, 1], sr, SR_16K)
            insts = meta.get("instances", [])
            if not insts:
                continue
        except Exception as e:
            print(f"   ⚠️ Skipping {json_repo_p}: {e}", flush=True)
            continue

        # 1) Harvest real acoustic bank (backchannels, <噪声>, clean speaker refs)
        for seg in insts:
            ch = int(seg.get("channelIndex", 0))
            if ch not in (0, 1):
                continue
            src_ch = ch0 if ch == 0 else ch1
            st_s = float(seg.get("start", 0.0))
            en_s = float(seg.get("end", 0.0))
            dur = en_s - st_s
            s0 = max(0, int(round(st_s * SR_16K)))
            s1 = min(len(src_ch), int(round(en_s * SR_16K)))
            if s1 <= s0:
                continue
            clip = src_ch[s0:s1]
            attr = seg.get("attributes") or {}
            turn = attr.get("turn")
            raw_txt = str(seg.get("text") or "")

            if turn == "backchannel" and 0.22 <= dur <= 0.95 and len(bc_index) < 180:
                clean = _clean_smoothconv_text(raw_txt)
                if clean and len(clean) <= 6:
                    wp = bc_dir / f"bc_{len(bc_index):04d}.wav"
                    sf.write(str(wp), _norm_rms(clip, 0.075), SR_16K)
                    bc_index.append({"wav_path": str(wp.relative_to(out_dir)), "text": clean})

            elif "<噪声>" in raw_txt and dur >= 1.0 and len(noise_index) < 120:
                wp = noise_dir / f"noise_{len(noise_index):04d}.wav"
                sf.write(str(wp), np.clip(clip[:UNIT_SAMPLES], -0.95, 0.95), SR_16K)
                noise_index.append(str(wp.relative_to(out_dir)))

            elif turn == "complete" and 3.0 <= dur <= 7.0 and "<" not in raw_txt and len(ref_index) < 160:
                clean = _clean_smoothconv_text(raw_txt)
                if 10 <= len(clean) <= 45 and len(_ZH_CHAR_RE.findall(clean)) >= 8:
                    wp = ref_dir / f"ref_{len(ref_index):04d}.wav"
                    sf.write(str(wp), _norm_rms(clip, 0.09), SR_16K)
                    ref_index.append({
                        "wav_path": str(wp.relative_to(out_dir)),
                        "text": clean,
                        "speaker": f"sc_{fi}_{attr.get('speaker', ch)}",
                    })

        # 2) Slice 12-16s aligned 1.0s full-duplex windows (ch0 = user audio, ch1 = assistant targets)
        total_sec = int(min(len(ch0), len(ch1)) // SR_16K)
        ch1_segs = [
            seg for seg in insts
            if int(seg.get("channelIndex", -1)) == 1
            and (seg.get("attributes") or {}).get("turn") in ("complete", "incomplete")
            and "<噪声>" not in str(seg.get("text") or "")
        ]
        ch0_segs = [
            seg for seg in insts
            if int(seg.get("channelIndex", -1)) == 0
            and "<噪声>" not in str(seg.get("text") or "")
        ]
        if not ch1_segs or not ch0_segs:
            continue

        # Map each 1.0s unit index -> assistant target chunk (text, is_turn_end)
        unit_asst: Dict[int, Tuple[str, bool]] = {}
        for seg in ch1_segs:
            clean = _clean_smoothconv_text(str(seg.get("text") or ""))
            if len(clean) < 2:
                continue
            u_start = max(0, int(math.floor(float(seg["start"]))))
            u_end = max(u_start + 1, int(math.ceil(float(seg["end"]))))
            n_u = min(6, u_end - u_start)
            chunks = _split_text_evenly_across_units(clean, n_u)
            is_complete = (seg.get("attributes") or {}).get("turn") == "complete"
            for ci, txt in enumerate(chunks):
                u_idx = u_start + ci
                if u_idx >= total_sec or len(txt) > 22:
                    continue
                unit_asst[u_idx] = (txt, is_complete and (ci == len(chunks) - 1))

        # Walk non-overlapping 14s windows that have BOTH user speech and assistant responses
        win_sec = 14
        for w0 in range(0, max(0, total_sec - win_sec), win_sec):
            if len(sessions) >= max_sessions:
                break
            w1 = w0 + win_sec
            asst_in_win = [u for u in range(w0, w1) if u in unit_asst]
            user_in_win = [
                s for s in ch0_segs
                if float(s.get("end", 0)) > w0 and float(s.get("start", 0)) < w1
            ]
            if len(asst_in_win) < 2 or len(user_in_win) < 1:
                continue
            # Require at least one <|listen|> unit before the first <|speak|> unit
            if asst_in_win[0] == w0:
                continue

            seg_wav = ch0[w0 * UNIT_SAMPLES : w1 * UNIT_SAMPLES]
            if len(seg_wav) != win_sec * UNIT_SAMPLES or not np.isfinite(seg_wav).all():
                continue
            seg_wav = np.clip(seg_wav, -0.98, 0.98).astype(np.float32)

            units: List[Dict[str, Any]] = []
            for u in range(w0, w1):
                if u in unit_asst:
                    txt, is_end = unit_asst[u]
                    eos_tok = T_TURN if is_end else T_CHUNK
                    units.append({"obs": "", "target": f"{T_SPEAK}{txt}{eos_tok}{U_END}"})
                else:
                    units.append({"obs": "", "target": f"{T_LISTEN}{U_END}"})

            hot = rng.sample(train_tool_names, min(2, len(train_tool_names)))
            sys_p = build_duopra_system_prompt(catalog.format_initial_tools_json(hot), session_date="2026-11-30")
            rel_wav = f"audio_smoothconv/sc_{len(sessions):06d}.wav"
            sf.write(str(out_dir / rel_wav), seg_wav, SR_16K)
            sessions.append({
                "id": f"smoothconv_{len(sessions):06d}",
                "source": f"smoothconv:{json_repo_p}",
                "kind": "real_duplex_smoothconv",
                "system_prompt": sys_p,
                "session_wav": rel_wav,
                "units": units,
                "expected_calls": [],
                "forbidden_values": [],
            })

        if (fi + 1) % 10 == 0 or fi + 1 == len(chosen):
            print(
                f"   SmoothConv [{fi+1}/{len(chosen)}]: sessions={len(sessions)} | "
                f"bc={len(bc_index)} | noise={len(noise_index)} | refs={len(ref_index)}",
                flush=True,
            )

    sessions_path.write_text("\n".join(json.dumps(s, ensure_ascii=False) for s in sessions) + "\n", encoding="utf-8")
    bank_meta_path.write_text(
        json.dumps({"backchannels": bc_index, "noises": noise_index, "speaker_refs": ref_index}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return {
        "mode": "real_hf",
        "files_processed": len(chosen),
        "smoothconv_sessions": len(sessions),
        "backchannels": len(bc_index),
        "noises": len(noise_index),
        "speaker_refs": len(ref_index),
    }


def ingest_semantic_vad_phrases(out_dir: Path, *, offline_mock: bool = False) -> Dict[str, Any]:
    """Mine real Chinese `<打断>` and `<附和>` utterances from `KE-Team/SemanticVAD-Dataset`."""
    out_p = out_dir / "semantic_vad_phrases.json"
    if offline_mock:
        res = {"backchannel_phrases": DEFAULT_BACKCHANNEL_PHRASES, "bargein_phrases": DEFAULT_BARGEIN_PHRASES}
        out_p.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
        return {"backchannel_phrases": len(res["backchannel_phrases"]), "bargein_phrases": len(res["bargein_phrases"])}

    bc_set: List[str] = list(DEFAULT_BACKCHANNEL_PHRASES)
    bi_set: List[str] = list(DEFAULT_BARGEIN_PHRASES)
    try:
        from huggingface_hub import hf_hub_download

        local_p = hf_hub_download("KE-Team/SemanticVAD-Dataset", filename="trainset_15000.json", repo_type="dataset")
        rows = json.loads(Path(local_p).read_text(encoding="utf-8"))
        for row in rows:
            lbl = str(row.get("output") or "").strip()
            inst = str(row.get("instruction") or "")
            m = re.search(r"Human\[实时\]:\s*([^\n]+)", inst)
            if not m:
                continue
            utt = sanitize_spoken_text(m.group(1).strip())
            if not utt or len(_ZH_CHAR_RE.findall(utt)) < 1:
                continue
            if lbl == "<附和>" and 1 <= len(utt) <= 6 and utt not in bc_set and len(bc_set) < 100:
                bc_set.append(utt)
            elif (
                lbl == "<打断>"
                and 5 <= len(utt) <= 22
                and utt[-1] in "。！？?!"
                and not _DANGLING_TAIL_RE.search(utt[:-1])
                and utt not in bi_set
                and len(bi_set) < 160
            ):
                bi_set.append(utt)
        print(f"   ✅ Mined SemanticVAD Chinese phrases: {len(bc_set)} backchannels, {len(bi_set)} barge-ins", flush=True)
    except Exception as e:
        print(f"   ⚠️ SemanticVAD-Dataset fallback to defaults ({e})", flush=True)

    res = {"backchannel_phrases": bc_set, "bargein_phrases": bi_set}
    out_p.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"backchannel_phrases": len(bc_set), "bargein_phrases": len(bi_set)}


def _self_distill_gemma4(questions: List[str], base_model: str, batch_size: int = 16) -> Dict[str, str]:
    """Generate concise spoken Chinese replies from untouched `google/gemma-4-E2B-it` (strips thought tags!)."""
    from transformers import AutoTokenizer
    from transformers.models.gemma4.modeling_gemma4 import Gemma4ForConditionalGeneration

    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    dtype = torch.bfloat16 if device in ("cuda", "mps") else torch.float32
    print(f"🧠 Self-distilling {len(questions)} QA replies from untouched {base_model} on {device}...", flush=True)
    tok = AutoTokenizer.from_pretrained(base_model)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    turn_end_id = tok.encode("<turn|>", add_special_tokens=False)[0]
    pad_str = tok.pad_token or "<pad>"
    model = Gemma4ForConditionalGeneration.from_pretrained(base_model, dtype=dtype).to(device).eval()
    model.requires_grad_(False)

    sys_p = "你是聪明温暖的全双工语音助手，请用1到2句简短自然的中文日常口语直接回答，不超过55字，严禁Markdown符号、星号和编号。"
    out_map: Dict[str, str] = {}
    for i in range(0, len(questions), batch_size):
        chunk = questions[i : i + batch_size]
        prompts = [f"<|turn>system\n{sys_p}<turn|>\n<|turn>user\n{q}<turn|>\n<|turn>model\n" for q in chunk]
        enc = tok(prompts, return_tensors="pt", padding=True, truncation=True, max_length=384).to(device)
        with torch.no_grad():
            gen = model.generate(
                **enc,
                max_new_tokens=96,
                do_sample=True,
                temperature=0.65,
                top_p=0.9,
                eos_token_id=[turn_end_id, tok.eos_token_id],
            )
        in_l = enc["input_ids"].shape[1]
        for q, seq in zip(chunk, gen):
            raw = tok.decode(seq[in_l:], skip_special_tokens=False).replace(pad_str, "").replace("<bos>", "")
            raw = re.sub(r"<\|channel>.*?<channel\|>", "", raw, flags=re.S)
            clean = sanitize_spoken_text(raw)
            out_map[q] = clean[:65] if len(clean) >= 4 else "好呀，这个问题我明白，咱们可以接着细聊。"
    del model
    if device == "cuda":
        torch.cuda.empty_cache()
    return out_map


def _polish_with_local_teacher(questions: List[str], teacher_model: str, gpu_mem_util: float = 0.88) -> Dict[str, str]:
    """Generate crisp, high-IQ spoken Chinese replies using local 32B teacher via vLLM."""
    from vllm import LLM, SamplingParams

    low = teacher_model.lower()
    vllm_dtype = "half" if ("awq" in low or "gptq" in low) else "bfloat16"
    print(f"🎓 Polishing {len(questions)} spoken QA replies via local vLLM teacher {teacher_model} (dtype={vllm_dtype})...", flush=True)
    llm = LLM(
        model=teacher_model,
        gpu_memory_utilization=gpu_mem_util,
        max_model_len=2048,
        trust_remote_code=True,
        dtype=vllm_dtype,
    )
    tok = llm.get_tokenizer()
    is_qwen3 = "qwen3" in teacher_model.lower()
    sys_p = "你是聪明自然的全双工中文语音助手。请用1到2句日常口语直接回答用户问题（20到55字），不要分点、不要Markdown、不要星号。"

    prompts: List[str] = []
    for q in questions:
        msgs = [{"role": "system", "content": sys_p}, {"role": "user", "content": q}]
        kw: Dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
        if is_qwen3:
            kw["enable_thinking"] = False
        try:
            prompts.append(tok.apply_chat_template(msgs, **kw))
        except TypeError:
            kw.pop("enable_thinking", None)
            prompts.append(tok.apply_chat_template(msgs, **kw))

    outs = llm.generate(prompts, SamplingParams(temperature=0.6, top_p=0.9, max_tokens=110), use_tqdm=False)
    out_map: Dict[str, str] = {}
    for q, o in zip(questions, outs):
        raw = re.sub(r"<think>.*?</think>", "", o.outputs[0].text, flags=re.S)
        clean = sanitize_spoken_text(raw)
        out_map[q] = clean[:65] if len(clean) >= 4 else "明白了，这件事其实挺简单的，按常规步骤来就行。"
    del llm
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return out_map


def ingest_real_spoken_qa(
    out_dir: Path,
    *,
    max_items: int = 3800,
    answer_mode: str = "hybrid",
    base_model: str = "google/gemma-4-E2B-it",
    teacher_model: str = "Qwen/Qwen2.5-32B-Instruct",
    distill_batch_size: int = 16,
    offline_mock: bool = False,
    seed: int = 42,
) -> Dict[str, Any]:
    """Stream real human Chinese spoken questions from `JerryAGENDD/chinese_speech_cosy_audio` + hybrid answers."""
    rng = random.Random(seed)
    qa_wav_dir = out_dir / "audio_real_qa"
    qa_wav_dir.mkdir(parents=True, exist_ok=True)
    qa_out_path = out_dir / "real_qa_items.jsonl"
    ans_cache_path = out_dir / "qa_answers_cache.json"
    bank_meta_path = out_dir / "acoustic_bank" / "bank_index.json"
    ref_dir = out_dir / "acoustic_bank" / "speaker_refs"
    ref_dir.mkdir(parents=True, exist_ok=True)

    items: List[Dict[str, Any]] = []
    extra_refs: List[Dict[str, Any]] = []

    if offline_mock or answer_mode == "mock":
        for i in range(min(max_items, 40)):
            q, a = MOCK_QA_POOL[i % len(MOCK_QA_POOL)]
            wp = qa_wav_dir / f"qa_{i:06d}.wav"
            sf.write(str(wp), _synth_mock_wav(f"qa_{i}:{q}", 2.2), SR_16K)
            items.append({
                "id": f"real_qa_{i:06d}",
                "question": q,
                "dataset_answer": a,
                "answer": a,
                "answer_source": "mock",
                "wav_path": str(wp.relative_to(out_dir)),
            })
        qa_out_path.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in items) + "\n", encoding="utf-8")
        return {"real_qa_items": len(items), "answer_mode": "mock"}

    from datasets import Audio, load_dataset

    print(f"📥 Streaming up to {max_items} real Chinese spoken QA from `JerryAGENDD/chinese_speech_cosy_audio`...", flush=True)
    ds = load_dataset("JerryAGENDD/chinese_speech_cosy_audio", split="train", streaming=True)
    ds = ds.cast_column("audio", Audio(sampling_rate=SR_16K))

    seen_q: set[str] = set()
    for row in ds:
        if len(items) >= max_items:
            break
        q = sanitize_spoken_text(str(row.get("transcript") or "").strip())
        ds_ans = sanitize_spoken_text(str(row.get("answer") or "").strip())
        aud = row.get("audio")
        if not aud or not q or q in seen_q:
            continue
        if len(q) < 4 or len(q) > 65 or len(_ZH_CHAR_RE.findall(q)) < 3:
            continue
        arr = np.asarray(aud["array"], dtype=np.float32)
        if arr.ndim > 1:
            arr = arr.mean(axis=-1)
        dur = len(arr) / float(SR_16K)
        if dur < 0.7 or dur > 6.5 or not np.isfinite(arr).all():
            continue
        seen_q.add(q)
        idx = len(items)
        wp = qa_wav_dir / f"qa_{idx:06d}.wav"
        norm_arr = _norm_rms(arr, 0.085)
        if not wp.is_file():
            sf.write(str(wp), norm_arr, SR_16K)
        items.append({
            "id": f"real_qa_{idx:06d}",
            "question": q,
            "dataset_answer": ds_ans[:65],
            "wav_path": str(wp.relative_to(out_dir)),
        })
        if 3.0 <= dur <= 6.2 and len(extra_refs) < 100:
            rp = ref_dir / f"cosy_ref_{len(extra_refs):04d}.wav"
            sf.write(str(rp), norm_arr, SR_16K)
            extra_refs.append({"wav_path": str(rp.relative_to(out_dir)), "text": q, "speaker": f"cosy_{idx}"})
        if (idx + 1) % 500 == 0:
            print(f"   Streamed {idx+1}/{max_items} real Chinese spoken questions...", flush=True)

    # Merge new real speaker refs into acoustic_bank index
    if extra_refs and bank_meta_path.is_file():
        bm = json.loads(bank_meta_path.read_text(encoding="utf-8"))
        bm.setdefault("speaker_refs", []).extend(extra_refs)
        bank_meta_path.write_text(json.dumps(bm, ensure_ascii=False, indent=2), encoding="utf-8")

    # Generate high-IQ anti-forgetting answers (50% Gemma-4 self-distill + 50% local 32B teacher polish!)
    cache: Dict[str, Dict[str, str]] = json.loads(ans_cache_path.read_text(encoding="utf-8")) if ans_cache_path.is_file() else {}
    missing = [it["question"] for it in items if it["question"] not in cache]
    if missing:
        if answer_mode == "dataset":
            for it in items:
                if it["question"] not in cache:
                    cache[it["question"]] = {"answer": it["dataset_answer"] or "好呀，明白了。", "source": "dataset"}
        elif answer_mode == "self_distill":
            sd = _self_distill_gemma4(missing, base_model, batch_size=distill_batch_size)
            for q, a in sd.items():
                cache[q] = {"answer": a, "source": "gemma4_self_distill"}
        else:  # hybrid (50% Gemma-4 self-distill + 50% local 32B teacher)
            rng.shuffle(missing)
            mid = len(missing) // 2
            sd_qs, tc_qs = missing[:mid], missing[mid:]
            if sd_qs:
                sd = _self_distill_gemma4(sd_qs, base_model, batch_size=distill_batch_size)
                for q, a in sd.items():
                    cache[q] = {"answer": a, "source": "gemma4_self_distill"}
            if tc_qs:
                tc = _polish_with_local_teacher(tc_qs, teacher_model)
                for q, a in tc.items():
                    cache[q] = {"answer": a, "source": f"teacher:{teacher_model}"}
        ans_cache_path.write_text(json.dumps(cache, ensure_ascii=False, indent=1), encoding="utf-8")

    for it in items:
        c = cache.get(it["question"], {"answer": it["dataset_answer"] or "好呀，明白了。", "source": "dataset"})
        it["answer"] = c["answer"]
        it["answer_source"] = c["source"]

    qa_out_path.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in items) + "\n", encoding="utf-8")
    return {
        "real_qa_items": len(items),
        "extra_speaker_refs": len(extra_refs),
        "answer_mode": answer_mode,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--duopra-registry", default=None)
    ap.add_argument("--out-dir", default="data/duopra_gemma4/real_0b")
    ap.add_argument("--smoothconv-files", type=int, default=80, help="2ch wav+json pairs from qualialabsAI/SmoothConv")
    ap.add_argument("--smoothconv-sessions", type=int, default=1800, help="Cap raw 2ch sessions (~14% of 12.8k total)")
    ap.add_argument("--cosy-qa-count", type=int, default=3800, help="Real human Chinese spoken QA items (~30% of total)")
    ap.add_argument("--answer-mode", choices=["hybrid", "self_distill", "dataset", "mock"], default="hybrid")
    ap.add_argument("--base-model", default="google/gemma-4-E2B-it")
    ap.add_argument("--teacher-model", default="Qwen/Qwen2.5-32B-Instruct")
    ap.add_argument("--distill-batch-size", type=int, default=16)
    ap.add_argument("--offline-mock", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    catalog = DuopraCatalog(args.duopra_registry or default_registry_path())

    report = {
        "smoothconv": ingest_smoothconv(
            out_dir,
            catalog,
            max_files=args.smoothconv_files,
            max_sessions=args.smoothconv_sessions,
            offline_mock=args.offline_mock,
            seed=args.seed,
        ),
        "semantic_vad": ingest_semantic_vad_phrases(out_dir, offline_mock=args.offline_mock),
        "real_qa": ingest_real_spoken_qa(
            out_dir,
            max_items=args.cosy_qa_count,
            answer_mode="mock" if args.offline_mock else args.answer_mode,
            base_model=args.base_model,
            teacher_model=args.teacher_model,
            distill_batch_size=args.distill_batch_size,
            offline_mock=args.offline_mock,
            seed=args.seed,
        ),
    }
    (out_dir / "stage0b_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"✅ Stage 0B complete!\n{json.dumps(report, ensure_ascii=False, indent=2)}", flush=True)
    sys.stdout.flush()
    sys.stderr.flush()
    # HuggingFace `datasets` streaming spawns non-daemon prefetch threads that can stall process exit.
    os._exit(0)


if __name__ == "__main__":
    main()
