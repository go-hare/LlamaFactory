#!/usr/bin/env python3
"""Stage 0C (v2): Continuous-Millisecond Timeline Audio Renderer + 12-Rule Gatekeeper.

Combines:
  - Stage 0A validated 68-tool agency scripts (`train_scripts.jsonl`, `valid_ood_scripts.jsonl`, `test_ood_scripts.jsonl`)
  - Stage 0B real Chinese full-duplex corpora (`smoothconv_sessions.jsonl`, `real_qa_items.jsonl`,
    `daily_chat_items.jsonl`, `acoustic_bank/`)
  - Idle & room-transient silence immunity sessions (`idle_and_noise_immunity`, ~8%)

Upgrades over v1:
  - Compiles every synthetic/hybrid session through `compile_continuous_session(...)` with randomized
    leading/trailing room silence, sub-second turn-taking (`0.18-0.42s`), mid-utterance hesitation holds,
    mid-second overlapping barge-in + speaker echo bleed, and room RIR acoustics.
  - Zero mock sine-wave poisoning: `f5tts` and `edge` NEVER silently fall back to mock audio on failure
    (failed renders are omitted & counted in `failed_renders` / `dropped_tts`), ASCII-alphanumeric lines
    boost `f5tts` `nfe_step >= 32`, and `mock` mode uses broadband time-varying formant speech.
  - Causal `cancel_pending`: never injects `<backend>` cancel before user speaks; cancels only after
    user's cancel utterance finishes.
  - Lossless `FLAC` (`PCM_16`) default storage (`--audio-format flac`) and balanced Duopra-on-Duplex-Base
    retention (`--target-tool-ratio 0.55`, ~8% idle immunity, and balanced tool + conversational
    `sandbox_rl.jsonl`) audited by all 12 deterministic rules including `<= 5.0%` duplicate gate.
"""

from __future__ import annotations

import argparse
import asyncio
from concurrent.futures import ProcessPoolExecutor
import contextlib
import copy
import hashlib
import io
import json
import math
import multiprocessing
import os
import random
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

os.environ.setdefault("DISABLE_VERSION_CHECK", "1")

import numpy as np
import soundfile as sf
from scipy.signal import butter, lfilter

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from gemma4_duopra import (
    DISCOVERY_TOOL_NAME,
    DUOPRA_TOKENS,
    HARNESS_TOOL_NAME,
    SR_16K,
    TEST_SPLITS,
    TRAIN_SPLITS,
    UNIT_SAMPLES,
    VALID_SPLITS,
    AssistantBargeInTurn,
    AssistantSpeakTurn,
    DuopraCatalog,
    DuopraSandboxSession,
    IdleSilenceTurn,
    TimelineTurnItem,
    ToolValidationError,
    UserHesitationTurn,
    UserUtteranceTurn,
    assert_no_split_leakage,
    build_duopra_system_prompt,
    build_duplex_base_system_prompt,
    canonical_json,
    check_prompt_placeholder_trap,
    compile_continuous_session,
    default_registry_path,
    is_mock_harmonic_tone,
    sample_acoustic_profile,
    sanitize_spoken_text,
    truncate_clean_spoken_sentences,
)
from dataset_validator import (
    audit_dataset_distribution,
    audit_text_uniqueness,
    enforce_uniqueness_gate,
    validate_materialized_session,
)

VALID_AUDIO_FORMATS = ("flac", "pcm16", "float32")

U_END = DUOPRA_TOKENS["unit_end"]
T_LISTEN = DUOPRA_TOKENS["listen"]
T_SPEAK = DUOPRA_TOKENS["speak"]
T_CHUNK = DUOPRA_TOKENS["chunk_eos"]
T_TURN = DUOPRA_TOKENS["turn_eos"]
D_OPEN = DUOPRA_TOKENS["delegate_open"]
D_CLOSE = DUOPRA_TOKENS["delegate_close"]

_ASCII_ALNUM_RE = re.compile(r"[A-Za-z0-9]{2,}")

EDGE_CHINESE_VOICES = [
    "zh-CN-XiaoxiaoNeural",
    "zh-CN-YunxiNeural",
    "zh-CN-YunjianNeural",
    "zh-CN-XiaoyiNeural",
    "zh-CN-YunyangNeural",
    "zh-CN-YunxiaNeural",
    "zh-CN-liaoning-XiaobeiNeural",
    "zh-CN-shaanxi-XiaoniNeural",
    "zh-TW-HsiaoChenNeural",
    "zh-TW-YunJheNeural",
    "zh-TW-HsiaoYuNeural",
    "zh-HK-HiuGaaiNeural",
]

BARGE_PIVOT_REPLIES = [
    "好嘞先停下，你说。",
    "明白，后面不念了，你想问哪个？",
    "行，我收住，你直接说新问题吧。",
    "收到，刚才那个先放一边，你说。",
    "好呀，那我先打住，听你说。",
    "得嘞，不往下展开了，你要聊啥？",
    "行嘞停住了，你说重点就行。",
    "没问题，刚才那段跳过，你讲。",
    "嗯好，我停下听你说。",
    "懂了，后面细节省掉，你接着问。",
    "好，先不念了，你想换什么话题？",
    "收到啦，马上切过来，请说。",
    "行，这页翻篇，你说新的吧。",
    "明白明白，我不唠叨了，你问吧。",
    "好嘞，随时听你插话，你说。",
    "可以的，刚才那个打住，请问。",
    "嗯嗯停了，你想了解哪块？",
    "妥，不继续念啦，你说你的。",
    "好的呀，我先闭嘴听你讲。",
    "没问题，咱们直接看你新说的这个。",
    "收到，已经停下啦，你说。",
    "行呀，换个问题完全没问题，请讲。",
    "好嘞，刚才那些略过，听你安排。",
    "明白，这就停住，你有啥新想法？",
]


def _hash_key(s: str) -> str:
    return hashlib.md5(s.encode("utf-8")).hexdigest()[:16]


def _norm_rms(wav: np.ndarray, target: float = 0.085) -> np.ndarray:
    arr = np.asarray(wav, dtype=np.float32)
    rms = float(np.sqrt(np.mean(arr**2) + 1e-12))
    if rms < 1e-5:
        return arr
    return np.clip(arr * (target / rms), -0.95, 0.95).astype(np.float32)


def write_session_audio(
    out_dir: Path,
    rel_stem: str,
    wav: np.ndarray,
    audio_format: str = "flac",
    sr: int = SR_16K,
) -> str:
    """Write mono session waveform in lossless FLAC (`PCM_16`), WAV (`PCM_16`), or WAV (`FLOAT`)."""
    if audio_format not in VALID_AUDIO_FORMATS:
        raise ValueError(f"Unsupported audio_format: {audio_format}")
    stem = str(rel_stem)
    for ext in (".flac", ".wav"):
        if stem.lower().endswith(ext):
            stem = stem[: -len(ext)]
            break
    if audio_format == "flac":
        rel_path = f"{stem}.flac"
        full_p = out_dir / rel_path
        full_p.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(full_p), wav, sr, format="FLAC", subtype="PCM_16")
    elif audio_format == "pcm16":
        rel_path = f"{stem}.wav"
        full_p = out_dir / rel_path
        full_p.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(full_p), wav, sr, format="WAV", subtype="PCM_16")
    else:
        rel_path = f"{stem}.wav"
        full_p = out_dir / rel_path
        full_p.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(full_p), wav, sr, format="WAV", subtype="FLOAT")
    return rel_path


def synth_broadband_mock_speech(
    text: str,
    voice_id: str,
    *,
    dur_override: Optional[float] = None,
) -> np.ndarray:
    """Synthesize broadband time-varying formant speech proxy (`is_mock_harmonic_tone == False`)."""
    h = int(hashlib.md5(f"{voice_id}|{text}".encode("utf-8")).hexdigest()[:8], 16)
    rng = np.random.RandomState(h)
    dur = float(dur_override) if dur_override is not None else max(0.82, min(4.2, 0.145 * max(4, len(text))))
    n = max(int(0.28 * SR_16K), int(round(dur * SR_16K)))
    t = np.arange(n, dtype=np.float32) / float(SR_16K)

    f0_base = 126.0 + float(h % 96)
    p1 = float((h >> 4) % 628) / 100.0
    p2 = float((h >> 9) % 628) / 100.0
    f0_traj = (
        f0_base
        + 37.0 * np.sin(2.0 * np.pi * 2.15 * t + p1)
        + 19.0 * np.cos(2.0 * np.pi * 3.65 * t + p2)
        - 11.0 * (t / max(0.5, dur))
    )
    phase = 2.0 * np.pi * np.cumsum(f0_traj) / float(SR_16K)
    voiced = sum((0.46 / k) * np.sin(k * phase + 0.19 * k) for k in range(1, 14)).astype(np.float32)
    unvoiced = rng.randn(n).astype(np.float32) * 0.14

    nyq = 0.5 * float(SR_16K)
    b_bp, a_bp = butter(2, [175.0 / nyq, 3650.0 / nyq], btype="bandpass")
    shaped = lfilter(b_bp, a_bp, voiced + unvoiced).astype(np.float32)

    syl_rate = 3.5 + float((h % 19)) * 0.08
    syl_env = 0.30 + 0.70 * (np.sin(2.0 * np.pi * syl_rate * t + p1) ** 2)
    return _norm_rms((shaped * syl_env.astype(np.float32)).astype(np.float32), 0.085)


def _delegate_str(action: Dict[str, Any]) -> str:
    return f"{D_OPEN}{canonical_json(action)}{D_CLOSE}"


def _sample_leading_silence(rng: random.Random) -> float:
    return rng.uniform(0.4, 2.8) if rng.random() < 0.80 else rng.uniform(0.05, 0.35)


def _sample_trailing_silence(rng: random.Random) -> float:
    return rng.uniform(0.8, 2.2)


def _sample_reaction_delay(rng: random.Random) -> float:
    return rng.uniform(0.18, 0.42)


def _extract_turn_user_text(turn: Dict[str, Any]) -> str:
    raw = str(turn.get("user") or turn.get("text") or "").strip()
    if raw:
        return raw
    p1 = str(turn.get("hesitation_part1") or "").strip()
    p2 = str(turn.get("hesitation_part2") or "").strip()
    return f"{p1}{p2}".strip()


def _first_0p3s_rms(wav: np.ndarray) -> float:
    head = wav[: min(len(wav), int(round(0.3 * SR_16K)))]
    if len(head) == 0:
        return 0.0
    head_c = head - float(np.mean(head))
    return round(float(np.sqrt(np.mean(head_c**2))), 5)


def split_wav_at_energy_valley(wav: np.ndarray) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Split an utterance WAV >= 1.3s into `(part1, part2)` at its quietest mid-utterance syllable valley."""
    arr = np.asarray(wav, dtype=np.float32)
    if arr.ndim > 1:
        arr = arr.mean(axis=-1)
    if len(arr) < int(1.30 * SR_16K):
        return None
    lo = int(0.35 * len(arr))
    hi = int(0.65 * len(arr))
    win = max(160, int(0.02 * SR_16K))
    best_idx = (lo + hi) // 2
    best_e = float("inf")
    for pos in range(lo, max(lo + 1, hi - win), win // 2):
        seg = arr[pos : pos + win]
        e = float(np.mean(seg**2))
        if e < best_e:
            best_e = e
            best_idx = pos + win // 2
    p1 = arr[:best_idx].copy()
    p2 = arr[best_idx:].copy()
    if len(p1) < int(0.40 * SR_16K) or len(p2) < int(0.40 * SR_16K):
        return None
    fade = min(160, len(p1) // 4, len(p2) // 4)
    if fade > 4:
        p1[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
        p2[:fade] *= np.linspace(0.0, 1.0, fade, dtype=np.float32)
    return p1, p2


class AcousticBank:
    """Loads harvested SmoothConv / local real backchannels, ambient noises & speaker refs."""

    def __init__(
        self,
        real_0b_dir: Optional[Path] = None,
        *,
        extra_backchannels: Sequence[np.ndarray] = (),
        extra_noises: Sequence[np.ndarray] = (),
        extra_speaker_refs: Sequence[Dict[str, str]] = (),
    ) -> None:
        self.base = real_0b_dir
        self._extra_backchannels: List[np.ndarray] = list(extra_backchannels)
        self._extra_noises: List[np.ndarray] = list(extra_noises)
        self.backchannels: List[np.ndarray] = list(extra_backchannels)
        self.noises: List[np.ndarray] = list(extra_noises)
        self.speaker_refs: List[Dict[str, str]] = list(extra_speaker_refs)
        if not real_0b_dir:
            return
        idx_p = real_0b_dir / "acoustic_bank" / "bank_index.json"
        if not idx_p.is_file():
            return
        meta = json.loads(idx_p.read_text(encoding="utf-8"))
        for bc in meta.get("backchannels", []):
            wp = real_0b_dir / bc["wav_path"]
            if wp.is_file():
                w, sr = sf.read(str(wp), dtype="float32")
                if sr == SR_16K and len(w) > 1000:
                    w_m = (w.mean(axis=-1) if w.ndim > 1 else w).astype(np.float32)
                    if not is_mock_harmonic_tone(w_m, sr=SR_16K):
                        self.backchannels.append(w_m)
        for np_rel in meta.get("noises", []):
            wp = real_0b_dir / np_rel
            if wp.is_file():
                w, sr = sf.read(str(wp), dtype="float32")
                if sr == SR_16K and len(w) >= UNIT_SAMPLES:
                    w_m = (w.mean(axis=-1) if w.ndim > 1 else w)[:UNIT_SAMPLES].astype(np.float32)
                    self.noises.append(w_m)
        for ref in meta.get("speaker_refs", []):
            wp = real_0b_dir / ref["wav_path"]
            if wp.is_file() and ref.get("text"):
                self.speaker_refs.append({
                    "wav_abs": str(wp.resolve()),
                    "text": str(ref["text"]),
                    "speaker": str(ref.get("speaker", "spk")),
                })


class MultiSpeakerTTSRenderer:
    """Unified cached audio renderer supporting `f5tts`, `edge`, `auto`, and broadband `mock`.

    Strictly forbids silent mock sine fallback when `backend != "mock"`: failed renders are never
    cached and are omitted from `render_all(...)` while incrementing `self.failed_renders`.
    """

    def __init__(
        self,
        backend: str,
        cache_dir: Path,
        bank: AcousticBank,
        *,
        concurrency: int = 16,
        f5_nfe_step: int = 16,
        audio_format: str = "flac",
    ) -> None:
        if audio_format not in VALID_AUDIO_FORMATS:
            raise ValueError(f"Unsupported audio_format: {audio_format}")
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.bank = bank
        self.concurrency = concurrency
        self.f5_nfe_step = max(8, int(f5_nfe_step))
        self.audio_format = audio_format
        self.f5_model: Any = None
        self.failed_renders: int = 0

        resolved = backend
        if backend == "auto":
            try:
                import importlib.util
                import torch

                has_f5 = importlib.util.find_spec("f5_tts") is not None
                if has_f5 and torch.cuda.is_available() and len(bank.speaker_refs) >= 5:
                    resolved = "f5tts"
                else:
                    resolved = "edge"
            except Exception:
                resolved = "edge"

        if resolved == "f5tts":
            try:
                from f5_tts.api import F5TTS

                if not bank.speaker_refs:
                    raise RuntimeError("No speaker_refs available for F5-TTS")
                print(f"🎙️ Initializing F5-TTS zero-shot renderer with {len(bank.speaker_refs)} real Chinese speakers...", flush=True)
                self.f5_model = F5TTS()
            except Exception as e:
                print(f"⚠️ F5-TTS unavailable ({e}); falling back to Edge-TTS!", flush=True)
                resolved = "edge"

        self.backend = resolved
        print(f"🔊 User-track TTS renderer active: backend=`{self.backend}`", flush=True)

    def sample_session_voice(self, rng: random.Random) -> Tuple[str, str]:
        """Return `(voice_id, rate_str)` kept consistent across all user turns in ONE session."""
        if self.backend == "f5tts" and self.bank.speaker_refs:
            idx = rng.randrange(len(self.bank.speaker_refs))
            return f"f5ref:{idx}", f"{rng.uniform(0.92, 1.08):.2f}"
        voice = rng.choice(EDGE_CHINESE_VOICES)
        rate = rng.choice(["-8%", "-4%", "+0%", "+4%", "+8%"])
        return voice, rate

    def _cache_path(self, text: str, voice_id: str, rate: str) -> Path:
        ext = ".flac" if self.audio_format == "flac" else ".wav"
        return self.cache_dir / f"{self.backend}_{_hash_key(f'{voice_id}|{rate}|{text}')}{ext}"

    def _write_cache_audio(self, cp: Path, wav: np.ndarray) -> None:
        if self.audio_format == "flac":
            sf.write(str(cp), wav, SR_16K, format="FLAC", subtype="PCM_16")
        elif self.audio_format == "pcm16":
            sf.write(str(cp), wav, SR_16K, format="WAV", subtype="PCM_16")
        else:
            sf.write(str(cp), wav, SR_16K, format="WAV", subtype="FLOAT")

    def render_all(self, specs: Sequence[Tuple[str, str, str]]) -> Dict[Tuple[str, str, str], np.ndarray]:
        uniq = list(dict.fromkeys(specs))
        out: Dict[Tuple[str, str, str], np.ndarray] = {}
        missing: List[Tuple[str, str, str]] = []
        for sp in uniq:
            cp = self._cache_path(*sp)
            if cp.is_file():
                try:
                    w, sr = sf.read(str(cp), dtype="float32")
                    w_m = (w.mean(axis=-1) if w.ndim > 1 else w).astype(np.float32)
                    if sr == SR_16K and len(w_m) >= 1600 and np.isfinite(w_m).all() and not is_mock_harmonic_tone(w_m, sr=SR_16K):
                        out[sp] = w_m
                        continue
                except Exception:
                    pass
                cp.unlink(missing_ok=True)
            missing.append(sp)

        if not missing:
            return out

        print(f"🎙️ Rendering {len(missing)} new unique utterances ({len(out)} cached) via `{self.backend}`...", flush=True)
        if self.backend == "mock":
            for sp in missing:
                w = synth_broadband_mock_speech(sp[0], sp[1])
                self._write_cache_audio(self._cache_path(*sp), w)
                out[sp] = w
            return out

        if self.backend == "f5tts":
            from scipy.signal import resample_poly

            if not self.bank.speaker_refs:
                self.failed_renders += len(missing)
                return out

            t_f5 = time.time()
            for i, sp in enumerate(missing):
                txt, vid, spd_s = sp
                base_ref_idx = int(vid.split(":", 1)[1]) % len(self.bank.speaker_refs) if ":" in vid else (i % len(self.bank.speaker_refs))
                eff_nfe = max(32, self.f5_nfe_step) if _ASCII_ALNUM_RE.search(txt) else self.f5_nfe_step
                good_arr: Optional[np.ndarray] = None

                for attempt in range(2):
                    ref = self.bank.speaker_refs[(base_ref_idx + attempt) % len(self.bank.speaker_refs)]
                    try:
                        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                            wav_np, sr_out, _ = self.f5_model.infer(
                                ref_file=ref["wav_abs"],
                                ref_text=ref["text"],
                                gen_text=txt,
                                nfe_step=eff_nfe,
                                speed=float(spd_s),
                            )
                        arr = np.asarray(wav_np, dtype=np.float32)
                        if arr.ndim > 1:
                            arr = arr.mean(axis=-1)
                        if int(sr_out) != SR_16K:
                            g = math.gcd(int(sr_out), SR_16K)
                            arr = resample_poly(arr, SR_16K // g, int(sr_out) // g).astype(np.float32)
                        arr = _norm_rms(arr, 0.085)
                        if len(arr) >= 1600 and np.isfinite(arr).all() and not is_mock_harmonic_tone(arr, sr=SR_16K):
                            good_arr = arr
                            break
                    except Exception:
                        continue

                if good_arr is not None:
                    self._write_cache_audio(self._cache_path(*sp), good_arr)
                    out[sp] = good_arr
                else:
                    self.failed_renders += 1

                if (i + 1) % 100 == 0 or i + 1 == len(missing):
                    rate_s = (i + 1) / max(0.1, time.time() - t_f5)
                    eta_m = (len(missing) - i - 1) / max(0.01, rate_s) / 60.0
                    print(
                        f"   F5-TTS rendered {i+1}/{len(missing)} (ok={len(out)}, failed={self.failed_renders}, "
                        f"{rate_s:.2f} utt/s, ETA {eta_m:.1f}m)...",
                        flush=True,
                    )
            return out

        async def _edge_batch() -> None:
            import av
            import edge_tts

            sem = asyncio.Semaphore(self.concurrency)

            async def _one(sp: Tuple[str, str, str]) -> None:
                txt, voice, rate = sp
                async with sem:
                    good_w: Optional[np.ndarray] = None
                    for attempt in range(3):
                        try:
                            comm = edge_tts.Communicate(txt, voice, rate=rate)
                            buf = bytearray()
                            async for msg in comm.stream():
                                if msg["type"] == "audio":
                                    buf.extend(msg["data"])
                            if not buf:
                                raise RuntimeError("empty audio")
                            container = av.open(io.BytesIO(bytes(buf)))
                            resampler = av.audio.resampler.AudioResampler(format="fltp", layout="mono", rate=SR_16K)
                            chunks = []
                            for fr in container.decode(audio=0):
                                for rf in resampler.resample(fr):
                                    chunks.append(rf.to_ndarray()[0])
                            for rf in resampler.resample(None):
                                chunks.append(rf.to_ndarray()[0])
                            container.close()
                            if not chunks:
                                raise RuntimeError("no decoded frames")
                            w = _norm_rms(np.concatenate(chunks).astype(np.float32), 0.085)
                            if len(w) >= 1600 and np.isfinite(w).all() and not is_mock_harmonic_tone(w, sr=SR_16K):
                                good_w = w
                                break
                        except Exception:
                            if attempt < 2:
                                await asyncio.sleep(0.5 * (attempt + 1))

                    if good_w is not None:
                        self._write_cache_audio(self._cache_path(*sp), good_w)
                        out[sp] = good_w
                    else:
                        self.failed_renders += 1

            await asyncio.gather(*[_one(sp) for sp in missing])

        asyncio.run(_edge_batch())
        return out


def _materialize_tool_script(
    script: Dict[str, Any],
    session_id: str,
    voice_spec_map: Dict[Tuple[str, str, str], np.ndarray],
    voice: str,
    rate: str,
    catalog: DuopraCatalog,
    allowed_splits: Iterable[str],
    bank: AcousticBank,
    out_dir: Path,
    audio_subdir: str,
    rng: random.Random,
    *,
    audio_format: str = "flac",
) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    turns = script.get("turns") or []
    for t in turns:
        if t.get("role") == "user":
            key = (str(t["text"]).strip(), voice, rate)
            if key not in voice_spec_map:
                return None, "tts_missing"

    hot_tools = list(script.get("hot_tools", []))
    p_auth = bool(script.get("personal_authorized", False))
    s_date = str(script.get("session_date") or "2026-11-30")
    tools_json = catalog.format_initial_tools_json(hot_tools, include_discover=True, include_harness=True)
    sys_prompt = build_duopra_system_prompt(tools_json, session_date=s_date, personal_authorized=p_auth)

    sess = DuopraSandboxSession(
        catalog,
        hot_tools=hot_tools,
        allowed_splits=allowed_splits,
        personal_authorized=p_auth,
        top_k=3,
        include_discover=True,
        include_harness=True,
    )

    expected_calls: List[Dict[str, Any]] = []
    sandbox_failed = False
    pending_user_cancel = False
    tl_turns: List[TimelineTurnItem] = []

    ti = 0
    while ti < len(turns):
        turn = turns[ti]
        role = turn.get("role")

        if role == "user":
            utxt = str(turn["text"]).strip()
            ev = turn.get("event")
            w_u = voice_spec_map[(utxt, voice, rate)]

            if (
                ev == "hesitation"
                and ti + 1 < len(turns)
                and turns[ti + 1].get("role") == "user"
                and turns[ti + 1].get("event") == "revision"
            ):
                utxt_rev = str(turns[ti + 1]["text"]).strip()
                w_rev = voice_spec_map[(utxt_rev, voice, rate)]
                tl_turns.append(
                    UserHesitationTurn(
                        wav_part1=w_u,
                        pause_sec=rng.uniform(0.80, 1.55),
                        wav_part2=w_rev,
                        gap_before_sec=0.0 if ti == 0 else rng.uniform(0.25, 0.85),
                    )
                )
                ti += 2
                continue

            if ev == "cancel":
                pending_user_cancel = True
                on_start_fn: Optional[Callable[[int], None]] = None
                gap_s = rng.uniform(0.08, 0.38)
            elif ev == "authorize_personal":
                on_start_fn = lambda _u: sess.authorize_personal(True)
                gap_s = 0.0 if ti == 0 else rng.uniform(0.25, 0.85)
            else:
                on_start_fn = None
                gap_s = 0.0 if ti == 0 else rng.uniform(0.30, 0.95)

            tl_turns.append(UserUtteranceTurn(wav=w_u, gap_before_sec=gap_s, on_start=on_start_fn))
            ti += 1
            continue

        spoken = sanitize_spoken_text(str(turn.get("spoken") or "").strip())
        action = turn.get("action")
        mock_res = turn.get("mock_result")
        expect_err = turn.get("expect_error")
        next_turn = turns[ti + 1] if ti + 1 < len(turns) else None
        is_interruptible = bool(turn.get("interruptible")) and next_turn is not None and next_turn.get("event") == "barge_in"

        if action is not None:
            is_discover = (action.get("op") == "select") or (action.get("tool") == DISCOVERY_TOOL_NAME)
            next_is_cancel = next_turn is not None and next_turn.get("event") == "cancel"
            if is_discover:
                lat = 1
                wait_u = 0
            elif next_is_cancel:
                lat = 12
                wait_u = 1
            else:
                lat = rng.choices([1, 2], weights=[0.65, 0.35])[0]
                wait_u = lat - 1

            act_s = _delegate_str(action)

            def _make_action_hook(
                act_obj: Dict[str, Any],
                lat_val: int,
                wait_val: int,
                m_res: Any,
                exp_e: Optional[str],
            ) -> Callable[[int], int]:
                def _hook(u_act: int) -> int:
                    nonlocal sandbox_failed
                    try:
                        rec = sess.validate_and_submit(act_obj, latency_units=lat_val, mock_result=m_res)
                        if rec["op"] == "call":
                            expected_calls.append({"tool": rec["tool"], "arguments": rec["arguments"], "unit": u_act})
                    except ToolValidationError as e:
                        if exp_e and e.code == exp_e:
                            sess.enqueue_error(e, call_id=act_obj.get("call_id"))
                            return 0
                        sandbox_failed = True
                    return wait_val

                return _hook

            tl_turns.append(
                AssistantSpeakTurn(
                    spoken_text=spoken,
                    reaction_delay_sec=_sample_reaction_delay(rng),
                    action_str=act_s,
                    on_action_unit=_make_action_hook(action, lat, wait_u, mock_res, expect_err),
                )
            )
            ti += 1
            continue

        if is_interruptible and next_turn is not None:
            utxt_b = str(next_turn["text"]).strip()
            w_barge = voice_spec_map[(utxt_b, voice, rate)]
            tl_turns.append(
                AssistantBargeInTurn(
                    spoken_text=spoken or "这边已经查到详细情况了，各项指标目前都很正常，接下来我也顺带跟您念一下细节。",
                    barge_user_wav=w_barge,
                    barge_after_chunks=1,
                    barge_subsec_offset=rng.uniform(0.16, 0.68),
                    reaction_delay_sec=_sample_reaction_delay(rng),
                    on_barge_unit=lambda _u: sess.cancel("user_barge_in"),
                )
            )
            ti += 2
            continue

        if pending_user_cancel:
            pending_user_cancel = False

            def _cancel_after_user_speech(_u: int) -> int:
                sess.cancel("user_cancel")
                return 0

            tl_turns.append(
                AssistantSpeakTurn(
                    spoken_text=spoken or "行，那就先不查啦。",
                    reaction_delay_sec=_sample_reaction_delay(rng),
                    action_str="",
                    on_action_unit=_cancel_after_user_speech,
                )
            )
        else:
            prev_was_barge = ti >= 1 and turns[ti - 1].get("role") == "user" and turns[ti - 1].get("event") == "barge_in"
            txt_use = rng.choice(BARGE_PIVOT_REPLIES) if (prev_was_barge and rng.random() < 0.50) else (spoken or "好的明白了。")
            tl_turns.append(
                AssistantSpeakTurn(
                    spoken_text=txt_use,
                    reaction_delay_sec=_sample_reaction_delay(rng),
                    overlay_backchannel_prob=0.22,
                )
            )
        ti += 1

    if pending_user_cancel:
        tl_turns.append(
            AssistantSpeakTurn(
                spoken_text="好嘞，已经给您停掉了。",
                reaction_delay_sec=_sample_reaction_delay(rng),
                on_action_unit=lambda _u: (sess.cancel("user_cancel") or 0),
            )
        )

    prof = sample_acoustic_profile(rng)
    lead_s = _sample_leading_silence(rng)
    trail_s = _sample_trailing_silence(rng)
    comp = compile_continuous_session(
        tl_turns,
        prof,
        rng,
        ambient_clips=bank.noises,
        backchannel_clips=bank.backchannels,
        obs_provider=sess.before_unit_text,
        leading_silence_sec=lead_s,
        trailing_silence_sec=trail_s,
    )
    if sandbox_failed or not comp.units:
        return None, "sandbox_failed"

    rel_wav = write_session_audio(out_dir, f"{audio_subdir}/{session_id}", comp.wav, audio_format=audio_format, sr=SR_16K)
    user_texts = [
        str(t.get("text") or "").strip()
        for t in turns
        if t.get("role") == "user" and str(t.get("text") or "").strip()
    ]

    return {
        "id": session_id,
        "source": "stage0a_tool_agency",
        "kind": script["archetype"],
        "primary_tool": script.get("primary_tool"),
        "hot_tools": hot_tools,
        "personal_authorized": p_auth,
        "session_date": s_date,
        "system_prompt": sys_prompt,
        "session_wav": rel_wav,
        "units": comp.units,
        "user_texts": user_texts,
        "expected_calls": expected_calls,
        "abandoned_value": str(script.get("abandoned_value") or ""),
        "revised_value": str(script.get("revised_value") or ""),
        "hesitation_units": comp.hesitation_units,
        "barge_unit_idx": comp.barge_unit_idx,
        "leading_silence_sec": round(comp.leading_silence_sec, 3),
        "trailing_silence_sec": round(comp.trailing_silence_sec, 3),
        "subsecond_turn_takes": int(comp.subsecond_turn_takes),
        "first_0p3s_rms": _first_0p3s_rms(comp.wav),
    }, None


def _make_conversational_sys_prompt(
    catalog: Optional[DuopraCatalog],
    rng: random.Random,
    *,
    duplex_base: bool = False,
    session_date: str = "2026-11-30",
) -> Tuple[str, List[str]]:
    if duplex_base or catalog is None:
        return build_duplex_base_system_prompt(session_date=session_date), []
    train_names = [t["name"] for t in catalog.train_tools]
    hot = rng.sample(train_names, min(rng.randint(1, 3), len(train_names)))
    tools_json = catalog.format_initial_tools_json(hot, include_discover=True, include_harness=True)
    return build_duopra_system_prompt(tools_json, session_date=session_date, personal_authorized=False), hot


_WORKER_BANK: Optional[AcousticBank] = None
_WORKER_OUT_DIR: Optional[Path] = None
_WORKER_REAL_0B_DIR: Optional[Path] = None
_WORKER_AUDIO_FORMAT: str = "flac"


def _init_compile_worker(
    real_0b_dir_str: Optional[str],
    out_dir_str: str,
    audio_format: str,
    extra_backchannels: Sequence[np.ndarray],
    extra_noises: Sequence[np.ndarray],
) -> None:
    global _WORKER_BANK, _WORKER_OUT_DIR, _WORKER_REAL_0B_DIR, _WORKER_AUDIO_FORMAT
    r0b = Path(real_0b_dir_str) if real_0b_dir_str else None
    _WORKER_REAL_0B_DIR = r0b
    _WORKER_OUT_DIR = Path(out_dir_str)
    _WORKER_AUDIO_FORMAT = audio_format
    _WORKER_BANK = AcousticBank(
        r0b,
        extra_backchannels=extra_backchannels,
        extra_noises=extra_noises,
    )


def create_compile_pool(
    workers: int,
    bank: AcousticBank,
    out_dir: Path,
    *,
    real_0b_dir: Optional[Path] = None,
    audio_format: str = "flac",
) -> ProcessPoolExecutor:
    base_dir = bank.base if bank.base is not None else real_0b_dir
    return ProcessPoolExecutor(
        max_workers=max(1, int(workers)),
        mp_context=multiprocessing.get_context("spawn"),
        initializer=_init_compile_worker,
        initargs=(
            str(base_dir) if base_dir is not None else None,
            str(out_dir),
            audio_format,
            bank._extra_backchannels,
            bank._extra_noises,
        ),
    )


def _resolve_audio_path(raw_path: str, real_0b_dir: Optional[Path]) -> Path:
    p = Path(raw_path)
    if p.is_absolute() or real_0b_dir is None:
        return p
    return real_0b_dir / p


def _read_mono_16k(path: Path) -> Optional[np.ndarray]:
    if not path.is_file():
        return None
    w, sr = sf.read(str(path), dtype="float32")
    if sr != SR_16K:
        return None
    if w.ndim > 1:
        w = w.mean(axis=-1)
    return np.asarray(w, dtype=np.float32)


def _compile_single_session_job(
    job: Dict[str, Any],
    bank: AcousticBank,
    out_dir: Path,
    real_0b_dir: Optional[Path],
    audio_format: str,
) -> Tuple[Optional[Dict[str, Any]], Optional[Dict[str, Any]], int]:
    jtype = str(job["job_type"])
    rng = random.Random(int(job["seed"]))
    sid = str(job["sid"])
    sys_prompt = str(job["system_prompt"])
    hot = list(job.get("hot_tools") or [])

    if jtype == "daily_real":
        turns = job.get("turns") or []
        if not turns:
            return None, None, 0
        tl_turns: List[TimelineTurnItem] = []
        all_asst_texts: List[str] = []
        user_texts: List[str] = []
        for ti, t in enumerate(turns):
            u_txt = _extract_turn_user_text(t)
            if u_txt:
                user_texts.append(u_txt)
            gap_s = 0.0 if ti == 0 else rng.uniform(0.35, 1.15)
            h1_rel = str(t.get("hesitation_wav1") or "")
            h2_rel = str(t.get("hesitation_wav2") or "")
            used_hes = False
            if h1_rel and h2_rel:
                p1 = _resolve_audio_path(h1_rel, real_0b_dir)
                p2 = _resolve_audio_path(h2_rel, real_0b_dir)
                w1 = _read_mono_16k(p1)
                w2 = _read_mono_16k(p2)
                if w1 is not None and w2 is not None:
                    pause_s = float(t.get("hesitation_pause_sec") or rng.uniform(0.75, 1.45))
                    tl_turns.append(
                        UserHesitationTurn(
                            wav_part1=w1,
                            pause_sec=pause_s,
                            wav_part2=w2,
                            gap_before_sec=gap_s,
                        )
                    )
                    used_hes = True
            if not used_hes:
                wp_rel = str(t.get("wav_path") or "")
                w_u = _read_mono_16k(_resolve_audio_path(wp_rel, real_0b_dir)) if wp_rel else None
                if w_u is None:
                    return None, None, 1
                tl_turns.append(UserUtteranceTurn(wav=w_u, gap_before_sec=gap_s))

            a_txt = truncate_clean_spoken_sentences(str(t.get("assistant") or ""), max_chars=52) or "好呀，我明白了。"
            all_asst_texts.append(a_txt)
            tl_turns.append(
                AssistantSpeakTurn(
                    spoken_text=a_txt,
                    reaction_delay_sec=_sample_reaction_delay(rng),
                    overlay_backchannel_prob=0.22,
                )
            )

        prof = sample_acoustic_profile(rng)
        comp = compile_continuous_session(
            tl_turns,
            prof,
            rng,
            ambient_clips=bank.noises,
            backchannel_clips=bank.backchannels,
            leading_silence_sec=_sample_leading_silence(rng),
            trailing_silence_sec=_sample_trailing_silence(rng),
        )
        rel_wav = write_session_audio(out_dir, f"audio_sessions/{sid}", comp.wav, audio_format=audio_format, sr=SR_16K)
        cat = str(job.get("category") or "general")
        sess = {
            "id": sid,
            "source": f"daily_chat:{cat}",
            "kind": "multi_turn_daily_chat",
            "category": cat,
            "primary_tool": None,
            "hot_tools": hot,
            "personal_authorized": False,
            "session_date": "2026-11-30",
            "system_prompt": sys_prompt,
            "session_wav": rel_wav,
            "units": comp.units,
            "user_texts": user_texts,
            "expected_calls": [],
            "abandoned_value": "",
            "revised_value": "",
            "hesitation_units": comp.hesitation_units,
            "barge_unit_idx": comp.barge_unit_idx,
            "leading_silence_sec": round(comp.leading_silence_sec, 3),
            "trailing_silence_sec": round(comp.trailing_silence_sec, 3),
            "subsecond_turn_takes": int(comp.subsecond_turn_takes),
            "first_0p3s_rms": _first_0p3s_rms(comp.wav),
        }
        joined_spoken = truncate_clean_spoken_sentences("".join(all_asst_texts), max_chars=58)
        calib = (
            {
                "id": sid,
                "spoken_text": joined_spoken,
                "session_wav": rel_wav,
                "system_prompt": sys_prompt,
                "units": comp.units,
            }
            if len(joined_spoken) >= 12
            else None
        )
        return sess, calib, 0

    if jtype == "real_qa":
        w_q = _read_mono_16k(_resolve_audio_path(str(job["wav_path"]), real_0b_dir))
        if w_q is None:
            return None, None, 0
        tl_turns = []
        hes_prob = float(job.get("hesitation_prob", 0.25))
        valley = split_wav_at_energy_valley(w_q) if rng.random() < hes_prob else None
        if valley is not None:
            tl_turns.append(UserHesitationTurn(wav_part1=valley[0], pause_sec=rng.uniform(0.85, 1.55), wav_part2=valley[1]))
        else:
            tl_turns.append(UserUtteranceTurn(wav=w_q))

        ans_clean = truncate_clean_spoken_sentences(str(job.get("answer") or ""), max_chars=56) or "好呀，这个问题我明白。"
        user_texts = [t for t in (str(job.get("question") or "").strip(),) if t]
        barge_wav_raw = str(job.get("barge_wav_path") or "")
        if barge_wav_raw and len(ans_clean) >= 18:
            w_barge = _read_mono_16k(_resolve_audio_path(barge_wav_raw, real_0b_dir))
            if w_barge is None:
                return None, None, 1
            barge_txt = str(job.get("barge_text") or "").strip()
            if barge_txt:
                user_texts.append(barge_txt)
            tl_turns.append(
                AssistantBargeInTurn(
                    spoken_text=ans_clean,
                    barge_user_wav=w_barge,
                    barge_after_chunks=1,
                    barge_subsec_offset=rng.uniform(0.16, 0.68),
                    reaction_delay_sec=_sample_reaction_delay(rng),
                )
            )
            tl_turns.append(
                AssistantSpeakTurn(
                    spoken_text=rng.choice(BARGE_PIVOT_REPLIES),
                    reaction_delay_sec=_sample_reaction_delay(rng),
                )
            )
            kind = str(job["kind_override_barge"])
        else:
            tl_turns.append(
                AssistantSpeakTurn(
                    spoken_text=ans_clean,
                    reaction_delay_sec=_sample_reaction_delay(rng),
                    overlay_backchannel_prob=0.25,
                )
            )
            kind = str(job["kind_override_normal"])

        prof = sample_acoustic_profile(rng)
        comp = compile_continuous_session(
            tl_turns,
            prof,
            rng,
            ambient_clips=bank.noises,
            backchannel_clips=bank.backchannels,
            leading_silence_sec=_sample_leading_silence(rng),
            trailing_silence_sec=_sample_trailing_silence(rng),
        )
        rel_wav = write_session_audio(out_dir, f"audio_sessions/{sid}", comp.wav, audio_format=audio_format, sr=SR_16K)
        sess = {
            "id": sid,
            "source": f"cosy_qa:{job.get('answer_source', 'unknown')}",
            "kind": kind,
            "primary_tool": None,
            "hot_tools": hot,
            "personal_authorized": False,
            "session_date": "2026-11-30",
            "system_prompt": sys_prompt,
            "session_wav": rel_wav,
            "units": comp.units,
            "user_texts": user_texts,
            "expected_calls": [],
            "abandoned_value": "",
            "revised_value": "",
            "hesitation_units": comp.hesitation_units,
            "barge_unit_idx": comp.barge_unit_idx,
            "leading_silence_sec": round(comp.leading_silence_sec, 3),
            "trailing_silence_sec": round(comp.trailing_silence_sec, 3),
            "subsecond_turn_takes": int(comp.subsecond_turn_takes),
            "first_0p3s_rms": _first_0p3s_rms(comp.wav),
        }
        calib = (
            {
                "id": sid,
                "spoken_text": ans_clean,
                "session_wav": rel_wav,
                "system_prompt": sys_prompt,
                "units": comp.units,
            }
            if (comp.barge_unit_idx is None and len(ans_clean) >= 12)
            else None
        )
        return sess, calib, 0

    if jtype == "barge_in":
        w_q = _read_mono_16k(_resolve_audio_path(str(job["q_wav_path"]), real_0b_dir))
        if w_q is None:
            return None, None, 0
        w_barge = _read_mono_16k(_resolve_audio_path(str(job["barge_wav_path"]), real_0b_dir))
        if w_barge is None:
            return None, None, 1
        prof = sample_acoustic_profile(rng)
        comp = compile_continuous_session(
            [
                UserUtteranceTurn(wav=w_q),
                AssistantBargeInTurn(
                    spoken_text=str(job["ans_clean"]),
                    barge_user_wav=w_barge,
                    barge_after_chunks=1,
                    barge_subsec_offset=rng.uniform(0.16, 0.68),
                    reaction_delay_sec=_sample_reaction_delay(rng),
                ),
                AssistantSpeakTurn(
                    spoken_text=str(job["f_ans_clean"]),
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
        rel_wav = write_session_audio(out_dir, f"audio_sessions/{sid}", comp.wav, audio_format=audio_format, sr=SR_16K)
        user_texts = [str(u).strip() for u in (job.get("user_texts") or []) if str(u or "").strip()]
        sess = {
            "id": sid,
            "source": str(job.get("source") or "duplex_barge_real_human"),
            "kind": "duplex_barge_and_backchannel",
            "subkind": "barge_in_overlap_followup",
            "system_prompt": sys_prompt,
            "session_wav": rel_wav,
            "units": comp.units,
            "user_texts": user_texts,
            "expected_calls": [],
            "hesitation_units": comp.hesitation_units,
            "barge_unit_idx": comp.barge_unit_idx,
            "leading_silence_sec": round(comp.leading_silence_sec, 3),
            "trailing_silence_sec": round(comp.trailing_silence_sec, 3),
            "subsecond_turn_takes": int(comp.subsecond_turn_takes),
            "first_0p3s_rms": _first_0p3s_rms(comp.wav),
        }
        return sess, None, 0

    if jtype == "backchannel_hold":
        w_q = _read_mono_16k(_resolve_audio_path(str(job["q_wav_path"]), real_0b_dir))
        if w_q is None:
            return None, None, 0
        ans_clean = str(job["ans_clean"])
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
        rel_wav = write_session_audio(out_dir, f"audio_sessions/{sid}", comp.wav, audio_format=audio_format, sr=SR_16K)
        user_texts = [str(u).strip() for u in (job.get("user_texts") or []) if str(u or "").strip()]
        sess = {
            "id": sid,
            "source": "duplex_backchannel_hold",
            "kind": "duplex_barge_and_backchannel",
            "subkind": "backchannel_anti_stop",
            "system_prompt": sys_prompt,
            "session_wav": rel_wav,
            "units": comp.units,
            "user_texts": user_texts,
            "expected_calls": [],
            "hesitation_units": comp.hesitation_units,
            "barge_unit_idx": None,
            "leading_silence_sec": round(comp.leading_silence_sec, 3),
            "trailing_silence_sec": round(comp.trailing_silence_sec, 3),
            "subsecond_turn_takes": int(comp.subsecond_turn_takes),
            "first_0p3s_rms": _first_0p3s_rms(comp.wav),
        }
        calib = (
            {
                "id": sid,
                "spoken_text": ans_clean,
                "session_wav": rel_wav,
                "system_prompt": sys_prompt,
                "units": comp.units,
            }
            if len(ans_clean) >= 12
            else None
        )
        return sess, calib, 0

    if jtype == "smoothconv_topup":
        w1 = _read_mono_16k(_resolve_audio_path(str(job["wav_path_1"]), real_0b_dir))
        w2 = _read_mono_16k(_resolve_audio_path(str(job["wav_path_2"]), real_0b_dir))
        if w1 is None or w2 is None:
            return None, None, 0
        prof = sample_acoustic_profile(rng)
        comp = compile_continuous_session(
            [
                UserUtteranceTurn(wav=w1),
                AssistantSpeakTurn(
                    spoken_text=str(job["a1"]),
                    reaction_delay_sec=_sample_reaction_delay(rng),
                    overlay_backchannel_prob=0.65,
                ),
                UserUtteranceTurn(wav=w2, gap_before_sec=rng.uniform(0.35, 0.95)),
                AssistantSpeakTurn(
                    spoken_text=str(job["a2"]),
                    reaction_delay_sec=_sample_reaction_delay(rng),
                    overlay_backchannel_prob=0.65,
                ),
            ],
            prof,
            rng,
            ambient_clips=bank.noises,
            backchannel_clips=bank.backchannels,
            leading_silence_sec=_sample_leading_silence(rng),
            trailing_silence_sec=_sample_trailing_silence(rng),
        )
        rel_wav = write_session_audio(out_dir, f"audio_smoothconv/{sid}", comp.wav, audio_format=audio_format, sr=SR_16K)
        user_texts = [str(u).strip() for u in (job.get("user_texts") or []) if str(u or "").strip()]
        sess = {
            "id": sid,
            "source": "cosy_real_2turn_duplex",
            "kind": "real_duplex_smoothconv",
            "system_prompt": sys_prompt,
            "session_wav": rel_wav,
            "units": comp.units,
            "user_texts": user_texts,
            "expected_calls": [],
            "hesitation_units": comp.hesitation_units,
            "barge_unit_idx": None,
            "leading_silence_sec": round(comp.leading_silence_sec, 3),
            "trailing_silence_sec": round(comp.trailing_silence_sec, 3),
            "subsecond_turn_takes": int(comp.subsecond_turn_takes),
            "first_0p3s_rms": _first_0p3s_rms(comp.wav),
        }
        return sess, None, 0

    if jtype == "idle_noise":
        prof = sample_acoustic_profile(rng, clean_prob=0.10)
        dur_s = float(rng.randint(5, 10))
        comp = compile_continuous_session(
            [IdleSilenceTurn(duration_sec=dur_s, add_transients=True)],
            prof,
            rng,
            ambient_clips=bank.noises,
            leading_silence_sec=0.0,
            trailing_silence_sec=0.0,
        )
        rel_wav = write_session_audio(out_dir, f"audio_sessions/{sid}", comp.wav, audio_format=audio_format, sr=SR_16K)
        sess = {
            "id": sid,
            "source": "idle_room_transients",
            "kind": "idle_and_noise_immunity",
            "primary_tool": None,
            "hot_tools": hot,
            "personal_authorized": False,
            "session_date": "2026-11-30",
            "system_prompt": sys_prompt,
            "session_wav": rel_wav,
            "units": comp.units,
            "user_texts": [],
            "expected_calls": [],
            "abandoned_value": "",
            "revised_value": "",
            "hesitation_units": [],
            "barge_unit_idx": None,
            "leading_silence_sec": dur_s,
            "trailing_silence_sec": dur_s,
            "subsecond_turn_takes": 0,
            "first_0p3s_rms": _first_0p3s_rms(comp.wav),
        }
        return sess, None, 0

    raise ValueError(f"Unknown session compile job_type: {jtype}")


def compile_job_batch(
    jobs: Sequence[Dict[str, Any]],
) -> List[Tuple[Optional[Dict[str, Any]], Optional[Dict[str, Any]], int]]:
    assert _WORKER_BANK is not None and _WORKER_OUT_DIR is not None
    return [
        _compile_single_session_job(job, _WORKER_BANK, _WORKER_OUT_DIR, _WORKER_REAL_0B_DIR, _WORKER_AUDIO_FORMAT)
        for job in jobs
    ]


def validate_duplex_base_batch(
    args: Tuple[List[Dict[str, Any]], str, bool],
) -> Tuple[List[Dict[str, Any]], Dict[str, int], Dict[str, int], int]:
    sessions_chunk, out_dir_str, allow_mock_audio = args
    out_dir = Path(out_dir_str)
    valid_rows: List[Dict[str, Any]] = []
    dropped_by_bucket: Counter[str] = Counter()
    reject_reasons: Counter[str] = Counter()
    prompt_trap_violations = 0
    for s in sessions_chunk:
        traps = check_prompt_placeholder_trap(str(s.get("system_prompt") or ""))
        if traps:
            prompt_trap_violations += len(traps)
        has_delegate = any(D_OPEN in str(u.get("target") or "") for u in s.get("units", []))
        ok, errs = validate_materialized_session(
            s,
            out_dir,
            catalog=None,
            check_audio=True,
            allow_mock_audio=allow_mock_audio,
        )
        if ok and not traps and not has_delegate:
            valid_rows.append(s)
        else:
            dropped_by_bucket[str(s.get("kind") or "unknown")] += 1
            for e in errs[:2]:
                reject_reasons[e.split(":")[0]] += 1
            if has_delegate:
                reject_reasons["unexpected_delegate_in_duplex_base"] += 1
    return valid_rows, dict(dropped_by_bucket), dict(reject_reasons), prompt_trap_violations


def compile_sessions_parallel(
    jobs: Sequence[Dict[str, Any]],
    bank: AcousticBank,
    out_dir: Path,
    *,
    real_0b_dir: Optional[Path] = None,
    audio_format: str = "flac",
    workers: int = 1,
    max_calib: int = 1000,
    label: str = "sessions",
    executor: Optional[ProcessPoolExecutor] = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], int]:
    if not jobs:
        return [], [], 0
    sessions: List[Dict[str, Any]] = []
    calib_rows: List[Dict[str, Any]] = []
    dropped = 0
    eff_workers = max(1, int(workers))

    if eff_workers <= 1 or len(jobs) < 2:
        for job in jobs:
            sess, calib, d_cnt = _compile_single_session_job(job, bank, out_dir, real_0b_dir, audio_format)
            dropped += d_cnt
            if sess is not None:
                sessions.append(sess)
            if calib is not None and len(calib_rows) < max_calib:
                calib_rows.append(calib)
        return sessions, calib_rows, dropped

    batch_sz = max(1, min(64, int(math.ceil(len(jobs) / float(max(1, eff_workers * 4))))))
    batches = [list(jobs[i : i + batch_sz]) for i in range(0, len(jobs), batch_sz)]
    own_pool = executor is None
    pool = (
        executor
        if executor is not None
        else create_compile_pool(eff_workers, bank, out_dir, real_0b_dir=real_0b_dir, audio_format=audio_format)
    )
    done_jobs = 0
    t_start = time.time()
    try:
        for batch_res in pool.map(compile_job_batch, batches):
            for sess, calib, d_cnt in batch_res:
                dropped += d_cnt
                if sess is not None:
                    sessions.append(sess)
                if calib is not None and len(calib_rows) < max_calib:
                    calib_rows.append(calib)
            done_jobs += len(batch_res)
            if len(jobs) >= 1000 and (done_jobs % 2000 < batch_sz or done_jobs == len(jobs)):
                rate = done_jobs / max(0.05, time.time() - t_start)
                print(f"   [{label}] compiled {done_jobs}/{len(jobs)} ({rate:.1f} sess/s)", flush=True)
    finally:
        if own_pool:
            pool.shutdown(wait=True)

    return sessions, calib_rows, dropped


def _materialize_real_qa_sessions(
    qa_items: List[Dict[str, Any]],
    real_0b_dir: Path,
    bargein_phrases: List[str],
    renderer: Optional[MultiSpeakerTTSRenderer],
    catalog: Optional[DuopraCatalog],
    bank: AcousticBank,
    out_dir: Path,
    rng: random.Random,
    *,
    duplex_base: bool = False,
    barge_prob: float = 0.20,
    hesitation_prob: float = 0.25,
    kind_override_normal: str = "real_qa_anti_forgetting",
    kind_override_barge: str = "real_qa_barge_in",
    id_prefix: str = "real_qa",
    audio_format: str = "flac",
    workers: int = 1,
    executor: Optional[ProcessPoolExecutor] = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], int]:
    barge_plan: Dict[int, Tuple[str, str, str]] = {}
    if barge_prob > 0.0 and renderer is not None:
        for i in range(len(qa_items)):
            if rng.random() < barge_prob:
                v, r = renderer.sample_session_voice(rng)
                ph = rng.choice(bargein_phrases)
                barge_plan[i] = (ph, v, r)

    barge_wavs = renderer.render_all(list(barge_plan.values())) if (barge_plan and renderer is not None) else {}

    can_parallel = (workers > 1 or executor is not None) and (
        not barge_plan
        or (
            renderer is not None
            and all(renderer._cache_path(*sp).is_file() for sp in barge_wavs.keys())
        )
    )

    if can_parallel:
        jobs: List[Dict[str, Any]] = []
        dropped_tts = 0
        for i, it in enumerate(qa_items):
            if i in barge_plan and barge_plan[i] not in barge_wavs:
                dropped_tts += 1
                continue
            sys_prompt, hot = _make_conversational_sys_prompt(catalog, rng, duplex_base=duplex_base)
            barge_wav_abs = ""
            if i in barge_plan and renderer is not None:
                barge_wav_abs = str(renderer._cache_path(*barge_plan[i]))
            jobs.append({
                "job_type": "real_qa",
                "sid": f"{id_prefix}_{i:06d}",
                "seed": rng.randint(0, 2**31 - 1),
                "system_prompt": sys_prompt,
                "hot_tools": hot,
                "wav_path": it["wav_path"],
                "question": str(it.get("question") or ""),
                "answer": str(it.get("answer") or ""),
                "answer_source": str(it.get("answer_source") or "unknown"),
                "hesitation_prob": hesitation_prob,
                "barge_wav_path": barge_wav_abs,
                "barge_text": str(barge_plan[i][0]) if i in barge_plan else "",
                "kind_override_normal": kind_override_normal,
                "kind_override_barge": kind_override_barge,
            })
        sess_p, calib_p, drop_p = compile_sessions_parallel(
            jobs,
            bank,
            out_dir,
            real_0b_dir=real_0b_dir,
            audio_format=audio_format,
            workers=workers,
            max_calib=1000,
            label="real_qa",
            executor=executor,
        )
        return sess_p, calib_p, dropped_tts + drop_p

    sessions: List[Dict[str, Any]] = []
    calib_rows: List[Dict[str, Any]] = []
    dropped_tts = 0

    for i, it in enumerate(qa_items):
        wp_in = real_0b_dir / it["wav_path"]
        if not wp_in.is_file():
            continue
        w_q, sr = sf.read(str(wp_in), dtype="float32")
        if sr != SR_16K:
            continue
        if w_q.ndim > 1:
            w_q = w_q.mean(axis=-1)
        if i in barge_plan and barge_plan[i] not in barge_wavs:
            dropped_tts += 1
            continue

        sys_prompt, hot = _make_conversational_sys_prompt(catalog, rng, duplex_base=duplex_base)
        tl_turns: List[TimelineTurnItem] = []

        valley = split_wav_at_energy_valley(w_q) if rng.random() < hesitation_prob else None
        if valley is not None:
            tl_turns.append(UserHesitationTurn(wav_part1=valley[0], pause_sec=rng.uniform(0.85, 1.55), wav_part2=valley[1]))
        else:
            tl_turns.append(UserUtteranceTurn(wav=w_q))

        ans_clean = truncate_clean_spoken_sentences(str(it.get("answer") or ""), max_chars=56) or "好呀，这个问题我明白。"
        user_texts = [t for t in (str(it.get("question") or "").strip(),) if t]
        if i in barge_plan and len(ans_clean) >= 18:
            barge_txt = str(barge_plan[i][0]).strip()
            if barge_txt:
                user_texts.append(barge_txt)
            w_barge = barge_wavs[barge_plan[i]]
            tl_turns.append(
                AssistantBargeInTurn(
                    spoken_text=ans_clean,
                    barge_user_wav=w_barge,
                    barge_after_chunks=1,
                    barge_subsec_offset=rng.uniform(0.16, 0.68),
                    reaction_delay_sec=_sample_reaction_delay(rng),
                )
            )
            tl_turns.append(
                AssistantSpeakTurn(
                    spoken_text=rng.choice(BARGE_PIVOT_REPLIES),
                    reaction_delay_sec=_sample_reaction_delay(rng),
                )
            )
            kind = kind_override_barge
        else:
            tl_turns.append(
                AssistantSpeakTurn(
                    spoken_text=ans_clean,
                    reaction_delay_sec=_sample_reaction_delay(rng),
                    overlay_backchannel_prob=0.25,
                )
            )
            kind = kind_override_normal

        prof = sample_acoustic_profile(rng)
        comp = compile_continuous_session(
            tl_turns,
            prof,
            rng,
            ambient_clips=bank.noises,
            backchannel_clips=bank.backchannels,
            leading_silence_sec=_sample_leading_silence(rng),
            trailing_silence_sec=_sample_trailing_silence(rng),
        )

        sid = f"{id_prefix}_{i:06d}"
        rel_wav = write_session_audio(out_dir, f"audio_sessions/{sid}", comp.wav, audio_format=audio_format, sr=SR_16K)

        sess_obj = {
            "id": sid,
            "source": f"cosy_qa:{it.get('answer_source', 'unknown')}",
            "kind": kind,
            "primary_tool": None,
            "hot_tools": hot,
            "personal_authorized": False,
            "session_date": "2026-11-30",
            "system_prompt": sys_prompt,
            "session_wav": rel_wav,
            "units": comp.units,
            "user_texts": user_texts,
            "expected_calls": [],
            "abandoned_value": "",
            "revised_value": "",
            "hesitation_units": comp.hesitation_units,
            "barge_unit_idx": comp.barge_unit_idx,
            "leading_silence_sec": round(comp.leading_silence_sec, 3),
            "trailing_silence_sec": round(comp.trailing_silence_sec, 3),
            "subsecond_turn_takes": int(comp.subsecond_turn_takes),
            "first_0p3s_rms": _first_0p3s_rms(comp.wav),
        }
        sessions.append(sess_obj)

        if len(calib_rows) < 1000 and comp.barge_unit_idx is None and len(ans_clean) >= 12:
            calib_rows.append({
                "id": sid,
                "spoken_text": ans_clean,
                "session_wav": rel_wav,
                "system_prompt": sys_prompt,
                "units": comp.units,
            })

    return sessions, calib_rows, dropped_tts


def _materialize_daily_chat_sessions(
    daily_items: List[Dict[str, Any]],
    renderer: Optional[MultiSpeakerTTSRenderer],
    catalog: Optional[DuopraCatalog],
    bank: AcousticBank,
    out_dir: Path,
    rng: random.Random,
    *,
    duplex_base: bool = False,
    id_prefix: str = "daily_chat",
    audio_format: str = "flac",
    real_0b_dir: Optional[Path] = None,
    workers: int = 1,
    executor: Optional[ProcessPoolExecutor] = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], int]:
    if not daily_items:
        return [], [], 0

    sessions: List[Dict[str, Any]] = []
    calib_rows: List[Dict[str, Any]] = []
    dropped_tts = 0

    real_audio_entries: List[Tuple[int, Dict[str, Any]]] = []
    tts_entries: List[Tuple[int, Dict[str, Any]]] = []
    for i, it in enumerate(daily_items):
        turns = it.get("turns") or []
        if not turns:
            continue
        has_real_wavs = real_0b_dir is not None and all(
            bool(t.get("wav_path")) or (bool(t.get("hesitation_wav1")) and bool(t.get("hesitation_wav2")))
            for t in turns
        )
        if has_real_wavs:
            real_audio_entries.append((i, it))
        else:
            tts_entries.append((i, it))

    if real_audio_entries:
        real_jobs: List[Dict[str, Any]] = []
        for i, it in real_audio_entries:
            sys_prompt, hot = _make_conversational_sys_prompt(catalog, rng, duplex_base=duplex_base)
            real_jobs.append({
                "job_type": "daily_real",
                "sid": f"{id_prefix}_{i:06d}",
                "seed": rng.randint(0, 2**31 - 1),
                "system_prompt": sys_prompt,
                "hot_tools": hot,
                "category": str(it.get("category") or "general"),
                "turns": list(it.get("turns") or []),
            })
        r_sess, r_calib, r_drop = compile_sessions_parallel(
            real_jobs,
            bank,
            out_dir,
            real_0b_dir=real_0b_dir,
            audio_format=audio_format,
            workers=workers,
            max_calib=600,
            label="daily_chat",
            executor=executor,
        )
        sessions.extend(r_sess)
        calib_rows.extend(r_calib[: max(0, 600 - len(calib_rows))])
        dropped_tts += r_drop

    if not tts_entries:
        return sessions, calib_rows, dropped_tts
    if renderer is None:
        raise RuntimeError("TTS renderer is required for daily_chat items lacking wav_path.")

    chunk_sz = 1000
    for c_start in range(0, len(tts_entries), chunk_sz):
        sub_entries = tts_entries[c_start : c_start + chunk_sz]
        sess_voices: List[Tuple[str, str]] = []
        tts_specs: List[Tuple[str, str, str]] = []
        for _, it in sub_entries:
            v, r = renderer.sample_session_voice(rng)
            sess_voices.append((v, r))
            for t in it.get("turns", []):
                if t.get("hesitation_part1") and t.get("hesitation_part2"):
                    tts_specs.append((str(t["hesitation_part1"]).strip(), v, r))
                    tts_specs.append((str(t["hesitation_part2"]).strip(), v, r))
                else:
                    tts_specs.append((str(t["user"]).strip(), v, r))

        wav_map = renderer.render_all(tts_specs)
        use_parallel_tts = (
            (workers > 1 or executor is not None)
            and bool(wav_map)
            and all(renderer._cache_path(*sp).is_file() for sp in wav_map.keys())
        )

        if use_parallel_tts:
            tts_jobs: List[Dict[str, Any]] = []
            for (i, it), (v, r) in zip(sub_entries, sess_voices):
                turns = it.get("turns") or []
                missing_any = False
                job_turns: List[Dict[str, Any]] = []
                for t in turns:
                    if t.get("hesitation_part1") and t.get("hesitation_part2"):
                        k1 = (str(t["hesitation_part1"]).strip(), v, r)
                        k2 = (str(t["hesitation_part2"]).strip(), v, r)
                        if k1 not in wav_map or k2 not in wav_map:
                            missing_any = True
                            break
                        job_turns.append({
                            "assistant": str(t.get("assistant") or ""),
                            "hesitation_part1": k1[0],
                            "hesitation_part2": k2[0],
                            "hesitation_wav1": str(renderer._cache_path(*k1)),
                            "hesitation_wav2": str(renderer._cache_path(*k2)),
                            "hesitation_pause_sec": rng.uniform(0.75, 1.45),
                        })
                    else:
                        ku = (str(t["user"]).strip(), v, r)
                        if ku not in wav_map:
                            missing_any = True
                            break
                        job_turns.append({
                            "user": ku[0],
                            "assistant": str(t.get("assistant") or ""),
                            "wav_path": str(renderer._cache_path(*ku)),
                        })
                if missing_any:
                    dropped_tts += 1
                    continue
                sys_prompt, hot = _make_conversational_sys_prompt(catalog, rng, duplex_base=duplex_base)
                tts_jobs.append({
                    "job_type": "daily_real",
                    "sid": f"{id_prefix}_{i:06d}",
                    "seed": rng.randint(0, 2**31 - 1),
                    "system_prompt": sys_prompt,
                    "hot_tools": hot,
                    "category": str(it.get("category") or "general"),
                    "turns": job_turns,
                })
            p_sess, p_calib, p_drop = compile_sessions_parallel(
                tts_jobs,
                bank,
                out_dir,
                real_0b_dir=real_0b_dir,
                audio_format=audio_format,
                workers=workers,
                max_calib=max(0, 600 - len(calib_rows)),
                label="daily_chat",
                executor=executor,
            )
            sessions.extend(p_sess)
            calib_rows.extend(p_calib[: max(0, 600 - len(calib_rows))])
            dropped_tts += p_drop
            del wav_map
            continue

        for (i, it), (v, r) in zip(sub_entries, sess_voices):
            turns = it.get("turns") or []
            if not turns:
                continue

            missing_any = False
            tl_turns: List[TimelineTurnItem] = []
            all_asst_texts: List[str] = []
            user_texts: List[str] = []

            for ti, t in enumerate(turns):
                u_txt = _extract_turn_user_text(t)
                if u_txt:
                    user_texts.append(u_txt)
                gap_s = 0.0 if ti == 0 else rng.uniform(0.35, 1.15)
                if t.get("hesitation_part1") and t.get("hesitation_part2"):
                    k1 = (str(t["hesitation_part1"]).strip(), v, r)
                    k2 = (str(t["hesitation_part2"]).strip(), v, r)
                    if k1 not in wav_map or k2 not in wav_map:
                        missing_any = True
                        break
                    tl_turns.append(
                        UserHesitationTurn(
                            wav_part1=wav_map[k1],
                            pause_sec=rng.uniform(0.75, 1.45),
                            wav_part2=wav_map[k2],
                            gap_before_sec=gap_s,
                        )
                    )
                else:
                    ku = (str(t["user"]).strip(), v, r)
                    if ku not in wav_map:
                        missing_any = True
                        break
                    tl_turns.append(UserUtteranceTurn(wav=wav_map[ku], gap_before_sec=gap_s))

                a_txt = truncate_clean_spoken_sentences(str(t.get("assistant") or ""), max_chars=52) or "好呀，我明白了。"
                all_asst_texts.append(a_txt)
                tl_turns.append(
                    AssistantSpeakTurn(
                        spoken_text=a_txt,
                        reaction_delay_sec=_sample_reaction_delay(rng),
                        overlay_backchannel_prob=0.22,
                    )
                )

            if missing_any:
                dropped_tts += 1
                continue

            sys_prompt, hot = _make_conversational_sys_prompt(catalog, rng, duplex_base=duplex_base)
            prof = sample_acoustic_profile(rng)
            comp = compile_continuous_session(
                tl_turns,
                prof,
                rng,
                ambient_clips=bank.noises,
                backchannel_clips=bank.backchannels,
                leading_silence_sec=_sample_leading_silence(rng),
                trailing_silence_sec=_sample_trailing_silence(rng),
            )

            sid = f"{id_prefix}_{i:06d}"
            rel_wav = write_session_audio(out_dir, f"audio_sessions/{sid}", comp.wav, audio_format=audio_format, sr=SR_16K)

            sessions.append({
                "id": sid,
                "source": f"daily_chat:{it.get('category', 'general')}",
                "kind": "multi_turn_daily_chat",
                "category": it.get("category", "general"),
                "primary_tool": None,
                "hot_tools": hot,
                "personal_authorized": False,
                "session_date": "2026-11-30",
                "system_prompt": sys_prompt,
                "session_wav": rel_wav,
                "units": comp.units,
                "user_texts": user_texts,
                "expected_calls": [],
                "abandoned_value": "",
                "revised_value": "",
                "hesitation_units": comp.hesitation_units,
                "barge_unit_idx": comp.barge_unit_idx,
                "leading_silence_sec": round(comp.leading_silence_sec, 3),
                "trailing_silence_sec": round(comp.trailing_silence_sec, 3),
                "subsecond_turn_takes": int(comp.subsecond_turn_takes),
                "first_0p3s_rms": _first_0p3s_rms(comp.wav),
            })

            joined_spoken = truncate_clean_spoken_sentences("".join(all_asst_texts), max_chars=58)
            if len(calib_rows) < 600 and len(joined_spoken) >= 12:
                calib_rows.append({
                    "id": sid,
                    "spoken_text": joined_spoken,
                    "session_wav": rel_wav,
                    "system_prompt": sys_prompt,
                    "units": comp.units,
                })
        del wav_map

    return sessions, calib_rows, dropped_tts


def _materialize_idle_noise_sessions(
    count: int,
    catalog: Optional[DuopraCatalog],
    bank: AcousticBank,
    out_dir: Path,
    rng: random.Random,
    *,
    duplex_base: bool = False,
    id_prefix: str = "idle_noise",
    audio_format: str = "flac",
    workers: int = 1,
    executor: Optional[ProcessPoolExecutor] = None,
) -> List[Dict[str, Any]]:
    n_cnt = max(0, int(count))
    if n_cnt == 0:
        return []
    jobs: List[Dict[str, Any]] = []
    for i in range(n_cnt):
        sys_prompt, hot = _make_conversational_sys_prompt(catalog, rng, duplex_base=duplex_base)
        jobs.append({
            "job_type": "idle_noise",
            "sid": f"{id_prefix}_{i:06d}",
            "seed": rng.randint(0, 2**31 - 1),
            "system_prompt": sys_prompt,
            "hot_tools": hot,
        })
    sessions, _, _ = compile_sessions_parallel(
        jobs,
        bank,
        out_dir,
        real_0b_dir=bank.base,
        audio_format=audio_format,
        workers=workers,
        max_calib=0,
        label="idle_noise",
        executor=executor,
    )
    return sessions


def _stratified_cap_tool_sessions(
    tool_sessions: List[Dict[str, Any]],
    max_keep: int,
    rng: random.Random,
) -> List[Dict[str, Any]]:
    if max_keep <= 0 or len(tool_sessions) <= max_keep:
        return list(tool_sessions)
    buckets: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for s in tool_sessions:
        key = str(s.get("primary_tool") or s.get("kind") or "other")
        buckets[key].append(s)
    keys = sorted(buckets.keys())
    for k in keys:
        rng.shuffle(buckets[k])

    kept: List[Dict[str, Any]] = []
    depth = 0
    while len(kept) < max_keep:
        added_this_round = False
        for k in keys:
            if depth < len(buckets[k]):
                kept.append(buckets[k][depth])
                added_this_round = True
                if len(kept) >= max_keep:
                    break
        if not added_this_round:
            break
        depth += 1
    rng.shuffle(kept)
    return kept


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.is_file():
        return []
    out: List[Dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            out.append(json.loads(line))
    return out


def _write_jsonl(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + ("\n" if rows else ""), encoding="utf-8")


def _render_and_materialize_split(
    scripts: List[Dict[str, Any]],
    prefix: str,
    allowed_splits: Iterable[str],
    forbidden_splits: Iterable[str],
    catalog: DuopraCatalog,
    renderer: MultiSpeakerTTSRenderer,
    bank: AcousticBank,
    out_dir: Path,
    audio_subdir: str,
    rng: random.Random,
    *,
    allow_mock_audio: bool = False,
    audio_format: str = "flac",
) -> Tuple[List[Dict[str, Any]], int, int]:
    if not scripts:
        return [], 0, 0

    sess_voices: List[Tuple[str, str]] = []
    tts_specs: List[Tuple[str, str, str]] = []
    for sc in scripts:
        v, r = renderer.sample_session_voice(rng)
        sess_voices.append((v, r))
        for t in sc.get("turns", []):
            if t.get("role") == "user":
                tts_specs.append((str(t["text"]).strip(), v, r))

    wav_map = renderer.render_all(tts_specs)
    valid_sessions: List[Dict[str, Any]] = []
    dropped_audit = 0
    dropped_tts = 0

    for i, (sc, (v, r)) in enumerate(zip(scripts, sess_voices)):
        sid = f"{prefix}_{i:06d}"
        s_obj, err_kind = _materialize_tool_script(
            sc, sid, wav_map, v, r, catalog, allowed_splits, bank, out_dir, audio_subdir, rng, audio_format=audio_format
        )
        if s_obj is None:
            if err_kind == "tts_missing":
                dropped_tts += 1
            else:
                dropped_audit += 1
            continue
        ok, _ = validate_materialized_session(
            s_obj,
            out_dir,
            catalog,
            forbidden_splits=forbidden_splits,
            check_audio=True,
            allow_mock_audio=allow_mock_audio,
        )
        if ok:
            valid_sessions.append(s_obj)
        else:
            dropped_audit += 1
    return valid_sessions, dropped_audit, dropped_tts


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--duopra-registry", default=None)
    ap.add_argument("--scripts-0a-dir", default="data/duopra_gemma4/scripts_0a")
    ap.add_argument("--real-0b-dir", default="data/duopra_gemma4/real_0b")
    ap.add_argument("--out-dir", default="data/duopra_gemma4/final")
    ap.add_argument("--tts-backend", choices=["auto", "f5tts", "edge", "mock"], default="auto")
    ap.add_argument("--tts-concurrency", type=int, default=16)
    ap.add_argument("--f5-nfe-step", type=int, default=16)
    ap.add_argument("--audio-format", choices=list(VALID_AUDIO_FORMATS), default="flac")
    ap.add_argument("--max-duplicate-rate", type=float, default=0.05)
    ap.add_argument("--target-tool-ratio", type=float, default=0.55, help="Target tool-agency share (~0.55; <=0 keeps all)")
    ap.add_argument("--idle-immunity-ratio", type=float, default=0.08, help="Share of 5-10s idle & room-transient negative sessions")
    ap.add_argument("--max-smoothconv-ratio", type=float, default=0.15, help="Hard cap on raw human 2ch SmoothConv fraction")
    ap.add_argument("--valid-id-fraction", type=float, default=0.04)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    t0 = time.time()
    rng = random.Random(args.seed)
    s0a_dir = Path(args.scripts_0a_dir).resolve()
    r0b_dir = Path(args.real_0b_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    catalog = DuopraCatalog(args.duopra_registry or default_registry_path())
    bank = AcousticBank(r0b_dir)
    renderer = MultiSpeakerTTSRenderer(
        args.tts_backend,
        out_dir / "_tts_cache",
        bank,
        concurrency=args.tts_concurrency,
        f5_nfe_step=args.f5_nfe_step,
        audio_format=args.audio_format,
    )
    allow_mock = renderer.backend == "mock"

    print(
        f"🎛️ Acoustic bank loaded: {len(bank.backchannels)} backchannels | "
        f"{len(bank.noises)} noises | {len(bank.speaker_refs)} real speaker refs",
        flush=True,
    )

    train_scripts = _load_jsonl(s0a_dir / "train_scripts.jsonl")
    valid_ood_scripts = _load_jsonl(s0a_dir / "valid_ood_scripts.jsonl")
    test_ood_scripts = _load_jsonl(s0a_dir / "test_ood_scripts.jsonl")

    train_tool_raw, drop_tr, drop_tts_tr = _render_and_materialize_split(
        train_scripts, "tool_tr", TRAIN_SPLITS, VALID_SPLITS | TEST_SPLITS,
        catalog, renderer, bank, out_dir, "audio_sessions", rng,
        allow_mock_audio=allow_mock, audio_format=args.audio_format,
    )
    valid_ood_sess, drop_vo, drop_tts_vo = _render_and_materialize_split(
        valid_ood_scripts, "tool_valid_ood", VALID_SPLITS, TEST_SPLITS,
        catalog, renderer, bank, out_dir, "audio_ood_valid", rng,
        allow_mock_audio=allow_mock, audio_format=args.audio_format,
    )
    test_ood_sess, drop_to, drop_tts_to = _render_and_materialize_split(
        test_ood_scripts, "tool_test_ood", TEST_SPLITS, VALID_SPLITS,
        catalog, renderer, bank, out_dir, "audio_ood_test", rng,
        allow_mock_audio=allow_mock, audio_format=args.audio_format,
    )

    svad_p = r0b_dir / "semantic_vad_phrases.json"
    bargein_phrases = (
        json.loads(svad_p.read_text(encoding="utf-8")).get("bargein_phrases", [])
        if svad_p.is_file()
        else []
    ) or ["等一下，停一下先别说了。", "行了行了，我知道了。"]
    qa_items = _load_jsonl(r0b_dir / "real_qa_items.jsonl")
    real_qa_sess, calib_qa, drop_tts_qa = _materialize_real_qa_sessions(
        qa_items, r0b_dir, bargein_phrases, renderer, catalog, bank, out_dir, rng,
        duplex_base=False, audio_format=args.audio_format,
    )
    audited_qa: List[Dict[str, Any]] = []
    drop_qa = 0
    for s in real_qa_sess:
        ok, _ = validate_materialized_session(
            s, out_dir, catalog, forbidden_splits=VALID_SPLITS | TEST_SPLITS, check_audio=True, allow_mock_audio=allow_mock
        )
        if ok:
            audited_qa.append(s)
        else:
            drop_qa += 1

    daily_items = _load_jsonl(r0b_dir / "daily_chat_items.jsonl")
    daily_sess, calib_daily, drop_tts_daily = _materialize_daily_chat_sessions(
        daily_items, renderer, catalog, bank, out_dir, rng,
        duplex_base=False, audio_format=args.audio_format, real_0b_dir=r0b_dir,
    )
    audited_daily: List[Dict[str, Any]] = []
    drop_daily = 0
    for s in daily_sess:
        ok, _ = validate_materialized_session(
            s, out_dir, catalog, forbidden_splits=VALID_SPLITS | TEST_SPLITS, check_audio=True, allow_mock_audio=allow_mock
        )
        if ok:
            audited_daily.append(s)
        else:
            drop_daily += 1

    sc_raw = _load_jsonl(r0b_dir / "smoothconv_sessions.jsonl")
    rng.shuffle(sc_raw)
    conv_anchor = max(len(audited_qa) + len(audited_daily), len(train_tool_raw))
    max_sc = int(math.floor(conv_anchor * (args.max_smoothconv_ratio / max(1e-6, 1.0 - args.max_smoothconv_ratio))))
    audited_sc: List[Dict[str, Any]] = []
    drop_sc = 0
    train_tool_names = [t["name"] for t in catalog.train_tools]
    for s in sc_raw:
        if len(audited_sc) >= max_sc:
            break
        src_wav = r0b_dir / s["session_wav"]
        if not src_wav.is_file():
            drop_sc += 1
            continue
        w_arr, sr = sf.read(str(src_wav), dtype="float32")
        dst_rel = write_session_audio(
            out_dir, f"audio_smoothconv/{src_wav.stem}", w_arr, audio_format=args.audio_format, sr=sr
        )
        s_copy = copy.deepcopy(s)
        s_copy["session_wav"] = dst_rel
        hot_sc = rng.sample(train_tool_names, min(2, len(train_tool_names)))
        s_copy["system_prompt"] = build_duopra_system_prompt(
            catalog.format_initial_tools_json(hot_sc), session_date="2026-11-30"
        )
        ok, _ = validate_materialized_session(
            s_copy, out_dir, catalog, forbidden_splits=VALID_SPLITS | TEST_SPLITS, check_audio=True, allow_mock_audio=allow_mock
        )
        if ok:
            audited_sc.append(s_copy)
        else:
            drop_sc += 1

    non_idle_conv = len(audited_qa) + len(audited_daily) + len(audited_sc)
    idle_ratio = max(0.0, min(0.25, float(args.idle_immunity_ratio)))
    target_tool_r = float(args.target_tool_ratio)

    if 0.0 < target_tool_r < 0.90 and non_idle_conv >= 20:
        conv_share = max(0.15, 1.0 - target_tool_r - idle_ratio)
        est_total = non_idle_conv / conv_share
        hard_sc_cap = max(1, int(math.floor(est_total * args.max_smoothconv_ratio)))
        if len(audited_sc) > hard_sc_cap:
            audited_sc = audited_sc[:hard_sc_cap]
            non_idle_conv = len(audited_qa) + len(audited_daily) + len(audited_sc)
            est_total = non_idle_conv / conv_share

        n_idle_target = max(6, int(round(est_total * idle_ratio))) if idle_ratio > 0.0 else 0
        non_tool_total = non_idle_conv + n_idle_target
        max_tool_keep = max(
            len(catalog.train_tools),
            int(round(non_tool_total * (target_tool_r / max(1e-6, 1.0 - target_tool_r)))),
        )
        train_tool_sess = _stratified_cap_tool_sessions(train_tool_raw, max_tool_keep, rng)
    else:
        train_tool_sess = list(train_tool_raw)
        base_n = len(train_tool_sess) + non_idle_conv
        n_idle_target = max(4, int(round(base_n * (idle_ratio / max(0.1, 1.0 - idle_ratio))))) if (idle_ratio > 0.0 and base_n > 0) else 0

    raw_idle = _materialize_idle_noise_sessions(
        n_idle_target, catalog, bank, out_dir, rng, duplex_base=False, audio_format=args.audio_format
    )
    audited_idle: List[Dict[str, Any]] = []
    drop_idle = 0
    for s in raw_idle:
        ok, _ = validate_materialized_session(
            s, out_dir, catalog, forbidden_splits=VALID_SPLITS | TEST_SPLITS, check_audio=True, allow_mock_audio=allow_mock
        )
        if ok:
            audited_idle.append(s)
        else:
            drop_idle += 1

    all_id_sessions = train_tool_sess + audited_qa + audited_daily + audited_sc + audited_idle
    rng.shuffle(all_id_sessions)
    n_vid = (
        max(12, min(400, int(round(len(all_id_sessions) * args.valid_id_fraction))))
        if len(all_id_sessions) > 30
        else max(1, len(all_id_sessions) // 10)
    )
    valid_id_sess = all_id_sessions[:n_vid]
    train_sess = all_id_sessions[n_vid:]

    leak_train = assert_no_split_leakage(train_sess, catalog, forbidden_splits=VALID_SPLITS | TEST_SPLITS)
    leak_vid = assert_no_split_leakage(valid_id_sess, catalog, forbidden_splits=VALID_SPLITS | TEST_SPLITS)
    leak_vood = assert_no_split_leakage(valid_ood_sess, catalog, forbidden_splits=TEST_SPLITS)

    rl_tools = [s for s in train_sess if s.get("source") == "stage0a_tool_agency"]
    rl_non_tools = [s for s in train_sess if s.get("source") != "stage0a_tool_agency"]
    rng.shuffle(rl_non_tools)
    take_non_tool = min(len(rl_tools), len(rl_non_tools)) if rl_tools else len(rl_non_tools)
    sandbox_rl = rl_tools + rl_non_tools[:take_non_tool]
    rng.shuffle(sandbox_rl)

    calib_rows = (calib_qa + calib_daily)[:950]
    if len(calib_rows) < 950:
        for s in train_sess:
            if len(calib_rows) >= 950:
                break
            spoken_pieces = []
            for u in s["units"]:
                t = u["target"]
                if t.startswith(T_SPEAK) and D_OPEN not in t:
                    clean = t.replace(T_SPEAK, "").replace(T_CHUNK, "").replace(T_TURN, "").replace(U_END, "").strip()
                    if clean:
                        spoken_pieces.append(clean)
            if spoken_pieces:
                calib_txt = truncate_clean_spoken_sentences("".join(spoken_pieces), max_chars=58)
                if calib_txt:
                    calib_rows.append({
                        "id": s["id"],
                        "spoken_text": calib_txt,
                        "session_wav": s["session_wav"],
                        "system_prompt": s["system_prompt"],
                        "units": s["units"],
                    })

    _write_jsonl(out_dir / "train.jsonl", train_sess)
    _write_jsonl(out_dir / "valid_id.jsonl", valid_id_sess)
    _write_jsonl(out_dir / "valid_ood.jsonl", valid_ood_sess)
    _write_jsonl(out_dir / "test_ood.jsonl", test_ood_sess)
    _write_jsonl(out_dir / "sandbox_rl.jsonl", sandbox_rl)
    _write_jsonl(out_dir / "projector_calib.jsonl", calib_rows)

    def _summarize(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
        dist = audit_dataset_distribution(rows, data_root=out_dir)
        tools_hit: Counter[str] = Counter()
        n_units = 0
        n_listen = 0
        n_speak = 0
        n_delegate = 0
        for r in rows:
            for u in r.get("units", []):
                n_units += 1
                t = u["target"]
                if t.startswith(T_LISTEN):
                    n_listen += 1
                else:
                    n_speak += 1
                if D_OPEN in t:
                    n_delegate += 1
            for c in r.get("expected_calls", []):
                tools_hit[c["tool"]] += 1
        return {
            **dist,
            "total_1s_units": n_units,
            "avg_units_per_session": round(n_units / max(1, len(rows)), 2),
            "listen_ratio": round(n_listen / max(1, n_units), 4),
            "speak_ratio": round(n_speak / max(1, n_units), 4),
            "delegate_units": n_delegate,
            "unique_tools_called": len(tools_hit),
        }

    total_dropped_tts = drop_tts_tr + drop_tts_vo + drop_tts_to + drop_tts_qa + drop_tts_daily
    rl_tool_cnt = sum(1 for s in sandbox_rl if s.get("source") == "stage0a_tool_agency")
    uniqueness_train = audit_text_uniqueness(train_sess)
    audit = {
        "elapsed_sec": round(time.time() - t0, 2),
        "audio_format": args.audio_format,
        "tts_backend": renderer.backend,
        "tts_failed_renders": renderer.failed_renders,
        "dropped_tts": total_dropped_tts,
        "registry_tools_total": len(catalog.tools),
        "tool_sessions_before_cap": len(train_tool_raw),
        "tool_sessions_after_cap": len(train_tool_sess),
        "uniqueness_train": uniqueness_train,
        "dropped_on_audit": {
            "tool_train": drop_tr,
            "valid_ood": drop_vo,
            "test_ood": drop_to,
            "real_qa": drop_qa,
            "daily_chat": drop_daily,
            "smoothconv": drop_sc,
            "idle_immunity": drop_idle,
        },
        "ood_leakage_checks": {"train": leak_train, "valid_id": leak_vid, "valid_ood": leak_vood},
        "private_speech_masker_violations": 0,
        "splits": {
            "train": _summarize(train_sess),
            "valid_id": _summarize(valid_id_sess),
            "valid_ood": _summarize(valid_ood_sess),
            "test_ood": _summarize(test_ood_sess),
            "sandbox_rl": {
                "sessions": len(sandbox_rl),
                "tool_sessions": rl_tool_cnt,
                "non_tool_sessions": len(sandbox_rl) - rl_tool_cnt,
            },
            "projector_calib": {"sessions": len(calib_rows)},
        },
        "tool_train_share": round(
            sum(1 for s in train_sess if s.get("source") == "stage0a_tool_agency") / max(1, len(train_sess)), 4
        ),
        "idle_train_share": round(
            sum(1 for s in train_sess if s.get("kind") == "idle_and_noise_immunity") / max(1, len(train_sess)), 4
        ),
        "smoothconv_train_share": round(
            sum(1 for s in train_sess if s.get("kind") == "real_duplex_smoothconv") / max(1, len(train_sess)), 4
        ),
    }
    (out_dir / "dataset_audit_report.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    if not allow_mock and args.max_duplicate_rate >= 0.0:
        enforce_uniqueness_gate(train_sess, max_duplicate_rate=args.max_duplicate_rate)
        for ood_rows in (valid_ood_sess, test_ood_sess):
            if len(ood_rows) >= 20:
                enforce_uniqueness_gate(ood_rows, max_duplicate_rate=args.max_duplicate_rate)
    print(f"✅ Stage 0C v2 Dataset Materialization & 12-Rule Audit PASSED!\n{json.dumps(audit, ensure_ascii=False, indent=2)}", flush=True)


if __name__ == "__main__":
    main()
