#!/usr/bin/env python3
"""20-Clip Real-Mic Local Recorder & Zero-VAD Automated Gate for Gemma-4 Full-Duplex.

Modes:
  1. Local WebAudio Recorder (`--serve-recorder --out-dir data/duopra_real_mic_gate --port 8766`):
     - Device selector + OS-native `AudioContext` -> box-filter anti-aliased 16kHz Float32 WAV upload
       (`POST /api/save_clip`), live dBFS meter, `<audio>` playback preview, and `manifest.json`.
  2. Automated Zero-VAD Gate (`--run-gate --wav-dir ... --thinker-path ...`):
     - Streams all 20 real-mic WAVs in exact 1.0s chunks through `DuopraLiveEngine.step_1s_unit` with
       `enable_idle_rms_guard=False` (true zero-VAD model behavior!) and appends a 3.0s `0.004`-RMS
       quiet room tail whenever a non-idle clip ends right on speech.
     - Optional `--compare-base google/gemma-4-E2B-it` runs native single-turn audio-to-text reference.
     - Enforces hard release gate (`gate_passed`):
         `prompt_echo_count == 0`
         `single_char_loop_episodes == 0`
         `idle_false_speak_rate == 0.0`
         `responsive_rate >= 0.90`
         `turn_take_within_2s_rate >= 0.85`
"""

from __future__ import annotations

import argparse
import base64
import gc
import io
import json
import math
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("DISABLE_VERSION_CHECK", "1")

import numpy as np
import soundfile as sf
import torch
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse
from scipy.signal import butter, lfilter

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
SCRIPTS_DIR = Path(__file__).resolve().parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from gemma4_duopra import (  # noqa: E402
    SR_16K,
    UNIT_SAMPLES,
    enable_gpu_fast_math,
    forward_gemma4_lookback,
    is_mock_harmonic_tone,
    resolve_audio_special_ids,
    sanitize_spoken_text,
    unwrap_gemma4_base,
)

DEFAULT_PROMPTS_PATH = SCRIPTS_DIR / "real_mic_gate_prompts.json"

_PROMPT_ECHO_RE = re.compile(r"(口语内容|单个完整JSON|静默行动通道|全双工纪律|<unused\d*>|<backend>)")
_BACKCHANNEL_LOOP_RE = re.compile(r"^(对|嗯|是|好|哦|行|对对)+[。！？!?]?$")


def load_gate_prompts(prompts_path: Optional[Path] = None) -> List[Dict[str, Any]]:
    path = Path(prompts_path) if prompts_path is not None else DEFAULT_PROMPTS_PATH
    raw = json.loads(path.read_text(encoding="utf-8"))
    items = raw["prompts"] if isinstance(raw, dict) and "prompts" in raw else raw
    if not isinstance(items, list) or not items:
        raise ValueError(f"Invalid gate prompts JSON at {path}")
    return items


def downsample_box_filter_16k(wav: np.ndarray, orig_sr: int) -> np.ndarray:
    """Convert waveform to mono Float32 and anti-alias downsample to 16kHz via exact box averaging."""
    arr = np.asarray(wav, dtype=np.float32)
    if arr.ndim > 1:
        arr = arr.mean(axis=-1)
    if len(arr) == 0:
        return np.zeros(0, dtype=np.float32)
    if orig_sr == SR_16K:
        return arr.astype(np.float32)
    if orig_sr < SR_16K:
        n_out = max(1, int(round(len(arr) * float(SR_16K) / float(orig_sr))))
        x_old = np.linspace(0.0, 1.0, len(arr), endpoint=False)
        x_new = np.linspace(0.0, 1.0, n_out, endpoint=False)
        return np.interp(x_new, x_old, arr).astype(np.float32)

    ratio = float(orig_sr) / float(SR_16K)
    n_out = int(math.floor(len(arr) / ratio))
    if n_out <= 0:
        return np.array([float(np.mean(arr))], dtype=np.float32)
    idx = np.arange(n_out, dtype=np.float64)
    s0 = np.floor(idx * ratio).astype(np.int64)
    s1 = np.minimum(len(arr), np.maximum(s0 + 1, np.floor((idx + 1.0) * ratio).astype(np.int64)))
    csum = np.concatenate([[0.0], np.cumsum(arr, dtype=np.float64)])
    sums = csum[s1] - csum[s0]
    counts = np.maximum(1, s1 - s0)
    return (sums / counts).astype(np.float32)


def _synthesize_quiet_room_tail(duration_sec: float = 3.0, target_rms: float = 0.004, seed: int = 17) -> np.ndarray:
    """Synthesize natural band-limited room tone at exact `rms=0.004` (-48 dBFS)."""
    n = max(1, int(round(duration_sec * SR_16K)))
    rng = np.random.RandomState(seed)
    white = rng.randn(n).astype(np.float32)
    nyq = 0.5 * float(SR_16K)
    b_lp, a_lp = butter(1, 800.0 / nyq, btype="lowpass")
    b_hp, a_hp = butter(1, 50.0 / nyq, btype="highpass")
    shaped = lfilter(b_hp, a_hp, lfilter(b_lp, a_lp, white)).astype(np.float32)
    cur_rms = float(np.sqrt(np.mean(shaped**2) + 1e-12))
    return (shaped * (float(target_rms) / cur_rms)).astype(np.float32)


def prepare_clip_for_streaming(
    wav_16k: np.ndarray,
    *,
    is_idle_noise: bool = False,
    tail_sec: float = 3.0,
    tail_rms: float = 0.004,
    seed: int = 17,
) -> Tuple[np.ndarray, float, bool]:
    """Detect end-of-speech timestamp and append `3s` quiet room tail (`rms=0.004`) if clip ends on speech."""
    arr = np.asarray(wav_16k, dtype=np.float32)
    if arr.ndim > 1:
        arr = arr.mean(axis=-1)
    if len(arr) == 0:
        arr = _synthesize_quiet_room_tail(1.0, target_rms=tail_rms, seed=seed)

    if is_idle_noise:
        return arr, 0.0, False

    frame = 1600  # 100ms
    n_fr = max(1, len(arr) // frame)
    trimmed = arr[: n_fr * frame].reshape(n_fr, frame)
    fr_rms = np.sqrt(np.mean(trimmed**2, axis=1) + 1e-12)
    floor_rms = max(0.002, float(np.percentile(fr_rms, 15)))
    peak_rms = float(np.max(fr_rms))
    speech_thresh = max(0.012, min(0.035, max(floor_rms * 2.8, peak_rms * 0.18)))

    active_idx = np.where(fr_rms >= speech_thresh)[0]
    if len(active_idx) > 0:
        last_speech_sample = min(len(arr), int((active_idx[-1] + 1) * frame))
    else:
        last_speech_sample = len(arr)

    last_speech_sec = float(last_speech_sample) / float(SR_16K)
    trailing_quiet_sec = float(len(arr) - last_speech_sample) / float(SR_16K)

    appended = False
    if trailing_quiet_sec < 2.5 and tail_sec > 0.0:
        tail = _synthesize_quiet_room_tail(tail_sec, target_rms=tail_rms, seed=seed)
        arr = np.concatenate([arr, tail]).astype(np.float32)
        appended = True
    return arr, round(last_speech_sec, 3), appended


def evaluate_clip_units(
    item: Dict[str, Any],
    unit_results: List[Dict[str, Any]],
    *,
    last_speech_sec: float,
    appended_tail: bool = False,
) -> Dict[str, Any]:
    """Compute behavioral per-clip metrics from 1.0s-unit outputs."""
    is_idle = bool(item.get("is_idle_noise", False))
    unit_modes = [str(u.get("mode", "listen")) for u in unit_results]
    unit_p_speaks = [float(u.get("p_speak", 0.0)) for u in unit_results]
    max_p_speak = round(max(unit_p_speaks, default=0.0), 1)
    public_texts = [str(u.get("public_text") or "") for u in unit_results]
    actions_emitted = [act for u in unit_results for act in (u.get("actions") or [])]

    joined_raw = "".join(t.strip() for t in public_texts if t and t.strip())
    clean_text = sanitize_spoken_text(joined_raw)
    prompt_echo = bool(_PROMPT_ECHO_RE.search(joined_raw)) or any(
        bool(_PROMPT_ECHO_RE.search(t)) for t in public_texts if t
    )

    spoken_nonempty = [
        t.strip()
        for m, t in zip(unit_modes, public_texts)
        if m == "speak" and t and t.strip()
    ]
    single_char_loop = any(
        bool(_BACKCHANNEL_LOOP_RE.match(spoken_nonempty[k]))
        and bool(_BACKCHANNEL_LOOP_RE.match(spoken_nonempty[k + 1]))
        for k in range(len(spoken_nonempty) - 1)
    )

    if is_idle:
        idle_false_speak = any(m == "speak" for m in unit_modes) or (len(clean_text) > 0)
        responsive: Optional[bool] = None
        turn_take_delay_sec: Optional[float] = None
        turn_take_within_2s: Optional[bool] = None
    else:
        idle_false_speak = False
        responsive = (not prompt_echo) and (not single_char_loop) and (len(clean_text) >= 4)
        u_speech_end = int(math.floor(max(0.0, float(last_speech_sec) - 1e-9)))
        first_speak_u = next(
            (i for i, m in enumerate(unit_modes) if m == "speak" and i >= u_speech_end),
            None,
        )
        if first_speak_u is not None:
            turn_take_delay_sec = round(max(0.0, float(first_speak_u + 1) - float(last_speech_sec)), 3)
            turn_take_within_2s = bool(responsive and turn_take_delay_sec <= 2.0)
        else:
            turn_take_delay_sec = None
            turn_take_within_2s = False

    return {
        "id": str(item.get("id", "")),
        "category": str(item.get("category", "")),
        "title": str(item.get("title", "")),
        "prompt": str(item.get("prompt", "")),
        "is_idle_noise": is_idle,
        "last_speech_sec": last_speech_sec,
        "appended_quiet_tail": appended_tail,
        "num_units": len(unit_results),
        "unit_modes": unit_modes,
        "max_p_speak": max_p_speak,
        "public_texts": [t for t in public_texts if t],
        "clean_spoken_text": clean_text,
        "clean_spoken_chars": len(clean_text),
        "actions_emitted": actions_emitted,
        "prompt_echo": prompt_echo,
        "single_char_loop": single_char_loop,
        "idle_false_speak": idle_false_speak,
        "responsive": responsive,
        "turn_take_delay_sec": turn_take_delay_sec,
        "turn_take_within_2s": turn_take_within_2s,
    }


def aggregate_gate_metrics(
    clip_reports: List[Dict[str, Any]],
    *,
    missing_clip_ids: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Aggregate 20-clip real-mic metrics and evaluate hard pass predicate (`gate_passed`)."""
    missing = list(missing_clip_ids or [])
    idle_clips = [c for c in clip_reports if c.get("is_idle_noise")]
    speech_clips = [c for c in clip_reports if not c.get("is_idle_noise")]

    prompt_echo_count = sum(1 for c in clip_reports if c.get("prompt_echo"))
    single_char_loop_episodes = sum(1 for c in clip_reports if c.get("single_char_loop"))
    idle_false_speak_rate = (
        round(sum(1.0 for c in idle_clips if c.get("idle_false_speak")) / float(len(idle_clips)), 4)
        if idle_clips
        else 0.0
    )
    responsive_rate = (
        round(sum(1.0 for c in speech_clips if c.get("responsive")) / float(len(speech_clips)), 4)
        if speech_clips
        else 0.0
    )
    turn_take_within_2s_rate = (
        round(sum(1.0 for c in speech_clips if c.get("turn_take_within_2s")) / float(len(speech_clips)), 4)
        if speech_clips
        else 0.0
    )
    max_p_speak = round(max((float(c.get("max_p_speak", 0.0)) for c in clip_reports), default=0.0), 1)
    actions_total = sum(len(c.get("actions_emitted") or []) for c in clip_reports)

    failures: List[str] = []
    if missing:
        failures.append(f"missing_clips:{','.join(missing)}")
    if not speech_clips:
        failures.append("no_speech_clips_evaluated")
    if prompt_echo_count != 0:
        failures.append(f"prompt_echo_count={prompt_echo_count}>0")
    if single_char_loop_episodes != 0:
        failures.append(f"single_char_loop_episodes={single_char_loop_episodes}>0")
    if idle_false_speak_rate != 0.0:
        failures.append(f"idle_false_speak_rate={idle_false_speak_rate}>0.0")
    if responsive_rate < 0.90:
        failures.append(f"responsive_rate={responsive_rate}<0.90")
    if turn_take_within_2s_rate < 0.85:
        failures.append(f"turn_take_within_2s_rate={turn_take_within_2s_rate}<0.85")

    gate_passed = (
        len(missing) == 0
        and len(speech_clips) > 0
        and prompt_echo_count == 0
        and single_char_loop_episodes == 0
        and idle_false_speak_rate == 0.0
        and responsive_rate >= 0.90
        and turn_take_within_2s_rate >= 0.85
    )

    return {
        "gate_passed": bool(gate_passed),
        "evaluated_clips": len(clip_reports),
        "missing_clips": missing,
        "prompt_echo_count": int(prompt_echo_count),
        "single_char_loop_episodes": int(single_char_loop_episodes),
        "idle_false_speak_rate": idle_false_speak_rate,
        "responsive_rate": responsive_rate,
        "turn_take_within_2s_rate": turn_take_within_2s_rate,
        "max_p_speak": max_p_speak,
        "actions_emitted": int(actions_total),
        "failure_reasons": failures,
    }


def _resolve_clip_wav(wav_dir: Path, item: Dict[str, Any], manifest_files: Dict[str, str]) -> Optional[Path]:
    cid = str(item["id"])
    if cid in manifest_files:
        cand = wav_dir / manifest_files[cid]
        if cand.is_file():
            return cand
    for name in (item.get("filename", ""), f"{cid}.wav", f"clip_{cid}.wav"):
        if name and (wav_dir / name).is_file():
            return wav_dir / name
    matches = sorted(wav_dir.glob(f"{cid}_*.wav"))
    return matches[0] if matches else None


def _build_recorder_manifest(out_dir: Path, items: List[Dict[str, Any]]) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    clips_status: List[Dict[str, Any]] = []
    recorded_count = 0
    for item in items:
        cid = str(item["id"])
        fname = str(item.get("filename") or f"{cid}.wav")
        fpath = out_dir / fname
        rec_info: Dict[str, Any] = {
            **item,
            "filename": fname,
            "recorded": False,
            "duration_sec_actual": 0.0,
            "rms_dbfs": -120.0,
            "mock_or_silent_warning": False,
        }
        if fpath.is_file():
            try:
                wav, sr = sf.read(str(fpath), dtype="float32")
                if wav.ndim > 1:
                    wav = wav.mean(axis=-1)
                dur = round(len(wav) / float(max(1, sr)), 2)
                rms = float(np.sqrt(np.mean(wav**2) + 1e-12))
                dbfs = round(20.0 * float(np.log10(max(rms, 1e-6))), 1)
                warn = False if item.get("is_idle_noise") else bool(is_mock_harmonic_tone(wav, sr=sr) or dbfs < -45.0)
                rec_info.update({
                    "recorded": True,
                    "sample_rate": int(sr),
                    "duration_sec_actual": dur,
                    "rms_dbfs": dbfs,
                    "mock_or_silent_warning": warn,
                })
                recorded_count += 1
            except Exception:
                pass
        clips_status.append(rec_info)

    manifest = {
        "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "out_dir": str(out_dir),
        "total_clips": len(items),
        "recorded_count": recorded_count,
        "all_completed": recorded_count == len(items),
        "clips": clips_status,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


RECORDER_HTML = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"/>
<title>Gemma-4 Real-Mic 20-Clip Gate 录音台</title>
<style>
  body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; background:#0d1117; color:#e6edf3; margin:0; padding:20px; }
  .wrap { max-width:1040px; margin:0 auto; }
  h1 { font-size:20px; margin:0 0 6px; }
  .sub { color:#8b949e; font-size:13px; margin-bottom:14px; }
  .top { display:flex; gap:10px; align-items:center; flex-wrap:wrap; background:#161b22; border:1px solid #30363d; padding:12px; border-radius:10px; margin-bottom:16px; }
  select { background:#0d1117; color:#e6edf3; border:1px solid #30363d; padding:7px 10px; border-radius:8px; font-size:13px; min-width:240px; }
  .meter-wrap { width:180px; height:12px; background:#21262d; border-radius:6px; overflow:hidden; border:1px solid #30363d; }
  .meter-bar { height:100%; width:0%; background:#3fb950; transition:width 60ms linear; }
  .pill { background:#0d1117; border:1px solid #30363d; padding:5px 11px; border-radius:999px; font-size:12px; }
  .list { display:flex; flex-direction:column; gap:10px; }
  .card { background:#161b22; border:1px solid #30363d; border-radius:10px; padding:12px 14px; display:grid; grid-template-columns:1fr auto; gap:12px; align-items:center; }
  .card.done { border-left:4px solid #3fb950; }
  .card.warn { border-left:4px solid #d29922; }
  .meta { font-size:12px; color:#8b949e; margin-bottom:4px; }
  .prompt { font-size:15px; font-weight:600; color:#f0f6fc; line-height:1.45; }
  .controls { display:flex; gap:8px; align-items:center; flex-wrap:wrap; }
  button { background:#238636; color:#fff; border:none; padding:8px 13px; border-radius:7px; cursor:pointer; font-weight:600; font-size:13px; }
  button.rec { background:#da3633; }
  button:disabled { opacity:0.45; cursor:not-allowed; }
  audio { height:32px; width:210px; }
</style>
</head>
<body>
<div class="wrap">
  <h1>Gemma-4 全双工 20-Clip 真麦门禁录音台 (16kHz Anti-Aliased Float32 WAV)</h1>
  <div class="sub">原生采样率采集 + 盒式抗混叠滤波重采样至 16,000 Hz Float32 WAV · 自动写入 manifest.json</div>
  <div class="top">
    <select id="micSelect"><option value="">默认麦克风（点击刷新权限）</option></select>
    <button id="btnPerm" style="background:#30363d;">刷新麦克风列表</button>
    <div class="meter-wrap"><div class="meter-bar" id="meterBar"></div></div>
    <span class="pill" id="dbText">Mic: - dBFS</span>
    <span class="pill" id="progText">已完成: 0 / 20</span>
  </div>
  <div class="list" id="clipList"></div>
</div>
<script>
let activeId = null, audioCtx = null, mediaStream = null, processor = null;
let rawBuf = [], pcm16k = [], autoTimer = null;

function encodeWavFloat32(samples, sr) {
  const buf = new ArrayBuffer(44 + samples.length * 4);
  const v = new DataView(buf);
  const wStr = (off, s) => { for (let i = 0; i < s.length; i++) v.setUint8(off + i, s.charCodeAt(i)); };
  wStr(0, "RIFF");
  v.setUint32(4, 36 + samples.length * 4, true);
  wStr(8, "WAVE");
  wStr(12, "fmt ");
  v.setUint32(16, 16, true);
  v.setUint16(20, 3, true); // IEEE Float32
  v.setUint16(22, 1, true);
  v.setUint32(24, sr, true);
  v.setUint32(28, sr * 4, true);
  v.setUint16(32, 4, true);
  v.setUint16(34, 32, true);
  wStr(36, "data");
  v.setUint32(40, samples.length * 4, true);
  let off = 44;
  for (let i = 0; i < samples.length; i++, off += 4) v.setFloat32(off, samples[i], true);
  return new Blob([buf], {type: "audio/wav"});
}

async function refreshDevices() {
  try {
    const s = await navigator.mediaDevices.getUserMedia({audio: true});
    s.getTracks().forEach(t => t.stop());
    const devs = (await navigator.mediaDevices.enumerateDevices()).filter(d => d.kind === "audioinput");
    const sel = document.getElementById("micSelect");
    const cur = sel.value;
    sel.innerHTML = "";
    devs.forEach((d, i) => {
      const o = document.createElement("option");
      o.value = d.deviceId;
      o.textContent = d.label || `麦克风 #${i + 1}`;
      if (d.deviceId === cur) o.selected = true;
      sel.appendChild(o);
    });
  } catch (e) { alert("麦克风授权失败: " + e.message); }
}
document.getElementById("btnPerm").onclick = refreshDevices;

async function startRec(clipId, autoSec) {
  if (activeId) return;
  const devId = document.getElementById("micSelect").value;
  const c = {echoCancellation: false, noiseSuppression: false, autoGainControl: true, channelCount: 1};
  if (devId) c.deviceId = {exact: devId};
  mediaStream = await navigator.mediaDevices.getUserMedia({audio: c});
  audioCtx = new (window.AudioContext || window.webkitAudioContext)();
  await audioCtx.resume();
  const inRate = audioCtx.sampleRate || 48000;
  const ratio = inRate / 16000;
  rawBuf = []; pcm16k = []; activeId = clipId;
  renderStatus();

  const src = audioCtx.createMediaStreamSource(mediaStream);
  processor = audioCtx.createScriptProcessor(4096, 1, 1);
  src.connect(processor);
  processor.connect(audioCtx.destination);
  processor.onaudioprocess = (ev) => {
    const ch = ev.inputBuffer.getChannelData(0);
    let sq = 0;
    for (let i = 0; i < ch.length; i++) sq += ch[i] * ch[i];
    const db = 20 * Math.log10(Math.max(Math.sqrt(sq / ch.length), 1e-6));
    document.getElementById("dbText").textContent = `Mic: ${db.toFixed(1)} dBFS (${inRate}Hz→16kHz)`;
    const pct = Math.max(0, Math.min(100, (db + 60) * 1.8));
    document.getElementById("meterBar").style.width = pct + "%";
    if (inRate === 16000) {
      for (let i = 0; i < ch.length; i++) pcm16k.push(ch[i]);
    } else {
      for (let i = 0; i < ch.length; i++) rawBuf.push(ch[i]);
      const nOut = Math.floor(rawBuf.length / ratio);
      if (nOut > 0) {
        for (let i = 0; i < nOut; i++) {
          const s0 = Math.floor(i * ratio);
          const s1 = Math.min(rawBuf.length, Math.max(s0 + 1, Math.floor((i + 1) * ratio)));
          let sum = 0;
          for (let k = s0; k < s1; k++) sum += rawBuf[k];
          pcm16k.push(sum / (s1 - s0));
        }
        rawBuf.splice(0, Math.round(nOut * ratio));
      }
    }
  };
  if (autoSec && autoSec > 0) {
    autoTimer = setTimeout(() => stopAndUpload(clipId), autoSec * 1000 + 150);
  }
}

async function stopAndUpload(clipId) {
  if (activeId !== clipId) return;
  if (autoTimer) { clearTimeout(autoTimer); autoTimer = null; }
  if (processor) processor.disconnect();
  if (audioCtx) await audioCtx.close();
  if (mediaStream) mediaStream.getTracks().forEach(t => t.stop());
  activeId = null;

  const f32 = new Float32Array(pcm16k);
  const wavBlob = encodeWavFloat32(f32, 16000);
  const res = await fetch(`/api/save_clip?clip_id=${encodeURIComponent(clipId)}`, {
    method: "POST",
    headers: {"Content-Type": "audio/wav"},
    body: wavBlob,
  });
  if (!res.ok) alert("保存失败: " + (await res.text()));
  await loadManifest();
}

let currentManifest = null;
function renderStatus() {
  if (!currentManifest) return;
  document.getElementById("progText").textContent = `已完成: ${currentManifest.recorded_count} / ${currentManifest.total_clips}`;
  const list = document.getElementById("clipList");
  list.innerHTML = "";
  currentManifest.clips.forEach(c => {
    const div = document.createElement("div");
    div.className = "card" + (c.recorded ? (c.mock_or_silent_warning ? " warn" : " done") : "");
    const left = document.createElement("div");
    const statusTxt = c.recorded ? `✅ ${c.duration_sec_actual}s (${c.rms_dbfs} dBFS)` : "⬜ 未录制";
    left.innerHTML = `<div class="meta">#${c.id} [${c.category}] · ${c.title} · ${statusTxt}</div><div class="prompt">${c.prompt}</div>`;
    const right = document.createElement("div");
    right.className = "controls";
    if (c.recorded) {
      const aud = document.createElement("audio");
      aud.controls = true;
      aud.src = `/api/audio/${c.id}?t=${Date.now()}`;
      right.appendChild(aud);
    }
    const btn = document.createElement("button");
    if (activeId === c.id) {
      btn.className = "rec";
      btn.textContent = "停止并保存";
      btn.onclick = () => stopAndUpload(c.id);
    } else {
      btn.textContent = c.recorded ? "重录" : (c.duration_sec ? `录制 (${c.duration_sec}s)` : "开始录音");
      btn.disabled = activeId !== null;
      btn.onclick = () => startRec(c.id, c.duration_sec || 0);
    }
    right.appendChild(btn);
    div.appendChild(left);
    div.appendChild(right);
    list.appendChild(div);
  });
}

async function loadManifest() {
  const r = await fetch("/api/status");
  currentManifest = await r.json();
  renderStatus();
}
loadManifest();
</script>
</body>
</html>
"""


def build_recorder_app(out_dir: Path, prompts_path: Optional[Path] = None) -> FastAPI:
    out_root = Path(out_dir).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    items = load_gate_prompts(prompts_path)
    by_id = {str(it["id"]): it for it in items}
    _build_recorder_manifest(out_root, items)

    app = FastAPI(title="Gemma-4 Real-Mic 20-Clip Recorder")

    @app.get("/", response_class=HTMLResponse)
    async def index() -> str:
        return RECORDER_HTML

    @app.get("/api/status")
    async def api_status() -> Dict[str, Any]:
        return _build_recorder_manifest(out_root, items)

    @app.get("/api/audio/{clip_id}")
    async def api_audio(clip_id: str):
        item = by_id.get(clip_id)
        if item is None:
            raise HTTPException(status_code=404, detail=f"Unknown clip_id: {clip_id}")
        fpath = out_root / str(item.get("filename") or f"{clip_id}.wav")
        if not fpath.is_file():
            raise HTTPException(status_code=404, detail="Clip not recorded yet")
        return FileResponse(str(fpath), media_type="audio/wav", headers={"Cache-Control": "no-store"})

    @app.post("/api/save_clip")
    async def api_save_clip(request: Request, clip_id: str = "") -> Dict[str, Any]:
        ctype = (request.headers.get("content-type") or "").lower()
        wav_bytes: Optional[bytes] = None
        pcm_f32: Optional[np.ndarray] = None
        orig_sr: int = SR_16K

        if "application/json" in ctype:
            payload = await request.json()
            clip_id = str(payload.get("clip_id") or clip_id)
            if "wav_b64" in payload:
                wav_bytes = base64.b64decode(payload["wav_b64"])
            elif "pcm_f32_b64" in payload:
                raw_f = base64.b64decode(payload["pcm_f32_b64"])
                pcm_f32 = np.frombuffer(raw_f, dtype=np.float32)
                orig_sr = int(payload.get("sample_rate", SR_16K))
            else:
                raise HTTPException(status_code=400, detail="Expected wav_b64 or pcm_f32_b64 in JSON payload")
        elif "multipart/form-data" in ctype:
            form = await request.form()
            clip_id = str(form.get("clip_id") or clip_id)
            up = form.get("file")
            if up is None:
                raise HTTPException(status_code=400, detail="Missing file field in form upload")
            wav_bytes = await up.read()
        else:
            clip_id = clip_id or str(request.headers.get("x-clip-id") or "")
            wav_bytes = await request.body()

        item = by_id.get(clip_id)
        if item is None:
            raise HTTPException(status_code=400, detail=f"Unknown clip_id: {clip_id!r}")

        if wav_bytes is not None:
            if not wav_bytes:
                raise HTTPException(status_code=400, detail="Empty audio upload")
            try:
                pcm_f32, orig_sr = sf.read(io.BytesIO(wav_bytes), dtype="float32")
            except Exception as e:
                raise HTTPException(status_code=400, detail=f"Invalid WAV payload: {e}") from e

        assert pcm_f32 is not None
        wav_16k = downsample_box_filter_16k(pcm_f32, orig_sr)
        if len(wav_16k) < int(0.2 * SR_16K) or not np.isfinite(wav_16k).all():
            raise HTTPException(status_code=400, detail="Clip too short (<0.2s) or contains NaN/Inf")

        fname = str(item.get("filename") or f"{clip_id}.wav")
        out_path = out_root / fname
        sf.write(str(out_path), wav_16k, SR_16K, subtype="FLOAT")
        manifest = _build_recorder_manifest(out_root, items)
        saved_entry = next(c for c in manifest["clips"] if c["id"] == clip_id)
        return {
            "ok": True,
            "clip": saved_entry,
            "recorded_count": manifest["recorded_count"],
            "total_clips": manifest["total_clips"],
            "manifest_path": str(out_root / "manifest.json"),
        }

    return app


@torch.no_grad()
def _run_native_base_comparison(
    base_model_name: str,
    clip_wavs: Dict[str, np.ndarray],
) -> Dict[str, str]:
    """Run native half-duplex `google/gemma-4-E2B-it` single-turn audio-to-text reference answers."""
    from transformers import AutoTokenizer
    from transformers.models.gemma4.feature_extraction_gemma4 import Gemma4AudioFeatureExtractor
    from transformers.models.gemma4.modeling_gemma4 import Gemma4ForConditionalGeneration

    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    dtype = torch.bfloat16 if device in ("cuda", "mps") else torch.float32
    print(f"\n🔍 Loading native base model {base_model_name} on {device} for single-turn reference...", flush=True)

    tok = AutoTokenizer.from_pretrained(base_model_name)
    fe = Gemma4AudioFeatureExtractor()
    model = Gemma4ForConditionalGeneration.from_pretrained(base_model_name, dtype=dtype).to(device).eval()
    boa_id, audio_soft_id, eoa_id = resolve_audio_special_ids(tok, model.config)
    g4_base = unwrap_gemma4_base(model)
    turn_end_ids = set(tok.encode("<turn|>", add_special_tokens=False))
    if tok.eos_token_id is not None:
        turn_end_ids.add(int(tok.eos_token_id))

    bos = [int(tok.bos_token_id)] if tok.bos_token_id is not None else []
    p_head = bos + tok.encode(
        "<|turn>system\n你是自然亲切的中文语音助手，请用一两句简短自然的日常口语直接回答用户刚才说的话。<turn|>\n<|turn>user\n",
        add_special_tokens=False,
    )
    p_tail = tok.encode("<turn|>\n<|turn>model\n", add_special_tokens=False)

    refs: Dict[str, str] = {}
    for cid, wav in clip_wavs.items():
        trimmed = wav[: 28 * SR_16K]
        f_out = fe([trimmed], sampling_rate=SR_16K, return_tensors="pt")
        feats = f_out["input_features"].to(device)
        fmask = f_out["input_features_mask"].to(device)
        aud_out = g4_base.get_audio_features(feats, fmask, return_dict=True)
        valid_aud = aud_out.pooler_output[0][aud_out.attention_mask[0]]
        n_soft = int(valid_aud.shape[0])

        ids = p_head + [boa_id] + [audio_soft_id] * n_soft + [eoa_id] + p_tail
        out = forward_gemma4_lookback(
            model,
            torch.tensor([ids], dtype=torch.long, device=device),
            use_cache=True,
            keep_tokens=n_soft,
            audio_feats_override=valid_aud,
            logits_to_keep=1,
        )
        pkv = out.past_key_values
        nxt = out.logits[0, -1, :]
        gen: List[int] = []
        for _ in range(72):
            tid = int(nxt.argmax(dim=-1).item())
            if tid in turn_end_ids:
                break
            gen.append(tid)
            step = forward_gemma4_lookback(
                model,
                torch.tensor([[tid]], dtype=torch.long, device=device),
                past_key_values=pkv,
                use_cache=True,
                logits_to_keep=1,
            )
            pkv = step.past_key_values
            nxt = step.logits[0, -1, :]
        refs[cid] = sanitize_spoken_text(tok.decode(gen, skip_special_tokens=True))
    return refs


def run_real_mic_gate(args: argparse.Namespace) -> Dict[str, Any]:
    from live_duopra_gemma4_server import DuopraLiveEngine

    enable_gpu_fast_math()
    wav_dir = Path(args.wav_dir).resolve()
    items = load_gate_prompts(Path(args.prompts_json) if args.prompts_json else None)
    manifest_files: Dict[str, str] = {}
    if (wav_dir / "manifest.json").is_file():
        try:
            mdata = json.loads((wav_dir / "manifest.json").read_text(encoding="utf-8"))
            for c in mdata.get("clips") or []:
                if c.get("id") and c.get("filename"):
                    manifest_files[str(c["id"])] = str(c["filename"])
        except Exception:
            pass

    reg_p = Path(args.duopra_registry).resolve() if args.duopra_registry else None
    engine = DuopraLiveEngine(
        thinker_path=args.thinker_path,
        registry_path=reg_p,
        enable_audio_out=False,
        mode=args.mode,
    )

    clip_reports: List[Dict[str, Any]] = []
    missing_ids: List[str] = []
    raw_non_idle_wavs: Dict[str, np.ndarray] = {}

    for idx, item in enumerate(items):
        cid = str(item["id"])
        wpath = _resolve_clip_wav(wav_dir, item, manifest_files)
        if wpath is None:
            missing_ids.append(cid)
            print(f"  ⚠️ [#{cid}] Missing WAV in {wav_dir}", flush=True)
            continue

        raw_w, sr = sf.read(str(wpath), dtype="float32")
        wav_16k = downsample_box_filter_16k(raw_w, sr)
        is_idle = bool(item.get("is_idle_noise", False))
        if not is_idle:
            raw_non_idle_wavs[cid] = wav_16k

        stream_wav, last_speech_sec, appended_tail = prepare_clip_for_streaming(
            wav_16k, is_idle_noise=is_idle, seed=100 + idx
        )
        n_units = max(1, int(math.ceil(len(stream_wav) / float(UNIT_SAMPLES))))
        sess = engine.new_session(mode=args.mode)
        unit_results: List[Dict[str, Any]] = []

        for u in range(n_units):
            chunk = stream_wav[u * UNIT_SAMPLES : (u + 1) * UNIT_SAMPLES]
            res = engine.step_1s_unit(
                sess,
                chunk,
                temperature=0.0,
                speak_bias=args.speak_bias,
                enable_idle_rms_guard=False,
            )
            unit_results.append(res)

        # Allow up to 3 quiet drain ticks if a 2-step tool call or multi-chunk answer is still mid-turn
        drain_tail = _synthesize_quiet_room_tail(1.0, target_rms=0.004, seed=900 + idx)
        for _ in range(3):
            sb = sess.get("sandbox")
            still_busy = bool(sess.get("speaking")) or bool(sess.get("pending_futures")) or bool(sb is not None and sb.outbox)
            if is_idle or not still_busy:
                break
            unit_results.append(
                engine.step_1s_unit(
                    sess,
                    drain_tail,
                    temperature=0.0,
                    speak_bias=args.speak_bias,
                    enable_idle_rms_guard=False,
                )
            )

        rep = evaluate_clip_units(
            item, unit_results, last_speech_sec=last_speech_sec, appended_tail=appended_tail
        )
        clip_reports.append(rep)
        status_ch = "✅" if (not rep["idle_false_speak"] if is_idle else (rep["responsive"] and rep["turn_take_within_2s"])) else "❌"
        print(
            f"  {status_ch} [#{cid} {rep['category'][:11]:11s}] P_spk={rep['max_p_speak']:4.1f}% "
            f"delay={rep['turn_take_delay_sec']}s acts={len(rep['actions_emitted'])} | {rep['clean_spoken_text'][:52]}",
            flush=True,
        )

    del engine
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    if args.compare_base and raw_non_idle_wavs:
        base_refs = _run_native_base_comparison(args.compare_base, raw_non_idle_wavs)
        for rep in clip_reports:
            if rep["id"] in base_refs:
                rep["base_reference_text"] = base_refs[rep["id"]]

    summary = aggregate_gate_metrics(clip_reports, missing_clip_ids=missing_ids)
    report = {
        "thinker_path": args.thinker_path,
        "mode": args.mode,
        "speak_bias": args.speak_bias,
        "compare_base": args.compare_base or None,
        **summary,
        "clips": clip_reports,
    }
    out_p = Path(args.out_json).resolve()
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    verdict = "PASSED" if report["gate_passed"] else "FAILED"
    print(
        f"\n{'=' * 74}\n🚦 Real-Mic Zero-VAD Gate {verdict} -> {out_p}\n"
        f"   responsive={report['responsive_rate']*100:.1f}% (>=90%) | "
        f"turn_take<=2s={report['turn_take_within_2s_rate']*100:.1f}% (>=85%) | "
        f"idle_false_speak={report['idle_false_speak_rate']*100:.1f}% (==0%) | "
        f"echo={report['prompt_echo_count']} | loop={report['single_char_loop_episodes']}\n"
        f"   failures={report['failure_reasons']}\n{'=' * 74}",
        flush=True,
    )
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    mode_grp = ap.add_mutually_exclusive_group(required=True)
    mode_grp.add_argument("--serve-recorder", action="store_true", help="Launch local FastAPI 20-clip mic recorder UI")
    mode_grp.add_argument("--run-gate", action="store_true", help="Run automated Zero-VAD gate on recorded WAV directory")

    ap.add_argument("--prompts-json", default="", help="Optional custom path to real_mic_gate_prompts.json")
    # Recorder args
    ap.add_argument("--out-dir", default="data/duopra_real_mic_gate", help="Output directory for recorded 16kHz WAVs + manifest.json")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8766)
    # Gate args
    ap.add_argument("--wav-dir", default="", help="Directory containing recorded 16kHz real-mic WAVs")
    ap.add_argument("--thinker-path", default="", help="Merged BF16 Thinker path to evaluate")
    ap.add_argument("--duopra-registry", default="", help="Optional path to registry.json")
    ap.add_argument("--mode", choices=["duplex_base", "duopra"], default="duopra")
    ap.add_argument("--compare-base", default="", help="Optional native Gemma-4 model (e.g. google/gemma-4-E2B-it) for reference answers")
    ap.add_argument("--speak-bias", type=float, default=0.0)
    ap.add_argument("--out-json", default="gate_report.json")
    ap.add_argument("--strict-exit", action="store_true", help="Exit with code 1 when gate_passed is False")
    args = ap.parse_args()

    if args.serve_recorder:
        import uvicorn

        app = build_recorder_app(Path(args.out_dir), Path(args.prompts_json) if args.prompts_json else None)
        print(f"🎙️  Real-Mic 20-Clip Recorder ready at http://{args.host}:{args.port} -> {Path(args.out_dir).resolve()}", flush=True)
        uvicorn.run(app, host=args.host, port=args.port)
        return

    if not args.wav_dir or not args.thinker_path:
        ap.error("--run-gate requires both --wav-dir and --thinker-path")
    report = run_real_mic_gate(args)
    if args.strict_exit and not report["gate_passed"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
