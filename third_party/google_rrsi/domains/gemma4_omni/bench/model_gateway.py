#!/usr/bin/env python3
"""Persistent GPU Model Gateway for Google RRSI on Gemma-4-E2B Route 2 (II-A).

Loads the frozen 3-stage pipeline (`google/gemma-4-E2B-it` + `Gemma4SpeechGenerator` +
`Cosy2StreamingVocoder` + 4 CUDAGraphs) and frozen `openai/whisper-small` ASR verifier
ONCE in GPU memory so RRSI candidate worktrees can evaluate in ~25s per round without
reloading weights! Also exposes `/llm_generate` for zero-API-key local Gemma-4 RRSI.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import copy
import hashlib
import json
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import uvicorn
from fastapi import FastAPI
from pydantic import BaseModel

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent.parent.parent.parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))


def _synth_harmonic_speech_like(text: str, sr: int = 16000, target_rms: float = 0.055) -> np.ndarray:
    """Fallback deterministic harmonic speech-envelope waveform if Edge-TTS is offline."""
    h = int(hashlib.md5(text.encode("utf-8")).hexdigest()[:8], 16)
    rng = np.random.RandomState(h)
    dur = max(0.75, min(3.2, 0.16 * max(3, len(text))))
    n = int(dur * sr)
    t = np.arange(n, dtype=np.float32) / float(sr)
    f0 = 165.0 + (h % 55)
    sig = (
        0.55 * np.sin(2 * np.pi * f0 * t)
        + 0.35 * np.sin(2 * np.pi * (2.0 * f0) * t + 0.3)
        + 0.25 * np.sin(2 * np.pi * 720.0 * t)
        + 0.18 * np.sin(2 * np.pi * 1650.0 * t)
        + 0.08 * np.sin(2 * np.pi * 2600.0 * t)
        + 0.02 * rng.randn(n).astype(np.float32)
    )
    # Syllabic amplitude modulation (~4.5 Hz)
    env = 0.55 + 0.45 * np.sin(2 * np.pi * 4.5 * t) ** 2
    sig = (sig * env).astype(np.float32)
    cur_rms = float(np.sqrt(np.mean(sig**2) + 1e-12))
    return (sig * (target_rms / cur_rms)).astype(np.float32)


class SynthReq(BaseModel):
    text: str


class OmniTurnReq(BaseModel):
    reset_session: bool = True
    system_prompt: str = ""
    trigger_mode: str = "user_audio"  # "user_audio" | "tool_obs" | "text"
    user_wav_b64: Optional[str] = None
    speech_hint_for_mock: str = ""
    tool_obs: Optional[str] = None
    text_query: Optional[str] = None
    max_new_tokens: int = 112
    talker_temperature: float = 0.55
    turn_end_temperature: float = 0.55
    turn_end_subchunk_size: int = 10
    prog_bucket_sizes: List[int] = [10, 22, 30]
    tail_chunk_units: int = 45
    vocoder_coalesce_after_units: int = 62
    vocoder_min_chunk_units: int = 7
    filler_text: str = "好的，稍等。"
    compute_asr: bool = False


class LLMGenReq(BaseModel):
    system: str = ""
    prompt: str = ""
    json_only: bool = False
    max_tokens: int = 1536


def create_gateway_app(
    mock: bool,
    base_model: str,
    stage2_talker: str,
) -> FastAPI:
    app = FastAPI()
    wav_cache: Dict[str, np.ndarray] = {}
    engine_holder: Dict[str, Any] = {"engine": None, "asr": None}

    if not mock:
        import torch
        from live_route2_cuda_server import Route2OmniEngine

        eng = Route2OmniEngine(
            base_model=base_model,
            stage1_adapter="",
            stage2_talker=stage2_talker,
            prompt_wav=None,
        )
        engine_holder["engine"] = eng
        engine_holder["torch"] = torch

    def _get_asr():
        if mock:
            return None
        if engine_holder["asr"] is None:
            from transformers import pipeline

            dev = 0 if engine_holder["torch"].cuda.is_available() else -1
            engine_holder["asr"] = pipeline(
                "automatic-speech-recognition",
                model=os.environ.get("RRSI_ASR_MODEL", "openai/whisper-small"),
                device=dev,
            )
        return engine_holder["asr"]

    def _synth_16k(text: str) -> np.ndarray:
        if text in wav_cache:
            return wav_cache[text]
        if not mock and engine_holder["engine"] is not None:
            try:
                w = engine_holder["engine"].get_or_synth_demo_wav(text)
                wav_cache[text] = w
                return w
            except Exception:
                pass
        if not mock:
            try:
                import av
                import edge_tts

                with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as tmp:
                    mp3_p = tmp.name
                try:
                    asyncio.run(edge_tts.Communicate(text, "zh-CN-XiaoxiaoNeural").save(mp3_p))
                    container = av.open(mp3_p)
                    resampler = av.audio.resampler.AudioResampler(format="fltp", layout="mono", rate=16000)
                    chunks = []
                    for frame in container.decode(audio=0):
                        for rf in resampler.resample(frame):
                            chunks.append(rf.to_ndarray()[0])
                    for rf in resampler.resample(None):
                        chunks.append(rf.to_ndarray()[0])
                    container.close()
                    if chunks:
                        w = np.concatenate(chunks).astype(np.float32)
                        wav_cache[text] = w
                        return w
                finally:
                    if os.path.exists(mp3_p):
                        os.unlink(mp3_p)
            except Exception:
                pass
        w = _synth_harmonic_speech_like(text)
        wav_cache[text] = w
        return w

    @app.get("/health")
    def health() -> Dict[str, Any]:
        return {"ok": True, "mock": mock}

    @app.post("/synth_16k")
    def synth_16k(req: SynthReq) -> Dict[str, Any]:
        w = _synth_16k(req.text)
        i16 = np.clip(w * 32767.0, -32768, 32767).astype(np.int16).tobytes()
        return {
            "pcm16_b64": base64.b64encode(i16).decode("ascii"),
            "n_samples": int(len(w)),
            "sr": 16000,
        }

    @app.post("/run_omni_turn")
    def run_omni_turn(req: OmniTurnReq) -> Dict[str, Any]:
        if mock:
            hint = (req.speech_hint_for_mock or req.text_query or req.tool_obs or "").strip()
            raw_out = "你好呀！我是小吉，随时可以陪你聊天或帮你查天气设闹钟哦。"
            if req.trigger_mode == "tool_obs":
                raw_out = f"已经为您查好啦，结果是：{hint[:60]}。"
            elif "上海" in hint and "天气" in hint:
                raw_out = '<|tool_call>call:get_weather{city:<|"|>上海<|"|>,date:<|"|>明天<|"|>}<tool_call|>'
            elif "深圳" in hint and "天气" in hint:
                raw_out = '<|tool_call>call:get_weather{city:<|"|>深圳<|"|>,date:<|"|>明天<|"|>}<tool_call|>'
            elif ("成都" in hint or "成都" in req.system_prompt) and "天气" in hint:
                raw_out = '<|tool_call>call:get_weather{city:<|"|>成都<|"|>}<tool_call|>'
            elif ("西安" in hint or "西安" in req.system_prompt) and "天气" in hint:
                raw_out = '<|tool_call>call:get_weather{city:<|"|>西安<|"|>}<tool_call|>'
            elif "空调" in hint:
                raw_out = '<|tool_call>call:control_smart_home{action:<|"|>打开<|"|>,device:<|"|>空调<|"|>,room:<|"|>客厅<|"|>}<tool_call|>'
            elif "灯" in hint:
                raw_out = '<|tool_call>call:control_smart_home{action:<|"|>关闭<|"|>,device:<|"|>吸顶灯<|"|>,room:<|"|>卧室<|"|>}<tool_call|>'
            elif "航班" in hint or "机票" in hint:
                raw_out = '<|tool_call>call:search_flight{destination:<|"|>杭州<|"|>,origin:<|"|>广州<|"|>}<tool_call|>'
            elif "闹钟" in hint:
                raw_out = '<|tool_call>call:set_alarm{label:<|"|>起床<|"|>,time:<|"|>07:30<|"|>}<tool_call|>'
            elif "翻译" in hint:
                raw_out = '<|tool_call>call:translate_text{phrase:<|"|>请问最近的地铁站在哪里<|"|>,target_lang:<|"|>英语<|"|>}<tool_call|>'
            elif "导航" in hint:
                raw_out = '<|tool_call>call:navigate_to{destination:<|"|>虹桥火车站<|"|>}<tool_call|>'
            elif "快递" in hint:
                raw_out = '<|tool_call>call:track_package{courier:<|"|>顺丰<|"|>}<tool_call|>'
            elif "爵士" in hint or "音乐" in hint:
                raw_out = '<|tool_call>call:play_music{artist_or_mood:<|"|>轻松爵士乐<|"|>}<tool_call|>'
            elif "闪电" in hint or "雷声" in hint:
                raw_out = "因为光速比声速快得多，闪电的光几乎瞬间到达眼睛，而雷声要慢悠悠传过来。"
            elif "海水" in hint:
                raw_out = "因为陆地岩石里的盐分被雨水冲进大海，海水不断蒸发但盐留了下来，久而久之就变咸啦。"
            elif "公转" in hint:
                raw_out = "地球绕太阳公转一圈大约是三百六十五天。"
            elif "彩虹" in hint:
                raw_out = "雨后空气中漂浮着许多小水滴，阳光照进去发生折射和反射，就分出了七彩的彩虹。"
            elif "四季" in hint:
                raw_out = "一年四季分别是春季、夏季、秋季和冬季。"
            elif "阳光" in hint:
                raw_out = "是呀，晒着暖洋洋的太阳最惬意啦，祝你今天一直这么开心！"
            elif "冷笑话" in hint:
                raw_out = "有一天火柴头痒挠了挠头，结果它自己着火去医院包扎变成棉签啦！"
            elif "浓茶" in hint:
                raw_out = "可以先喝杯温水促进代谢，再把灯光调暗做几次深呼吸放松一下。"
            first_b = req.prog_bucket_sizes[0] if req.prog_bucket_sizes else 10
            ttfa_ms = 145.0 + max(0, first_b - 10) * 14.0
            underrun = 0.0 if len(req.prog_bucket_sizes) >= 2 and first_b >= 8 else 35.0
            spoken_preview = req.filler_text if "<|tool_call>" in raw_out else raw_out
            return {
                "raw_output": raw_out,
                "ttfa_ms": ttfa_ms,
                "audio_duration_sec": round(max(0.8, len(spoken_preview) * 0.16), 3),
                "n_audio_chunks": 3,
                "max_underrun_ms": underrun,
                "chunk_trace": [{"idx": 0, "emit_ms": ttfa_ms, "dur_ms": 240.0}],
                "asr_transcript": spoken_preview if req.compute_asr else "",
                "token_count": max(8, len(raw_out) // 2),
                "audio_peak": 0.62,
                "has_nan": False,
            }

        eng = engine_holder["engine"]
        saved_cfg = copy.deepcopy(eng.harness_cfg)
        saved_sys = eng.sys_prompt
        try:
            eng.harness_cfg.max_new_tokens = int(req.max_new_tokens)
            eng.harness_cfg.talker_temperature = float(req.talker_temperature)
            eng.harness_cfg.turn_end_temperature = float(req.turn_end_temperature)
            eng.harness_cfg.turn_end_subchunk_size = int(req.turn_end_subchunk_size)
            eng.harness_cfg.prog_bucket_sizes = tuple(int(x) for x in req.prog_bucket_sizes)
            eng.harness_cfg.tail_chunk_units = int(req.tail_chunk_units)
            eng.harness_cfg.vocoder_coalesce_after_units = int(req.vocoder_coalesce_after_units)
            eng.harness_cfg.vocoder_min_chunk_units = int(req.vocoder_min_chunk_units)
            eng.harness_cfg.default_tool_filler = str(req.filler_text)

            if req.system_prompt:
                eng.sys_prompt = req.system_prompt
            if req.reset_session:
                eng.reset_context()

            user_wav = None
            if req.user_wav_b64:
                pcm_b = base64.b64decode(req.user_wav_b64)
                user_wav = np.frombuffer(pcm_b, dtype=np.int16).astype(np.float32) / 32768.0

            t0 = time.perf_counter()
            pcm_chunks: List[np.ndarray] = []
            chunk_trace: List[Dict[str, float]] = []
            raw_full = ""
            ttfa_ms: Optional[float] = None
            play_cursor_ms = 0.0
            max_underrun_ms = 0.0

            for ev in eng.stream_response_generator(
                trigger_mode=req.trigger_mode,
                user_wav=user_wav,
                tool_obs=req.tool_obs,
                text_query=req.text_query,
            ):
                if ev[0] == "audio_pcm":
                    emit_ms = (time.perf_counter() - t0) * 1000.0
                    c_f32 = np.frombuffer(ev[1], dtype=np.int16).astype(np.float32) / 32768.0
                    dur_ms = (len(c_f32) / 24000.0) * 1000.0
                    if ttfa_ms is None:
                        ttfa_ms = float(ev[2])
                        # Match browser 80ms initial WebAudio cushion!
                        play_cursor_ms = emit_ms + 80.0 + dur_ms
                    else:
                        if emit_ms > play_cursor_ms:
                            gap = emit_ms - play_cursor_ms
                            max_underrun_ms = max(max_underrun_ms, gap)
                            play_cursor_ms = emit_ms + dur_ms
                        else:
                            play_cursor_ms += dur_ms
                    pcm_chunks.append(c_f32)
                    chunk_trace.append(
                        {"idx": len(chunk_trace), "emit_ms": round(emit_ms, 1), "dur_ms": round(dur_ms, 1)}
                    )
                elif ev[0] == "done":
                    raw_full = ev[1]
                    if ttfa_ms is None:
                        ttfa_ms = float(ev[3])

            full_audio = np.concatenate(pcm_chunks) if pcm_chunks else np.zeros(0, dtype=np.float32)
            has_nan = bool(np.isnan(full_audio).any() or np.isinf(full_audio).any()) if len(full_audio) else False
            audio_peak = float(np.max(np.abs(full_audio))) if len(full_audio) else 0.0
            asr_txt = ""
            if req.compute_asr and len(full_audio) > 2400 and not has_nan:
                try:
                    asr_pipe = _get_asr()
                    if asr_pipe is not None:
                        res = asr_pipe(
                            {"raw": full_audio.astype(np.float32), "sampling_rate": 24000},
                            generate_kwargs={"language": "zh"},
                        )
                        asr_txt = str(res.get("text") or "").strip()
                except Exception as e:
                    asr_txt = f"[asr_err:{e}]"

            tok_cnt = len(eng.enc(raw_full)) if raw_full else 1
            return {
                "raw_output": raw_full,
                "ttfa_ms": round(ttfa_ms or 0.0, 2),
                "audio_duration_sec": round(len(full_audio) / 24000.0, 3),
                "n_audio_chunks": len(pcm_chunks),
                "max_underrun_ms": round(max_underrun_ms, 2),
                "chunk_trace": chunk_trace,
                "asr_transcript": asr_txt,
                "token_count": int(tok_cnt),
                "audio_peak": round(audio_peak, 4),
                "has_nan": has_nan,
            }
        finally:
            eng.harness_cfg = saved_cfg
            eng.sys_prompt = saved_sys

    @app.post("/llm_generate")
    def llm_generate(req: LLMGenReq) -> Dict[str, Any]:
        """Zero-API-key local GPU Gemma-4-E2B-it text generator for RRSI search roles."""
        if mock:
            return {"text": '{"verdict": "accept", "reasons": [], "risk_notes": []}'}
        torch = engine_holder["torch"]
        eng = engine_holder["engine"]
        full_prompt = (
            f"<|turn>system\n{req.system}<turn|>\n"
            f"<|turn>user\n{req.prompt}<turn|>\n"
            f"<|turn>model\n"
        )
        with eng.lock, torch.no_grad():
            inp_ids = eng.tokenizer(full_prompt, return_tensors="pt").input_ids.to(eng.device)
            out_ids = eng.base_thinker.generate(
                input_ids=inp_ids,
                max_new_tokens=min(int(req.max_tokens), 2048),
                do_sample=True,
                temperature=0.25,
            )
            gen_part = out_ids[0, inp_ids.shape[1] :]
            txt = eng.tokenizer.decode(gen_part, skip_special_tokens=True)
            eng._reset_context_unlocked()
        return {"text": txt}

    return app


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8997)
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--base-model", default=os.environ.get("RRSI_BASE_MODEL", "google/gemma-4-E2B-it"))
    ap.add_argument(
        "--stage2-talker",
        default=os.environ.get("RRSI_STAGE2_TALKER", "kongDeQiang/gemma4-e2b-route2-stage2-talker"),
    )
    args = ap.parse_args()
    app = create_gateway_app(args.mock, args.base_model, args.stage2_talker)
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
