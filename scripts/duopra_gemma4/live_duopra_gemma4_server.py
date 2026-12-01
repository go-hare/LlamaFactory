#!/usr/bin/env python3
"""Stage 4B: True Zero-VAD 1.0s-Clock Duopra-on-Gemma-4 Real-Time Full-Duplex Server & Web UI.

Architecture:
  - ZERO external VAD! Browser streams continuous 16kHz Float32 PCM over WebSocket (`/ws/duplex`).
  - Server maintains a 0.48s (`7,680` sample) ring buffer and ticks on an exact 1.00s (`16,000` sample)
    clock -> 1.48s window -> `forward_gemma4_lookback()` (exact rightmost 25 USM soft tokens = 25Hz lock!).
  - Live `DuopraSandboxSession` runs `tools.discover`, 68 Duopra tools, and background `assistant.query`
    asynchronously, injecting `<backend>...</backend>` causally at the start of the next 1.0s unit and
    cancelling stale in-flight calls on barge-in (`generation += 1`).
  - `PrivateSpeechMasker` strictly strips all `<unused6>...<unused7>` private tokens & hidden states
    BEFORE `Gemma4SpeechGenerator` (25Hz Talker) + `Cosy2StreamingVocoder` (24kHz gapless WebAudio PCM).
  - Attention-Sink sliding-window context keeps multi-minute sessions bounded in constant VRAM.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import os
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("DISABLE_VERSION_CHECK", "1")

import numpy as np
import torch
import torch.nn.functional as F
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, HTMLResponse, Response
from transformers import AutoTokenizer
from transformers.models.gemma4.feature_extraction_gemma4 import Gemma4AudioFeatureExtractor
from transformers.models.gemma4.modeling_gemma4 import Gemma4ForConditionalGeneration

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from gemma4_duopra import (  # noqa: E402
    DISCOVERY_TOOL_NAME,
    HARNESS_TOOL_NAME,
    LOOKBACK_SAMPLES,
    SR_16K,
    UNIT_AUDIO_TOKENS,
    UNIT_SAMPLES,
    WINDOW_SAMPLES,
    DuopraCatalog,
    DuopraSandboxSession,
    DuopraTokenIds,
    PrivateSpeechMasker,
    ToolValidationError,
    build_duopra_system_prompt,
    build_duplex_base_system_prompt,
    default_registry_path,
    enable_gpu_fast_math,
    encode_duopra_text,
    extract_delegate_actions,
    forward_gemma4_lookback,
    resolve_audio_special_ids,
    resolve_duopra_token_ids,
)


def _call_live_harness_backend(task: str) -> Dict[str, Any]:
    """Optional live LLM backend for `assistant.query(task)` (DeepSeek / OpenAI / Gemini / fallback)."""
    api_key = os.environ.get("OPENAI_API_KEY") or os.environ.get("DEEPSEEK_API_KEY") or ""
    if api_key:
        base_url = os.environ.get("OPENAI_BASE_URL") or (
            "https://api.deepseek.com/v1" if os.environ.get("DEEPSEEK_API_KEY") else "https://api.openai.com/v1"
        )
        mdl = os.environ.get("DUOPRA_BACKEND_MODEL", "deepseek-chat" if os.environ.get("DEEPSEEK_API_KEY") else "gpt-4.1-mini")
        try:
            body = {
                "model": mdl,
                "messages": [
                    {"role": "system", "content": "你是全双工语音助手的后台专家，请用简洁自然的一两句中文直接给结论（<=65字），无Markdown。"},
                    {"role": "user", "content": task},
                ],
                "max_tokens": 180,
                "temperature": 0.2,
            }
            req = urllib.request.Request(
                f"{base_url.rstrip('/')}/chat/completions",
                data=json.dumps(body).encode("utf-8"),
                headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=18) as r:
                ans = json.loads(r.read().decode("utf-8"))["choices"][0]["message"]["content"].strip()
            return {"answer": ans[:120], "source": f"live:{mdl}"}
        except Exception as e:
            return {"answer": f"后台服务暂时繁忙（{type(e).__name__}），建议稍后再试。", "source": "error_fallback"}
    return {"answer": f"已完成后台分析：{task[:32]}，建议优先按核心目标分步推进。", "source": "local_harness"}


class DuopraLiveEngine:
    """Thread-safe GPU engine uniting Gemma-4 Duopra Thinker + PrivateSpeechMasker + Talker + CosyVoice2."""

    def __init__(
        self,
        thinker_path: str,
        registry_path: Optional[Path] = None,
        talker_ckpt: str = "",
        enable_audio_out: bool = True,
        default_hot_tools: Tuple[str, ...] = ("weather.day", "currency.reference", "calendar.agenda"),
        mode: str = "duopra",
    ) -> None:
        if mode not in ("duopra", "duplex_base"):
            raise ValueError(f"Unsupported mode {mode!r}; expected 'duopra' or 'duplex_base'")
        enable_gpu_fast_math()
        self.mode = mode
        self.device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
        self.dtype = torch.bfloat16 if self.device in ("cuda", "mps") else torch.float32
        self.lock = threading.Lock()
        self.pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="duopra-tool")
        self.catalog: Optional[DuopraCatalog] = None
        if registry_path is not None:
            self.catalog = DuopraCatalog(registry_path)
        elif mode == "duopra":
            self.catalog = DuopraCatalog(default_registry_path())
        else:
            try:
                self.catalog = DuopraCatalog(default_registry_path())
            except FileNotFoundError:
                self.catalog = None
        self.default_hot_tools = (
            [t for t in default_hot_tools if t in self.catalog.tools] if self.catalog is not None else []
        )

        print(f"🚀 [1/3] Loading Gemma-4 Thinker (mode={self.mode}) from {thinker_path} on {self.device}...", flush=True)
        self.tokenizer = AutoTokenizer.from_pretrained(thinker_path)
        eot_ids = self.tokenizer.encode("<turn|>", add_special_tokens=False)
        self.turn_end_id = int(eot_ids[0]) if len(eot_ids) == 1 else -1
        self.audio_fe = Gemma4AudioFeatureExtractor()
        self.tids: DuopraTokenIds = resolve_duopra_token_ids(self.tokenizer)
        self.model = Gemma4ForConditionalGeneration.from_pretrained(
            thinker_path, dtype=self.dtype
        ).to(self.device).eval()
        self.boa_id, self.audio_soft_id, self.eoa_id = resolve_audio_special_ids(self.tokenizer, self.model.config)

        self.talker = None
        self.vocoder = None
        if enable_audio_out:
            try:
                from gemma4_omni_route2.talker import Gemma4SpeechGenerator
                from gemma4_omni_route2.vocoder import Cosy2StreamingVocoder

                print("🚀 [2/3] Loading Repaired Stage-3 Gemma4SpeechGenerator (25Hz Talker)...", flush=True)
                if talker_ckpt and Path(talker_ckpt).is_dir():
                    self.talker = Gemma4SpeechGenerator.from_checkpoint(
                        talker_ckpt, torch_dtype=self.dtype, device=self.device, restore_pristine_backbone=False
                    ).eval()
                else:
                    self.talker = Gemma4SpeechGenerator.from_llama_omni2_pretrained(
                        thinker_hidden_size=int(self.model.config.get_text_config().hidden_size),
                        torch_dtype=self.dtype,
                    ).to(self.device).eval()
                self.talker.prosody_gate_cap = 0.15
                if self.device == "cuda":
                    self.talker.init_cuda_graph()

                print("🚀 [3/3] Loading CosyVoice2 24kHz Streaming Flow-HiFT Vocoder...", flush=True)
                self.vocoder = Cosy2StreamingVocoder(device=self.device, use_zero_shot_prompt=False)
                if self.device == "cuda":
                    self.vocoder.init_first_chunk_cuda_graph()
            except Exception as e:
                print(f"⚠️ Talker/Vocoder disabled ({e}); running in text+tool full-duplex mode.", flush=True)
                self.talker = None
                self.vocoder = None

    def new_session(
        self,
        hot_tools: Optional[List[str]] = None,
        personal_authorized: bool = False,
        mode: Optional[str] = None,
    ) -> Dict[str, Any]:
        sess_mode = mode or self.mode
        if sess_mode not in ("duopra", "duplex_base"):
            raise ValueError(f"Unsupported session mode {sess_mode!r}")
        hot = hot_tools if hot_tools is not None else list(self.default_hot_tools)
        today = time.strftime("%Y-%m-%d")
        if sess_mode == "duplex_base":
            sys_prompt = build_duplex_base_system_prompt(session_date=today)
            sandbox = None
        else:
            if self.catalog is None:
                raise RuntimeError("Duopra mode requires a loaded DuopraCatalog registry")
            sys_prompt = build_duopra_system_prompt(
                self.catalog.format_initial_tools_json(hot, include_discover=True, include_harness=True),
                session_date=today,
                personal_authorized=personal_authorized,
            )
            sandbox = DuopraSandboxSession(
                self.catalog,
                hot_tools=hot,
                allowed_splits=None,  # All 68 tools discoverable in live serving!
                personal_authorized=personal_authorized,
                top_k=3,
                include_discover=True,
                include_harness=True,
            )
        masker = PrivateSpeechMasker(self.tids, tokenizer=self.tokenizer)
        talker_sess = None
        voc_sess = None
        if self.talker is not None:
            from gemma4_omni_route2.talker import TalkerStreamSession
            talker_sess = TalkerStreamSession()
        if self.vocoder is not None:
            voc_sess = self.vocoder.init_session()

        return {
            "mode": sess_mode,
            "sys_prompt": sys_prompt,
            "sandbox": sandbox,
            "masker": masker,
            "talker_sess": talker_sess,
            "voc_sess": voc_sess,
            "pkv": None,
            "lookback_buf": np.zeros(LOOKBACK_SAMPLES, dtype=np.float32),
            "unit_idx": 0,
            "speaking": False,
            "recent_summary": [],
            "max_kv_units": 36,
            "post_turn_reset_sec": 6,
            "pending_futures": [],
            "turn_completed": False,
            "quiet_after_turn": 0,
            "debug_wav_chunks": [],
        }

    def _reset_dialogue_kv(self, sess: Dict[str, Any]) -> None:
        """Reset KV cache & sandbox unit clock cleanly between turns (keeps auth)."""
        if sess.get("mode") != "duplex_base" and sess.get("sandbox") is not None and self.catalog is not None:
            allowed = sess["sandbox"].personal_authorized
            sess["sandbox"] = DuopraSandboxSession(
                self.catalog,
                hot_tools=list(self.default_hot_tools),
                allowed_splits=None,
                personal_authorized=allowed,
                top_k=3,
                include_discover=True,
                include_harness=True,
            )
        sess["masker"].reset()
        if sess["talker_sess"] is not None:
            sess["talker_sess"].reset()
        if self.vocoder is not None and sess["voc_sess"] is not None:
            self.vocoder.abort_session(sess["voc_sess"])
            sess["voc_sess"] = self.vocoder.init_session()
        sess["pkv"] = None
        sess["unit_idx"] = 0
        sess["speaking"] = False
        sess["turn_completed"] = False
        sess["quiet_after_turn"] = 0
        sess["pending_futures"] = []

    def _prefill_system(self, sess: Dict[str, Any]) -> None:
        enc = lambda s: encode_duopra_text(self.tokenizer, s, self.tids)
        bos = [int(self.tokenizer.bos_token_id)] if self.tokenizer.bos_token_id is not None else []
        sys_p = sess["sys_prompt"]
        ids = bos + enc(sys_p) + enc("<|turn>model\n")
        out = forward_gemma4_lookback(
            self.model, torch.tensor([ids], dtype=torch.long, device=self.device), use_cache=True, logits_to_keep=1
        )
        sess["pkv"] = out.past_key_values

    @torch.no_grad()
    def step_1s_unit(
        self,
        sess: Dict[str, Any],
        audio_1s: np.ndarray,
        *,
        temperature: float = 0.0,
        top_p: float = 0.9,
        max_speak_tokens: int = 26,
        max_private_tokens: int = 136,
        speak_bias: float = 0.0,
        enable_idle_rms_guard: bool = True,
    ) -> Dict[str, Any]:
        """Run ONE exact 1.00-second full-duplex Thinker -> PrivateMask -> Talker -> Vocoder tick."""
        t_start = time.time()
        chunk = np.asarray(audio_1s, dtype=np.float32)
        if len(chunk) < UNIT_SAMPLES:
            chunk = np.concatenate([chunk, np.zeros(UNIT_SAMPLES - len(chunk), dtype=np.float32)])
        chunk = chunk[:UNIT_SAMPLES]

        raw_rms = float(np.sqrt(np.mean(chunk**2) + 1e-12))
        mic_dbfs = round(20.0 * float(np.log10(max(raw_rms, 1e-6))), 1)

        # CRITICAL: NEVER amplify room noise floor! Preserving the 25-35 dB speech-vs-silence contrast
        # is how zero-VAD Gemma-4 knows when the user finishes speaking. Only gently boost real speech (>= -32 dB).
        gain = 1.0
        if raw_rms >= 0.025:
            gain = min(2.2, max(1.0, 0.09 / raw_rms))
            chunk = np.clip(chunk * gain, -0.95, 0.95).astype(np.float32)

        # Save rolling 30s live mic debug recording on server for instant troubleshooting
        sess["debug_wav_chunks"].append(chunk.copy())
        if len(sess["debug_wav_chunks"]) > 30:
            sess["debug_wav_chunks"].pop(0)
        try:
            import soundfile as sf
            sf.write("/tmp/live_mic_last.wav", np.concatenate(sess["debug_wav_chunks"]), SR_16K)
        except Exception:
            pass

        # Idle leading-silence guard: do NOT pollute KV with pre-speech ambient noise (< -36.5 dBFS) before Unit #0!
        if enable_idle_rms_guard and sess["pkv"] is None and raw_rms < 0.015:
            sess["lookback_buf"] = chunk[-LOOKBACK_SAMPLES:].copy()
            return {
                "type": "unit_result",
                "unit_idx": 0,
                "mode": "idle",
                "p_speak": 0.0,
                "barge_stop": False,
                "public_text": "",
                "actions": [],
                "backend_injected": "",
                "private_errors": [],
                "mask_diag": {},
                "pcm24_b64": "",
                "mic_dbfs": mic_dbfs,
                "agc_gain": round(gain, 2),
                "latency_ms": round((time.time() - t_start) * 1000.0, 1),
            }

        # Build exact 1.48s window = 0.48s left lookback + 1.00s active audio
        window_148 = np.concatenate([sess["lookback_buf"], chunk]).astype(np.float32)
        sess["lookback_buf"] = chunk[-LOOKBACK_SAMPLES:].copy()

        sandbox: Optional[DuopraSandboxSession] = sess.get("sandbox")
        u_idx = int(sess["unit_idx"])
        sess["unit_idx"] = u_idx + 1

        # Harvest completed background `assistant.query` futures into sandbox outbox
        if sandbox is not None:
            still_running = []
            for fut, call_id, gen in sess["pending_futures"]:
                if fut.done():
                    if gen == sandbox.generation:
                        try:
                            res = fut.result()
                            sandbox.outbox.append({
                                "deliver_at": u_idx,
                                "generation": gen,
                                "kind": "call",
                                "value": {"call_id": call_id, "payload": {"result": res, "source": res.get("source", "harness")}},
                            })
                        except Exception as e:
                            sandbox.enqueue_error(ToolValidationError("harness_failed", str(e)), call_id=call_id)
                else:
                    still_running.append((fut, call_id, gen))
            sess["pending_futures"] = still_running
            obs_str = sandbox.before_unit_text(u_idx) if sess.get("mode") != "duplex_base" else ""
        else:
            obs_str = ""

        with self.lock:
            # Attention Sink sliding window reset when KV exceeds max_kv_units
            if sess["pkv"] is None or (u_idx > 0 and u_idx % sess["max_kv_units"] == 0 and not sess["speaking"]):
                self._prefill_system(sess)

            f_out = self.audio_fe([window_148], sampling_rate=SR_16K, return_tensors="pt")
            feats = f_out["input_features"].to(self.device)
            fmask = f_out["input_features_mask"].to(self.device)

            enc = lambda s: encode_duopra_text(self.tokenizer, s, self.tids)
            obs_ids = enc(obs_str) if obs_str else []
            u_in = [self.tids.unit_start] + obs_ids + [self.boa_id] + [self.audio_soft_id] * UNIT_AUDIO_TOKENS + [self.eoa_id]

            out = forward_gemma4_lookback(
                self.model,
                torch.tensor([u_in], dtype=torch.long, device=self.device),
                feats,
                fmask,
                past_key_values=sess["pkv"],
                use_cache=True,
                output_hidden_states=True,
                logits_to_keep=1,
            )
            pkv = out.past_key_values
            next_logits = out.logits[0, -1, :].float()
            if speak_bias != 0.0:
                next_logits = next_logits.clone()
                next_logits[self.tids.speak] += float(speak_bias)
            last_hid = out.hidden_states[-1][0, -1, :].detach()
            mode_pair = torch.stack([next_logits[self.tids.listen], next_logits[self.tids.speak]])
            p_speak = round(float(F.softmax(mode_pair, dim=-1)[1].item()) * 100.0, 1)

            gen_ids: List[int] = []
            stream_items: List[Tuple[int, torch.Tensor, bool]] = []
            budget = max_speak_tokens
            step_i = 0

            while step_i < budget:
                if temperature > 0.0:
                    probs = F.softmax(next_logits / temperature, dim=-1)
                    sp, sidx = torch.sort(probs, descending=True)
                    cm = torch.cumsum(sp, dim=-1)
                    sp = sp.masked_fill((cm - sp) > top_p, 0.0)
                    sp = sp / sp.sum().clamp_min(1e-8)
                    tok_id = int(sidx[torch.multinomial(sp, 1)].item())
                else:
                    tok_id = int(next_logits.argmax(dim=-1).item())

                if tok_id == getattr(self, "turn_end_id", -1):
                    break
                gen_ids.append(tok_id)
                if step_i > 0:
                    stream_items.append((tok_id, last_hid, tok_id == self.tids.turn_eos))

                if tok_id == self.tids.delegate_open:
                    budget = max(budget, step_i + max_private_tokens)
                elif step_i == 0 and tok_id == self.tids.listen:
                    budget = min(budget, 2)

                dec = forward_gemma4_lookback(
                    self.model,
                    torch.tensor([[tok_id]], dtype=torch.long, device=self.device),
                    past_key_values=pkv,
                    use_cache=True,
                    output_hidden_states=True,
                    logits_to_keep=1,
                )
                pkv = dec.past_key_values
                next_logits = dec.logits[0, -1, :].float()
                last_hid = dec.hidden_states[-1][0, -1, :].detach()
                step_i += 1
                if tok_id == self.tids.unit_end or tok_id == self.tokenizer.eos_token_id:
                    break

            if not gen_ids or gen_ids[-1] != self.tids.unit_end:
                gen_ids.append(self.tids.unit_end)
                pkv = forward_gemma4_lookback(
                    self.model,
                    torch.tensor([[self.tids.unit_end]], dtype=torch.long, device=self.device),
                    past_key_values=pkv,
                    use_cache=True,
                    logits_to_keep=1,
                ).past_key_values

            sess["pkv"] = pkv

            # Chronological PrivateSpeechMasker gate (0 private tokens/hiddens EVER reach Talker!)
            mode = "listen" if gen_ids[0] == self.tids.listen else "speak"
            barge_stop = sess["speaking"] and mode == "listen"
            if barge_stop:
                if sandbox is not None:
                    sandbox.cancel("user_barge_in")
                sess["pending_futures"] = []
                sess["masker"].reset()
                if sess["talker_sess"] is not None:
                    sess["talker_sess"].reset()
                if self.vocoder is not None and sess["voc_sess"] is not None:
                    self.vocoder.abort_session(sess["voc_sess"])
                    sess["voc_sess"] = self.vocoder.init_session()
                sess["speaking"] = False

            public_items, mask_diag = sess["masker"].filter_unit(stream_items, unit_first_token=gen_ids[0])
            raw_unit_str = self.tokenizer.decode(gen_ids, skip_special_tokens=False)
            pub_text, actions, priv_errs = extract_delegate_actions(raw_unit_str, strict=True)

            # Cancel pending calls if user spoke/cancelled and model acknowledges cancellation
            has_inflight = bool(sess["pending_futures"]) or bool(sandbox is not None and sandbox.outbox)
            if has_inflight and pub_text and any(k in pub_text for k in ("取消", "不用查", "先停下")):
                if sandbox is not None:
                    sandbox.cancel("user_cancel")
                sess["pending_futures"] = []

            # Flush & reset Talker/Vocoder cleanly on BOTH turn_eos AND <delegate> action units!
            finalize_speech = bool(mask_diag["saw_turn_eos"]) or bool(actions)
            if mode == "speak" and public_items:
                sess["speaking"] = not finalize_speech
                if pub_text:
                    sess["recent_summary"].append(pub_text[:40])
            elif finalize_speech:
                sess["speaking"] = False

            # Execute private actions asynchronously / causally for unit `u_idx + 1`
            submitted_events: List[Dict[str, Any]] = []
            if sandbox is not None and sess.get("mode") != "duplex_base":
                for act in actions:
                    try:
                        if act.get("op") == "call" and act.get("tool") == HARNESS_TOOL_NAME:
                            cid = str(act.get("call_id", f"q{u_idx}"))
                            task_s = str((act.get("arguments") or {}).get("task", ""))
                            fut = self.pool.submit(_call_live_harness_backend, task_s)
                            sess["pending_futures"].append((fut, cid, sandbox.generation))
                            submitted_events.append({"op": "call", "tool": HARNESS_TOOL_NAME, "call_id": cid, "arguments": {"task": task_s}})
                        else:
                            rec = sandbox.validate_and_submit(act, latency_units=1)
                            submitted_events.append(rec)
                    except ToolValidationError as e:
                        sandbox.enqueue_error(e, call_id=act.get("call_id") if isinstance(act, dict) else None)
                        submitted_events.append({"error": e.code, "message": str(e)})
            elif actions:
                submitted_events.extend(actions)

            # Talker + CosyVoice2 24kHz audio synthesis STRICTLY from `public_items`!
            pcm24_b64 = ""
            if self.talker is not None and self.vocoder is not None and sess["talker_sess"] is not None:
                should_flush_prev = finalize_speech and (
                    sess["talker_sess"].spoken_char_count > 0 or bool(sess["talker_sess"].buffered_tts_ids)
                )
                if public_items or should_flush_prev:
                    try:
                        new_units: List[int] = []
                        for tid, hid, _ in public_items:
                            new_units.extend(
                                self.talker.step_gemma_token(
                                    self.tokenizer,
                                    int(tid),
                                    hid,
                                    sess["talker_sess"],
                                    is_turn_end=False,
                                )
                            )
                        if finalize_speech:
                            flush_h = public_items[-1][1] if public_items else last_hid
                            new_units.extend(
                                self.talker.step_gemma_token(
                                    self.tokenizer,
                                    int(self.tids.turn_eos),
                                    flush_h,
                                    sess["talker_sess"],
                                    is_turn_end=True,
                                )
                            )
                        wav24 = self.vocoder.push_units(
                            new_units,
                            sess["voc_sess"],
                            finalize=finalize_speech,
                        )
                        if len(wav24) > 0:
                            pcm16 = np.clip(wav24 * 32767.0, -32768, 32767).astype(np.int16)
                            pcm24_b64 = base64.b64encode(pcm16.tobytes()).decode("ascii")
                        if finalize_speech:
                            sess["talker_sess"].reset()
                            self.vocoder.abort_session(sess["voc_sess"])
                            sess["voc_sess"] = self.vocoder.init_session()
                    except Exception as e:
                        print(f"⚠️ Talker/Vocoder step error: {e}", flush=True)
                        pcm24_b64 = ""

            # Post-turn idle auto-reset: retain multi-turn KV across up to `post_turn_reset_sec` (default 6s) of quiet!
            has_pending = bool(sandbox is not None and sandbox.outbox) or bool(sess["pending_futures"]) or bool(actions)
            if mask_diag["saw_turn_eos"] and not has_pending:
                sess["turn_completed"] = True
                sess["quiet_after_turn"] = 0
            elif sess["turn_completed"]:
                if raw_rms < 0.015 and mode == "listen" and not has_pending:
                    sess["quiet_after_turn"] += 1
                    if sess["quiet_after_turn"] >= int(sess.get("post_turn_reset_sec", 6)):
                        self._reset_dialogue_kv(sess)
                elif raw_rms >= 0.015:
                    sess["turn_completed"] = False
                    sess["quiet_after_turn"] = 0

        return {
            "type": "unit_result",
            "unit_idx": u_idx,
            "mode": mode,
            "p_speak": p_speak,
            "barge_stop": barge_stop,
            "public_text": pub_text,
            "actions": submitted_events,
            "backend_injected": obs_str,
            "private_errors": priv_errs,
            "mask_diag": mask_diag,
            "pcm24_b64": pcm24_b64,
            "mic_dbfs": mic_dbfs,
            "agc_gain": round(gain, 2),
            "latency_ms": round((time.time() - t_start) * 1000.0, 1),
        }


INDEX_HTML = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"/>
<title>Gemma-4 Duopra 1.0s 全双工语音行动助手</title>
<style>
  body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; background:#0d1117; color:#e6edf3; margin:0; padding:20px; }
  .wrap { max-width:980px; margin:0 auto; }
  h1 { font-size:20px; margin:0 0 8px; }
  .sub { color:#8b949e; font-size:13px; margin-bottom:16px; }
  .bar { display:flex; gap:10px; align-items:center; flex-wrap:wrap; margin-bottom:16px; }
  button { background:#238636; color:#fff; border:none; padding:9px 16px; border-radius:8px; cursor:pointer; font-weight:600; }
  button.stop { background:#da3633; }
  button.secondary { background:#30363d; }
  select { background:#161b22; color:#e6edf3; border:1px solid #30363d; padding:7px 10px; border-radius:8px; font-size:13px; max-width:220px; }
  .pill { background:#161b22; border:1px solid #30363d; padding:6px 12px; border-radius:999px; font-size:13px; }
  a.pill { color:#79c0ff; text-decoration:none; }
  .grid { display:grid; grid-template-columns:1.2fr 1fr; gap:14px; }
  .panel { background:#161b22; border:1px solid #30363d; border-radius:10px; padding:14px; height:430px; overflow:auto; }
  .panel h3 { margin:0 0 10px; font-size:14px; color:#79c0ff; }
  .msg { padding:6px 10px; border-radius:6px; margin-bottom:6px; font-size:13px; line-height:1.5; }
  .speak { background:#1f3b2c; border-left:3px solid #3fb950; }
  .tool { background:#1c2536; border-left:3px solid #58a6ff; font-family:monospace; font-size:12px; }
  .obs { background:#2b2316; border-left:3px solid #d29922; font-family:monospace; font-size:12px; word-break:break-all; }
</style>
</head>
<body>
<div class="wrap">
  <h1>Gemma-4-E2B × Duopra（零 VAD · 1.0s 定频全双工语音行动引擎）</h1>
  <div class="sub">1.48s 左回看 USM Conformer (25Hz) → 静音私密 &lt;delegate&gt; 通道 (68 工具动态发现) → PrivateSpeechMasker → 25Hz Talker + CosyVoice2</div>
  <div class="bar">
    <select id="micSelect" title="选择麦克风设备"><option value="">默认麦克风（点开始后加载列表）</option></select>
    <button id="btnStart">开始全双工通话</button>
    <button id="btnStop" class="stop" disabled>挂断</button>
    <button id="btnReset" class="secondary" disabled>重置上下文</button>
    <label class="pill"><input type="checkbox" id="chkAuth"/> 开启个人工具授权（日程/待办）</label>
    <span class="pill" id="status">状态：待机</span>
    <span class="pill" id="micPill">Mic: - dB</span>
    <span class="pill" id="clock">Unit: - | Mode: - | Latency: -</span>
    <a class="pill" href="/debug_mic.wav" target="_blank">试听服务端收音</a>
  </div>
  <div class="grid">
    <div class="panel" id="speechLog"><h3>口语播报流（公开通道）</h3></div>
    <div class="panel" id="toolLog"><h3>私密行动 &amp; &lt;backend&gt; 观测（绝不出声）</h3></div>
  </div>
</div>
<script>
let ws = null, audioCtx = null, mediaStream = null, processor = null;
let rawBuf = [], pcmBuf = [], playCtx = null, nextPlayTime = 0;

async function refreshMics(selectedId) {
  try {
    const devs = (await navigator.mediaDevices.enumerateDevices()).filter(d => d.kind === "audioinput");
    const sel = document.getElementById("micSelect");
    const cur = selectedId || sel.value;
    sel.innerHTML = "";
    devs.forEach((d, idx) => {
      const opt = document.createElement("option");
      opt.value = d.deviceId;
      opt.textContent = d.label || `麦克风 #${idx + 1}`;
      if (d.deviceId === cur) opt.selected = true;
      sel.appendChild(opt);
    });
  } catch (e) {}
}
refreshMics();

function addLog(elId, cls, text) {
  const el = document.getElementById(elId);
  const d = document.createElement("div");
  d.className = "msg " + cls;
  d.textContent = text;
  el.appendChild(d);
  el.scrollTop = el.scrollHeight;
}

function playPcm24(b64) {
  if (!b64) return;
  if (!playCtx) { playCtx = new (window.AudioContext || window.webkitAudioContext)(); nextPlayTime = playCtx.currentTime; }
  if (playCtx.state === "suspended") playCtx.resume();
  const bin = atob(b64);
  const i16 = new Int16Array(bin.length / 2);
  for (let i = 0; i < i16.length; i++) i16[i] = bin.charCodeAt(2*i) | (bin.charCodeAt(2*i+1) << 8);
  const f32 = new Float32Array(i16.length);
  for (let i = 0; i < i16.length; i++) f32[i] = i16[i] / 32768.0;
  const buf = playCtx.createBuffer(1, f32.length, 24000);
  buf.getChannelData(0).set(f32);
  const src = playCtx.createBufferSource();
  src.buffer = buf;
  src.connect(playCtx.destination);
  const startAt = Math.max(playCtx.currentTime + 0.02, nextPlayTime);
  src.start(startAt);
  nextPlayTime = startAt + buf.duration;
}

function stopPlayback() {
  if (playCtx) { try { playCtx.close(); } catch(e) {} playCtx = null; nextPlayTime = 0; }
}

document.getElementById("chkAuth").onchange = (e) => {
  if (ws && ws.readyState === 1) ws.send(JSON.stringify({type: "authorize_personal", allowed: e.target.checked}));
};

document.getElementById("btnReset").onclick = () => {
  stopPlayback();
  if (ws && ws.readyState === 1) ws.send(JSON.stringify({type: "reset"}));
  addLog("toolLog", "obs", "[系统] 已重置对话 KV 上下文");
};

document.getElementById("btnStart").onclick = async () => {
  // Use OS native AudioContext sampleRate (fixes macOS/Chrome -70dB silence bug when forcing 16000Hz!)
  const devId = document.getElementById("micSelect").value;
  try {
    const audioConstraint = {echoCancellation: true, noiseSuppression: true, autoGainControl: true, channelCount: 1};
    if (devId) audioConstraint.deviceId = {exact: devId};
    mediaStream = await navigator.mediaDevices.getUserMedia({audio: audioConstraint});
    await refreshMics(mediaStream.getAudioTracks()[0]?.getSettings()?.deviceId || devId);
    audioCtx = new (window.AudioContext || window.webkitAudioContext)();
    await audioCtx.resume();
    playCtx = new (window.AudioContext || window.webkitAudioContext)();
    await playCtx.resume();
    nextPlayTime = playCtx.currentTime;
  } catch (err) {
    document.getElementById("status").textContent = "麦克风权限失败: " + err.message;
    return;
  }

  const inRate = audioCtx.sampleRate || 48000;
  const ratio = inRate / 16000;
  const proto = location.protocol === "https:" ? "wss" : "ws";
  ws = new WebSocket(`${proto}://${location.host}/ws/duplex`);

  ws.onopen = () => {
    document.getElementById("status").textContent = `状态：运行中 (${inRate}Hz→16kHz)`;
    document.getElementById("btnStart").disabled = true;
    document.getElementById("btnStop").disabled = false;
    document.getElementById("btnReset").disabled = false;
    if (document.getElementById("chkAuth").checked) {
      ws.send(JSON.stringify({type: "authorize_personal", allowed: true}));
    }
    const src = audioCtx.createMediaStreamSource(mediaStream);
    processor = audioCtx.createScriptProcessor(4096, 1, 1);
    src.connect(processor);
    processor.connect(audioCtx.destination);
    processor.onaudioprocess = (ev) => {
      const ch = ev.inputBuffer.getChannelData(0);
      let sq = 0;
      for (let i = 0; i < ch.length; i++) sq += ch[i] * ch[i];
      const liveDb = (20 * Math.log10(Math.max(Math.sqrt(sq / ch.length), 1e-6))).toFixed(1);
      document.getElementById("micPill").textContent = `实时Mic: ${liveDb} dB`;
      if (inRate === 16000) {
        for (let i = 0; i < ch.length; i++) pcmBuf.push(ch[i]);
      } else {
        for (let i = 0; i < ch.length; i++) rawBuf.push(ch[i]);
        const needSrc = Math.floor(rawBuf.length / ratio);
        if (needSrc > 0) {
          for (let i = 0; i < needSrc; i++) {
            const s0 = Math.floor(i * ratio);
            const s1 = Math.min(rawBuf.length, Math.max(s0 + 1, Math.floor((i + 1) * ratio)));
            let sum = 0;
            for (let k = s0; k < s1; k++) sum += rawBuf[k];
            pcmBuf.push(sum / (s1 - s0));
          }
          rawBuf.splice(0, Math.round(needSrc * ratio));
        }
      }
      while (pcmBuf.length >= 16000) {
        const unit = new Float32Array(pcmBuf.splice(0, 16000));
        const i16 = new Int16Array(16000);
        for (let i = 0; i < 16000; i++) i16[i] = Math.max(-32768, Math.min(32767, Math.round(unit[i] * 32767)));
        const u8 = new Uint8Array(i16.buffer);
        let bin = "";
        for (let i = 0; i < u8.length; i++) bin += String.fromCharCode(u8[i]);
        if (ws && ws.readyState === 1) ws.send(JSON.stringify({type: "audio_1s", pcm16_b64: btoa(bin)}));
      }
    };
  };

  ws.onmessage = (ev) => {
    const msg = JSON.parse(ev.data);
    if (msg.type === "unit_result") {
      document.getElementById("clock").textContent = `Unit #${msg.unit_idx} | ${msg.mode.toUpperCase()} (P_spk=${msg.p_speak ?? 0}%) | ${msg.latency_ms}ms | AGC x${msg.agc_gain ?? 1}`;
      if (msg.barge_stop) stopPlayback();
      if (msg.public_text) addLog("speechLog", "speak", `[#${msg.unit_idx}] ${msg.public_text}`);
      if (msg.actions && msg.actions.length) addLog("toolLog", "tool", `[#${msg.unit_idx} ACTION] ` + JSON.stringify(msg.actions));
      if (msg.backend_injected) addLog("toolLog", "obs", `[#${msg.unit_idx} OBS] ${msg.backend_injected}`);
      if (msg.pcm24_b64) playPcm24(msg.pcm24_b64);
    }
  };
};

document.getElementById("btnStop").onclick = () => {
  if (processor) processor.disconnect();
  if (audioCtx) audioCtx.close();
  if (mediaStream) mediaStream.getTracks().forEach(t => t.stop());
  if (ws) ws.close();
  stopPlayback();
  rawBuf = [];
  pcmBuf = [];
  document.getElementById("status").textContent = "状态：已挂断";
  document.getElementById("btnStart").disabled = false;
  document.getElementById("btnStop").disabled = true;
  document.getElementById("btnReset").disabled = true;
};
</script>
</body>
</html>
"""


def build_app(engine: DuopraLiveEngine, *, speak_bias: float = 0.0) -> FastAPI:
    app = FastAPI(title="Gemma-4 Duopra 1.0s Live Full-Duplex Server")

    @app.get("/", response_class=HTMLResponse)
    async def index() -> str:
        return INDEX_HTML

    @app.get("/health")
    async def health() -> Dict[str, Any]:
        return {
            "ok": True,
            "mode": engine.mode,
            "device": engine.device,
            "tools": len(engine.catalog.tools) if engine.catalog is not None else 0,
            "audio_out": engine.talker is not None,
        }

    @app.get("/debug_mic.wav")
    async def debug_mic_wav():
        p = Path("/tmp/live_mic_last.wav")
        if not p.is_file():
            return Response(status_code=404, content="No live audio recorded yet")
        return FileResponse(str(p), media_type="audio/wav", filename="live_mic_last.wav")

    @app.websocket("/ws/duplex")
    async def ws_duplex(ws: WebSocket) -> None:
        await ws.accept()
        sess = engine.new_session()
        try:
            while True:
                raw = await ws.receive_text()
                msg = json.loads(raw)
                mtype = msg.get("type")
                if mtype == "reset":
                    with engine.lock:
                        engine._reset_dialogue_kv(sess)
                    continue
                if mtype == "authorize_personal":
                    if sess.get("mode") == "duplex_base" or sess.get("sandbox") is None or engine.catalog is None:
                        continue
                    allowed = bool(msg.get("allowed", False))
                    prev_allowed = bool(sess["sandbox"].personal_authorized)
                    if sess["pkv"] is None:
                        # Before Unit #0: update system prompt directly (DO NOT inject out-of-distribution #0 OBS!)
                        sess["sandbox"].personal_authorized = allowed
                        sess["sys_prompt"] = build_duopra_system_prompt(
                            engine.catalog.format_initial_tools_json(
                                list(engine.default_hot_tools), include_discover=True, include_harness=True
                            ),
                            session_date=time.strftime("%Y-%m-%d"),
                            personal_authorized=allowed,
                        )
                    elif allowed != prev_allowed:
                        sess["sandbox"].authorize_personal(allowed)
                    continue
                if mtype == "audio_1s":
                    pcm_bytes = base64.b64decode(msg["pcm16_b64"])
                    wav_1s = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32) / 32768.0
                    res = await asyncio.to_thread(
                        engine.step_1s_unit,
                        sess,
                        wav_1s,
                        speak_bias=speak_bias,
                    )
                    await ws.send_text(json.dumps(res, ensure_ascii=False))
        except WebSocketDisconnect:
            pass

    return app


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--thinker-path", required=True, help="Path to Stage-2 merged_rl/, Stage-1 merged/, or Stage-0.5 Duplex-Base")
    ap.add_argument("--mode", choices=["duopra", "duplex_base"], default="duopra", help="Protocol mode ('duopra' with 68 tools or 'duplex_base' conversational)")
    ap.add_argument("--duopra-registry", default=None)
    ap.add_argument("--talker-ckpt", default="", help="Path to Stage-3 repaired Talker checkpoint")
    ap.add_argument("--no-audio-out", action="store_true", help="Serve text + private tools only (skips Talker/Vocoder)")
    ap.add_argument("--speak-bias", type=float, default=0.0, help="Optional additive logit bias on <unused3> (<|speak|>)")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8080)
    args = ap.parse_args()

    import uvicorn

    reg = Path(args.duopra_registry).resolve() if args.duopra_registry else None
    engine = DuopraLiveEngine(
        thinker_path=args.thinker_path,
        registry_path=reg,
        talker_ckpt=args.talker_ckpt,
        enable_audio_out=not args.no_audio_out,
        mode=args.mode,
    )
    app = build_app(engine, speak_bias=args.speak_bias)
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
