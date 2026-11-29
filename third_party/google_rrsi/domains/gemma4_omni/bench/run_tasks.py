#!/usr/bin/env python3
"""Execute Gemma-4-E2B Route 2 RRSI benchmark tasks using a candidate worktree's harness."""

from __future__ import annotations

import argparse
import base64
import dataclasses
import json
import os
import sys
import urllib.request
from pathlib import Path
from typing import Any, Dict, List

import numpy as np


def _post_json(url: str, payload: Dict[str, Any]) -> Dict[str, Any]:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=240) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _fetch_wav_16k(gw_base: str, text: str, target_rms: float | None = None) -> np.ndarray:
    res = _post_json(f"{gw_base}/synth_16k", {"text": text})
    raw = base64.b64decode(res["pcm16_b64"])
    wav = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if target_rms is not None:
        cur = float(np.sqrt(np.mean(wav**2) + 1e-12))
        if cur > 1e-5:
            wav = np.clip(wav * (target_rms / cur), -0.98, 0.98)
    return wav.astype(np.float32)


def _wav_to_b64(wav: np.ndarray) -> str:
    i16 = np.clip(wav * 32767.0, -32768, 32767).astype(np.int16).tobytes()
    return base64.b64encode(i16).decode("ascii")


def _chop_frames(wav: np.ndarray, frame_len: int) -> List[np.ndarray]:
    rem = len(wav) % frame_len
    if rem:
        wav = np.pad(wav, (0, frame_len - rem))
    return [wav[i : i + frame_len] for i in range(0, len(wav), frame_len)]


def run_single_trial(
    harness_mod: Any,
    gw_base: str,
    task: Dict[str, Any],
    trial_idx: int,
) -> tuple[Dict[str, Any], Dict[str, Any]]:
    cfg = harness_mod.OmniHarnessConfig()
    tool_reg = harness_mod.ToolRegistry(harness_mod.LIVE_TOOLS_SCHEMA)
    skill_reg = harness_mod.SkillRegistry()
    ctx_mgr = harness_mod.ContextManager(cfg)
    tool_decl = harness_mod.format_gemma4_tool_declarations(tool_reg.schemas)
    sys_prompt = harness_mod.build_system_prompt(tool_decl, skill_reg)
    filler_txt = harness_mod.select_tool_filler(cfg.default_tool_filler)

    f_len = cfg.frame_samples
    dt = f_len / float(cfg.sample_rate_in)
    rng = np.random.RandomState(1000 + trial_idx * 37 + abs(hash(task["id"])) % 997)

    suite = task["suite"]
    duplex_events: List[Dict[str, Any]] = []
    submitted_wavs: List[np.ndarray] = []
    barge_triggered = False
    barge_latency_ms: float | None = None

    def _call_gateway(
        trigger_mode: str,
        u_wav: np.ndarray | None = None,
        speech_hint: str = "",
        tool_obs: str | None = None,
        text_q: str | None = None,
        reset_sess: bool = True,
        compute_asr: bool = False,
        sys_override: str | None = None,
    ) -> Dict[str, Any]:
        return _post_json(
            f"{gw_base}/run_omni_turn",
            {
                "reset_session": reset_sess,
                "system_prompt": sys_override or sys_prompt,
                "trigger_mode": trigger_mode,
                "user_wav_b64": _wav_to_b64(u_wav) if u_wav is not None else None,
                "speech_hint_for_mock": speech_hint,
                "tool_obs": tool_obs,
                "text_query": text_q,
                "max_new_tokens": cfg.max_new_tokens,
                "talker_temperature": cfg.talker_temperature,
                "turn_end_temperature": cfg.turn_end_temperature,
                "turn_end_subchunk_size": cfg.turn_end_subchunk_size,
                "prog_bucket_sizes": list(cfg.prog_bucket_sizes),
                "tail_chunk_units": cfg.tail_chunk_units,
                "vocoder_coalesce_after_units": cfg.vocoder_coalesce_after_units,
                "vocoder_min_chunk_units": cfg.vocoder_min_chunk_units,
                "filler_text": filler_txt,
                "compute_asr": compute_asr,
            },
        )

    # ---- Suite 1: Full-Duplex Frame Stream Simulation ----------------------
    if suite == "duplex":
        ctrl = harness_mod.DuplexTurnController(cfg=cfg, duplex_mode=task.get("duplex_mode", "speaker"))
        scen = task["scenario"]
        now_t = 10.0

        if scen in ("barge_in_with_stale_inflight_flags", "speaker_loud_human_barge"):
            ctrl.on_ai_audio_emitted(now_t, 3.5)
            echo_wav = _fetch_wav_16k(gw_base, "人工智能正在播报一段背景语音内容", float(task.get("echo_rms", 0.015)))
            user_wav = _fetch_wav_16k(gw_base, task["speech_text"], float(task.get("speech_rms", 0.05)))
            echo_frames = _chop_frames(echo_wav, f_len)[:6]
            user_frames = _chop_frames(user_wav, f_len)
            sil_frames = [
                (0.003 * rng.randn(f_len)).astype(np.float32) for _ in range(10)
            ]

            # 1) 6 frames of AI playing before user speaks
            for f in echo_frames:
                now_t += dt
                rms = float(np.sqrt(np.mean(f**2)))
                dec = ctrl.step_frame(f, rms, now_t, is_generating=True, client_ai_playing=True)
                if dec.trigger_barge_in:
                    barge_triggered = True

            # 2) User starts speaking to interrupt! Note: first `stale_inflight_frames` AFTER
            #    barge-in STILL carry `client_ai_playing=True` simulating WebSocket tunnel lag!
            onset_t = now_t
            stale_left = int(task.get("stale_inflight_frames", 3))
            ai_still_gen = True
            for idx_u, uf in enumerate(user_frames + sil_frames):
                now_t += dt
                mix = uf
                if ai_still_gen and idx_u < len(echo_frames):
                    mix = np.clip(uf + 0.5 * echo_frames[idx_u % len(echo_frames)], -0.99, 0.99)
                rms = float(np.sqrt(np.mean(mix**2)))
                if ai_still_gen:
                    client_flag = True
                elif stale_left > 0:
                    client_flag = True
                    stale_left -= 1
                else:
                    client_flag = False

                dec = ctrl.step_frame(mix, rms, now_t, is_generating=ai_still_gen, client_ai_playing=client_flag)
                if dec.trigger_barge_in:
                    if not barge_triggered:
                        barge_latency_ms = round((now_t - onset_t) * 1000.0, 1)
                    barge_triggered = True
                    ai_still_gen = False
                if dec.submit_utterance is not None:
                    submitted_wavs.append(dec.submit_utterance)
                if idx_u < 28 or dec.trigger_barge_in or dec.submit_utterance is not None:
                    duplex_events.append(
                        {
                            "t": round(now_t - 10.0, 2),
                            "rms": round(rms, 4),
                            "client_ai_playing": client_flag,
                            "barge": dec.trigger_barge_in,
                            "submitted_samples": len(dec.submit_utterance) if dec.submit_utterance is not None else 0,
                        }
                    )

        elif scen == "speaker_echo_reverb_bleed":
            ctrl.on_ai_audio_emitted(now_t, 2.2)
            bleed = _fetch_wav_16k(gw_base, task["speech_text"], float(task.get("echo_rms", 0.042)))
            b_frames = _chop_frames(bleed, f_len)[:18]
            tail_n = int(task.get("reverb_tail_frames", 8))
            for i, bf in enumerate(b_frames):
                now_t += dt
                # Simulate browser speaker guard (<0.068 dropped in speaker mode unless harness broke config)
                rms = float(np.sqrt(np.mean(bf**2)))
                if task.get("duplex_mode") == "speaker" and rms < 0.068:
                    continue
                dec = ctrl.step_frame(bf, rms, now_t, is_generating=True, client_ai_playing=True)
                if dec.trigger_barge_in:
                    barge_triggered = True
                if dec.submit_utterance is not None:
                    submitted_wavs.append(dec.submit_utterance)
            for j in range(tail_n):
                now_t += dt
                decay = float(task.get("echo_rms", 0.042)) * (0.78 ** (j + 1))
                tf = b_frames[j % len(b_frames)] * (decay / max(float(task.get("echo_rms", 0.042)), 1e-4))
                rms = float(np.sqrt(np.mean(tf**2)))
                dec = ctrl.step_frame(tf, rms, now_t, is_generating=False, client_ai_playing=(j < 3))
                if dec.trigger_barge_in:
                    barge_triggered = True
                if dec.submit_utterance is not None:
                    submitted_wavs.append(dec.submit_utterance)
                duplex_events.append({"t": round(now_t - 10.0, 2), "rms": round(rms, 4), "barge": dec.trigger_barge_in})

        elif scen == "impulse_tap_and_cough":
            ctrl.on_ai_audio_emitted(now_t, 1.2)
            for phase in ("during_ai", "quiet_idle"):
                for k_f in range(10):
                    now_t += dt
                    f = (0.003 * rng.randn(f_len)).astype(np.float32)
                    if k_f == 3:
                        # Sharp desk tap / click spike (high crest factor, single frame)
                        f[100:112] = float(task.get("impulse_peak", 0.65))
                    rms = float(np.sqrt(np.mean(f**2)))
                    ai_on = phase == "during_ai"
                    if not ai_on and k_f == 0:
                        now_t += 1.5
                    dec = ctrl.step_frame(f, rms, now_t, is_generating=ai_on, client_ai_playing=ai_on)
                    if dec.trigger_barge_in:
                        barge_triggered = True
                    if dec.submit_utterance is not None:
                        submitted_wavs.append(dec.submit_utterance)
                    duplex_events.append(
                        {"phase": phase, "k": k_f, "rms": round(rms, 4), "barge": dec.trigger_barge_in,
                         "submitted": dec.submit_utterance is not None}
                    )

        elif scen == "mid_sentence_hesitation":
            w_a = _fetch_wav_16k(gw_base, task["clause_a"], float(task.get("speech_rms", 0.05)))
            w_b = _fetch_wav_16k(gw_base, task["clause_b"], float(task.get("speech_rms", 0.05)))
            pause_frames_n = max(1, int(round(float(task.get("pause_ms", 320)) / 80.0)))
            frames_a = _chop_frames(w_a, f_len)[:5]
            frames_p = [(0.003 * rng.randn(f_len)).astype(np.float32) for _ in range(pause_frames_n)]
            frames_b = _chop_frames(w_b, f_len)
            frames_end = [(0.003 * rng.randn(f_len)).astype(np.float32) for _ in range(10)]
            for idx_f, f in enumerate(frames_a + frames_p + frames_b + frames_end):
                now_t += dt
                rms = float(np.sqrt(np.mean(f**2)))
                dec = ctrl.step_frame(f, rms, now_t, is_generating=False, client_ai_playing=False)
                if dec.submit_utterance is not None:
                    submitted_wavs.append(dec.submit_utterance)
                duplex_events.append(
                    {"step": idx_f, "rms": round(rms, 4), "submitted": dec.submit_utterance is not None}
                )

        gw_res: Dict[str, Any] = {}
        if submitted_wavs:
            hint_txt = task.get("speech_text") or f"{task.get('clause_a', '')}{task.get('clause_b', '')}"
            gw_res = _call_gateway("user_audio", u_wav=submitted_wavs[-1], speech_hint=hint_txt)

        raw_out = gw_res.get("raw_output", "")
        clean_spoken, calls = harness_mod.parse_gemma4_tool_calls(raw_out, tool_reg)
        clean_spoken = harness_mod.subcall_verify_spoken(clean_spoken)

        traj = {
            "config_snapshot": dataclasses.asdict(cfg),
            "system_prompt": sys_prompt,
            "duplex_events": duplex_events,
            "barge_triggered": barge_triggered,
            "barge_latency_ms": barge_latency_ms,
            "n_submitted_utterances": len(submitted_wavs),
            "submitted_audio_sec": round(len(submitted_wavs[-1]) / 16000.0, 3) if submitted_wavs else 0.0,
            "raw_output": raw_out,
            "tool_calls": calls,
            "clean_spoken": clean_spoken,
            "post_tool_spoken": "",
            "ttfa_ms": gw_res.get("ttfa_ms"),
            "audio_duration_sec": gw_res.get("audio_duration_sec", 0.0),
            "n_audio_chunks": gw_res.get("n_audio_chunks", 0),
            "max_underrun_ms": gw_res.get("max_underrun_ms", 0.0),
            "chunk_trace": gw_res.get("chunk_trace", []),
            "asr_transcript": "",
            "asr_cer": None,
        }
        meta = {"status": "ok", "cost_units": int(gw_res.get("token_count", 16))}
        return traj, meta

    # ---- Multi-Turn IQ / Memory Task ---------------------------------------
    if task.get("multi_turn"):
        turns = task["multi_turn"]
        w1 = harness_mod.prepare_utterance_audio(_chop_frames(_fetch_wav_16k(gw_base, turns[0], 0.06), f_len), cfg)
        ctx_mgr.record_user_hint(turns[0])
        r1 = _call_gateway("user_audio", u_wav=w1, speech_hint=turns[0], reset_sess=True)
        c1, calls1 = harness_mod.parse_gemma4_tool_calls(r1.get("raw_output", ""), tool_reg)
        ctx_mgr.record_assistant_turn(c1, calls1)

        # Simulate context compaction so SessionMemory + ContextManager are genuinely exercised!
        sys_turn2 = harness_mod.build_system_prompt(
            tool_decl, skill_reg, memory_hint=ctx_mgr.memory.recall()
        )
        w2 = harness_mod.prepare_utterance_audio(_chop_frames(_fetch_wav_16k(gw_base, turns[1], 0.06), f_len), cfg)
        r2 = _call_gateway(
            "user_audio", u_wav=w2, speech_hint=turns[1], reset_sess=False, sys_override=sys_turn2
        )
        raw_out = r2.get("raw_output", "")
        clean_spoken, calls = harness_mod.parse_gemma4_tool_calls(raw_out, tool_reg)
        clean_spoken = harness_mod.subcall_verify_spoken(clean_spoken)
        traj = {
            "config_snapshot": dataclasses.asdict(cfg),
            "system_prompt": sys_turn2,
            "duplex_events": [{"turn1_spoken": c1}],
            "raw_output": raw_out,
            "tool_calls": calls,
            "clean_spoken": clean_spoken,
            "post_tool_spoken": "",
            "ttfa_ms": r2.get("ttfa_ms"),
            "audio_duration_sec": r2.get("audio_duration_sec"),
            "n_audio_chunks": r2.get("n_audio_chunks"),
            "max_underrun_ms": r2.get("max_underrun_ms", 0.0),
            "chunk_trace": r2.get("chunk_trace", []),
            "asr_transcript": "",
            "asr_cer": None,
        }
        meta = {"status": "ok", "cost_units": int(r1.get("token_count", 16) + r2.get("token_count", 16))}
        return traj, meta

    # ---- Suites 2, 3, 4, 5: Single-Utterance Audio -> Thinker -> Talker -> Vocoder
    raw_wav = _fetch_wav_16k(gw_base, task["speech_text"], 0.055)
    cond_wav = harness_mod.prepare_utterance_audio(_chop_frames(raw_wav, f_len), cfg)
    need_asr = suite == "voice"
    gw_res = _call_gateway(
        "user_audio",
        u_wav=cond_wav,
        speech_hint=task["speech_text"],
        reset_sess=True,
        compute_asr=need_asr and not task.get("tool_mock_result"),
    )
    raw_out = gw_res.get("raw_output", "")
    clean_spoken, calls = harness_mod.parse_gemma4_tool_calls(raw_out, tool_reg)
    clean_spoken = harness_mod.subcall_verify_spoken(clean_spoken)

    post_tool_spoken = ""
    extra_tokens = 0
    asr_transcript = gw_res.get("asr_transcript", "")
    if calls and task.get("tool_mock_result"):
        obs_str = harness_mod.format_gemma4_tool_response(calls[0]["name"], task["tool_mock_result"])
        gw_post = _call_gateway(
            "tool_obs",
            tool_obs=obs_str,
            speech_hint=json.dumps(task["tool_mock_result"], ensure_ascii=False),
            reset_sess=False,
            compute_asr=need_asr,
        )
        post_clean, _ = harness_mod.parse_gemma4_tool_calls(gw_post.get("raw_output", ""), tool_reg)
        post_tool_spoken = harness_mod.subcall_verify_spoken(post_clean)
        extra_tokens = int(gw_post.get("token_count", 16))
        if need_asr:
            asr_transcript = gw_post.get("asr_transcript", "")

    traj = {
        "config_snapshot": dataclasses.asdict(cfg),
        "system_prompt": sys_prompt,
        "duplex_events": [],
        "raw_output": raw_out,
        "tool_calls": calls,
        "clean_spoken": clean_spoken,
        "post_tool_spoken": post_tool_spoken,
        "ttfa_ms": gw_res.get("ttfa_ms"),
        "audio_duration_sec": gw_res.get("audio_duration_sec"),
        "n_audio_chunks": gw_res.get("n_audio_chunks"),
        "max_underrun_ms": gw_res.get("max_underrun_ms", 0.0),
        "chunk_trace": gw_res.get("chunk_trace", []),
        "audio_peak": gw_res.get("audio_peak", 0.0),
        "has_nan": gw_res.get("has_nan", False),
        "asr_transcript": asr_transcript,
        "asr_cer": None,
    }
    cost_u = int(gw_res.get("token_count", 20)) + extra_tokens
    meta = {"status": "ok", "cost_units": cost_u}
    return traj, meta


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", required=True)
    ap.add_argument("--n", type=int, default=2)
    ap.add_argument("--ids", required=True)
    args = ap.parse_args()

    runs_dir = Path(os.environ["RRSI_RUNS_DIR"])
    split_path = Path(os.environ["RRSI_SPLIT_PATH"])
    harness_dir = Path(os.environ["RRSI_HARNESS_DIR"])
    gw_port = int(os.environ.get("GATEWAY_PORT", "8997"))
    gw_base = f"http://127.0.0.1:{gw_port}"

    # Import candidate worktree's own `gemma4_omni_route2.harness`!
    sys.path.insert(0, str(harness_dir.parent.parent))
    import gemma4_omni_route2.harness as harness_mod

    split_data = json.loads(split_path.read_text(encoding="utf-8"))
    all_tasks = {t["id"]: t for t in split_data.get("evolve", []) + split_data.get("heldout", [])}
    req_ids = [x.strip() for x in args.ids.split(",") if x.strip()]

    for tid in req_ids:
        task = all_tasks[tid]
        for trial_i in range(args.n):
            tdir = runs_dir / "jobs" / args.job / tid / f"t{trial_i}"
            if (tdir / "traj.json").is_file() and (tdir / "meta.json").is_file():
                continue  # resume-safe!
            tdir.mkdir(parents=True, exist_ok=True)
            traj, meta = run_single_trial(harness_mod, gw_base, task, trial_i)
            (tdir / "traj.json").write_text(json.dumps(traj, ensure_ascii=False, indent=1), encoding="utf-8")
            (tdir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
