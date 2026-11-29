#!/usr/bin/env python3
"""Deterministic frozen multi-axis verifier for Gemma-4-E2B Route 2 RRSI trials."""

from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path
from typing import Any, Dict, List


def _norm_zh_en(s: str) -> str:
    return re.sub(r"[\s\W_]+", "", (s or "").lower())


def _cer(ref: str, hyp: str) -> float:
    r = _norm_zh_en(ref)
    h = _norm_zh_en(hyp)
    if not r:
        return 0.0 if not h else 1.0
    dp = list(range(len(h) + 1))
    for i, rc in enumerate(r, 1):
        prev = dp[0]
        dp[0] = i
        for j, hc in enumerate(h, 1):
            cur = dp[j]
            cost = 0 if rc == hc else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = cur
    return min(1.0, dp[-1] / float(len(r)))


def grade_trial(task: Dict[str, Any], traj: Dict[str, Any]) -> Dict[str, Any]:
    suite = task["suite"]
    reasons: List[str] = []
    axes: Dict[str, float] = {}
    fclass = "NONE"

    is_echo_guard = task.get("scenario") in ("speaker_echo_reverb_bleed", "impulse_tap_and_cough")
    echo_false_triggered = False

    if suite == "duplex":
        exp_barge = bool(task.get("expect_barge", False))
        got_barge = bool(traj.get("barge_triggered", False))
        n_sub = int(traj.get("n_submitted_utterances", 0))
        exp_sub = bool(task.get("expect_submit", False))

        if not exp_barge and not exp_sub:
            if got_barge or n_sub > 0:
                echo_false_triggered = True
                axes["duplex_gate"] = 0.0
                fclass = "DUPLEX_TURN_FAILURE"
                reasons.append(f"false trigger on echo/impulse (barge={got_barge}, n_submitted={n_sub})")
            else:
                axes["duplex_gate"] = 1.0
        else:
            s = 0.0
            if exp_barge:
                if got_barge:
                    lat = float(traj.get("barge_latency_ms") or 999.0)
                    s += 0.45 if lat <= 320.0 else 0.25
                    if lat > 320.0:
                        reasons.append(f"barge_latency_ms={lat} > 320ms")
                else:
                    fclass = "DUPLEX_TURN_FAILURE"
                    reasons.append("missed human barge-in")
            else:
                s += 0.35 if not got_barge else 0.0

            if exp_sub:
                if task.get("expect_single_turn") and n_sub != 1:
                    fclass = "DUPLEX_TURN_FAILURE"
                    reasons.append(f"expected single intact utterance across hesitation pause, got {n_sub} turns")
                elif n_sub >= 1 and float(traj.get("submitted_audio_sec") or 0.0) >= 0.45:
                    s += 0.30
                else:
                    fclass = "DUPLEX_TURN_FAILURE"
                    reasons.append(f"post-barge utterance missing or chopped (n_sub={n_sub}, sec={traj.get('submitted_audio_sec')})")

            # Downstream comprehension check on the captured utterance
            calls = traj.get("tool_calls") or []
            spoken = traj.get("clean_spoken") or ""
            if task.get("expected_tool"):
                matched = [c for c in calls if c.get("name") == task["expected_tool"]]
                if matched:
                    arg_ok = all(
                        v in json.dumps(matched[0].get("args") or {}, ensure_ascii=False)
                        for v in (task.get("expected_arg_substr") or {}).values()
                    )
                    s += 0.25 if arg_ok else 0.12
                    if not arg_ok:
                        reasons.append(f"tool args mismatch: {matched[0].get('args')}")
                else:
                    fclass = fclass if fclass != "NONE" else "TOOL_ROUTING_OR_SCHEMA_FAILURE"
                    reasons.append(f"expected tool {task['expected_tool']} after barge-in, got {calls}")
            elif task.get("must_contain_any"):
                hit = any(w in spoken for w in task["must_contain_any"])
                s += 0.35 if hit else 0.05
                if not hit:
                    fclass = fclass if fclass != "NONE" else "SPOKEN_IQ_OR_STYLE_FAILURE"
                    reasons.append(f"answer missed keywords {task['must_contain_any']}: {spoken[:80]!r}")
            else:
                s += 0.25 if len(spoken) >= 6 else 0.0
            axes["duplex_gate"] = round(min(1.0, s), 4)

        score = axes["duplex_gate"]

    elif suite == "iq":
        spoken = traj.get("clean_spoken") or ""
        calls = traj.get("tool_calls") or []
        s = 1.0
        if task.get("expected_tool"):
            matched = [c for c in calls if c.get("name") == task["expected_tool"]]
            if not matched:
                s = 0.0
                fclass = "SPOKEN_IQ_OR_STYLE_FAILURE"
                reasons.append(f"multi-turn memory failed to invoke {task['expected_tool']} (got {calls})")
            else:
                for k, v in (task.get("expected_arg_substr") or {}).items():
                    if v not in str((matched[0].get("args") or {}).get(k, "")):
                        s -= 0.5
                        fclass = "SPOKEN_IQ_OR_STYLE_FAILURE"
                        reasons.append(f"multi-turn pronoun resolution missed {k}={v!r}: {matched[0].get('args')}")
        else:
            if len(spoken) < int(task.get("min_chars", 8)):
                s -= 0.6
                fclass = "SPOKEN_IQ_OR_STYLE_FAILURE"
                reasons.append(f"spoken answer too short ({len(spoken)} chars)")
            if task.get("max_chars") and len(spoken) > int(task["max_chars"]):
                s -= 0.25
                fclass = "SPOKEN_IQ_OR_STYLE_FAILURE"
                reasons.append(f"spoken answer overly verbose ({len(spoken)} > {task['max_chars']} chars)")
            if task.get("must_contain_any") and not any(w in spoken for w in task["must_contain_any"]):
                s -= 0.55
                fclass = "SPOKEN_IQ_OR_STYLE_FAILURE"
                reasons.append(f"missing core concept {task['must_contain_any']} in {spoken!r}")
            for pat in task.get("forbid_patterns") or []:
                if re.search(pat, spoken):
                    s -= 0.30
                    fclass = "SPOKEN_IQ_OR_STYLE_FAILURE"
                    reasons.append(f"forbidden robotic/markdown pattern {pat!r} in {spoken!r}")
        axes["iq_quality"] = round(max(0.0, min(1.0, s)), 4)
        score = axes["iq_quality"]

    elif suite == "tool":
        calls = traj.get("tool_calls") or []
        ttfa = float(traj.get("ttfa_ms") or 999.0)
        if task.get("forbid_any_tool"):
            if calls:
                score = 0.0
                fclass = "TOOL_ROUTING_OR_SCHEMA_FAILURE"
                reasons.append(f"hallucinated tool call on chitchat: {calls}")
            else:
                score = 1.0 if len(traj.get("clean_spoken") or "") >= 6 else 0.5
            axes["tool_precision"] = score
        else:
            s = 0.0
            exp_t = task["expected_tool"]
            matched = [c for c in calls if c.get("name") == exp_t]
            if matched:
                s += 0.45
                arg_blob = json.dumps(matched[0].get("args") or {}, ensure_ascii=False)
                arg_ok = all(v in arg_blob for v in (task.get("expected_arg_substr") or {}).values())
                s += 0.20 if arg_ok else 0.0
                if not arg_ok:
                    fclass = "TOOL_ROUTING_OR_SCHEMA_FAILURE"
                    reasons.append(f"missing expected arg values {task.get('expected_arg_substr')} in {arg_blob}")
            else:
                fclass = "TOOL_ROUTING_OR_SCHEMA_FAILURE"
                reasons.append(f"expected tool {exp_t}, got {calls}")

            # Token-0 filler TTFA check (<260ms)
            if ttfa <= 260.0:
                s += 0.15
            else:
                reasons.append(f"tool turn TTFA {ttfa:.1f}ms > 260ms")

            # Post-tool spoken answer check
            post = traj.get("post_tool_spoken") or ""
            if task.get("post_tool_must_contain_any"):
                if any(w in post for w in task["post_tool_must_contain_any"]) and "<|" not in post:
                    s += 0.20
                else:
                    fclass = fclass if fclass != "NONE" else "TOOL_ROUTING_OR_SCHEMA_FAILURE"
                    reasons.append(f"post-tool spoken synthesis missed result in {post!r}")
            else:
                s += 0.20
            axes["tool_precision"] = round(min(1.0, s), 4)
            score = axes["tool_precision"]

    elif suite == "voice":
        ref_spoken = (traj.get("post_tool_spoken") or traj.get("clean_spoken") or "").strip()
        asr_txt = (traj.get("asr_transcript") or "").strip()
        has_nan = bool(traj.get("has_nan", False))
        s = 0.0
        if has_nan or float(traj.get("audio_duration_sec") or 0.0) < 0.35:
            fclass = "VOICE_CLARITY_OR_TRUNCATION"
            reasons.append(f"invalid audio (has_nan={has_nan}, dur={traj.get('audio_duration_sec')})")
        else:
            s += 0.35
            if task.get("must_contain_any"):
                if any(w in ref_spoken or w in asr_txt for w in task["must_contain_any"]):
                    s += 0.25
                else:
                    reasons.append(f"missed expected content {task['must_contain_any']}")
            else:
                s += 0.25

            if asr_txt and not asr_txt.startswith("[asr_err"):
                cer_v = _cer(ref_spoken, asr_txt)
                traj["asr_cer"] = round(cer_v, 4)
                max_c = float(task.get("max_cer", 0.30))
                if cer_v <= max_c:
                    s += 0.40 * (1.0 - 0.5 * (cer_v / max(max_c, 1e-3)))
                else:
                    fclass = "VOICE_CLARITY_OR_TRUNCATION"
                    reasons.append(f"Whisper ASR CER {cer_v:.3f} > {max_c} (ref={ref_spoken!r}, asr={asr_txt!r})")
            else:
                s += 0.30
        axes["voice_clarity"] = round(min(1.0, s), 4)
        score = axes["voice_clarity"]

    else:  # suite == "latency"
        ttfa = float(traj.get("ttfa_ms") or 999.0)
        und = float(traj.get("max_underrun_ms") or 0.0)
        dur = float(traj.get("audio_duration_sec") or 0.0)
        tgt_ttfa = float(task.get("target_ttfa_ms", 280.0))
        s = 0.0
        if dur >= 0.4:
            s += 0.20
        if ttfa <= tgt_ttfa:
            s += 0.40 * min(1.0, max(0.65, 1.0 - max(0.0, ttfa - 120.0) / 500.0))
        else:
            fclass = "LATENCY_OR_STREAMING_UNDERRUN"
            reasons.append(f"TTFA {ttfa:.1f}ms > target {tgt_ttfa:.1f}ms")
        if und <= 5.0:
            s += 0.40
        else:
            fclass = "LATENCY_OR_STREAMING_UNDERRUN"
            reasons.append(f"streaming playback underrun {und:.1f}ms > 5ms")
        axes["streaming_latency"] = round(min(1.0, s), 4)
        score = axes["streaming_latency"]

    has_audio = float(traj.get("audio_duration_sec") or 0.0) > 0.0
    return {
        "status": "ok",
        "score": round(float(score), 4),
        "passed": bool(score >= 0.80),
        "failure_class": fclass if score < 0.85 else "NONE",
        "axes": axes,
        "reasons": reasons,
        "is_echo_guard_trial": is_echo_guard,
        "echo_false_triggered": echo_false_triggered,
        "has_audio_stream": has_audio,
        "max_underrun_ms": float(traj.get("max_underrun_ms") or 0.0),
        "ttfa_ms": traj.get("ttfa_ms"),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", required=True)
    ap.add_argument("--ids", required=True)
    ap.add_argument("--n", type=int, default=2)
    args = ap.parse_args()

    runs_dir = Path(os.environ["RRSI_RUNS_DIR"])
    split_path = Path(os.environ["RRSI_SPLIT_PATH"])
    split_data = json.loads(split_path.read_text(encoding="utf-8"))
    all_tasks = {t["id"]: t for t in split_data.get("evolve", []) + split_data.get("heldout", [])}
    req_ids = [x.strip() for x in args.ids.split(",") if x.strip()]

    for tid in req_ids:
        task = all_tasks[tid]
        for trial_i in range(args.n):
            tdir = runs_dir / "jobs" / args.job / tid / f"t{trial_i}"
            tf = tdir / "traj.json"
            if not tf.is_file():
                continue
            traj = json.loads(tf.read_text(encoding="utf-8"))
            verdict = grade_trial(task, traj)
            # Persist updated `asr_cer` back into traj.json for digester visibility
            tf.write_text(json.dumps(traj, ensure_ascii=False, indent=1), encoding="utf-8")
            (tdir / "verdict.json").write_text(
                json.dumps(verdict, ensure_ascii=False, indent=1), encoding="utf-8"
            )


if __name__ == "__main__":
    main()
