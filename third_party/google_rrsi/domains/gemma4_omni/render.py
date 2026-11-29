"""Trajectory loader and human/LLM-readable renderer for Gemma-4-E2B Omni-Voice RRSI trials."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional


def load_trial(job_dir: Path, task: Dict[str, Any], trial: int) -> Optional[Dict[str, Any]]:
    tdir = Path(job_dir) / str(task["id"]) / f"t{trial}"
    if not (tdir / "traj.json").is_file() or not (tdir / "verdict.json").is_file():
        return None
    try:
        traj = json.loads((tdir / "traj.json").read_text(encoding="utf-8"))
        verdict = json.loads((tdir / "verdict.json").read_text(encoding="utf-8"))
        meta = (
            json.loads((tdir / "meta.json").read_text(encoding="utf-8"))
            if (tdir / "meta.json").is_file()
            else {}
        )
    except Exception:
        return None
    return {"task": task, "trial": trial, "traj": traj, "verdict": verdict, "meta": meta}


def render_full(rec: Dict[str, Any], detail: bool = False) -> str:
    task = rec.get("task") or {}
    traj = rec.get("traj") or {}
    verdict = rec.get("verdict") or {}
    meta = rec.get("meta") or {}

    lines = [
        f"=== TASK {task.get('id')} (suite={task.get('suite')}, trial={rec.get('trial')}) ===",
        f"SCENARIO: {json.dumps(task, ensure_ascii=False)}",
        f"HARNESS CONFIG SNAPSHOT: {json.dumps(traj.get('config_snapshot') or {}, ensure_ascii=False)}",
        "",
        "=== DUPLEX TIMELINE ===",
    ]
    d_events = traj.get("duplex_events") or []
    cap_ev = 80 if detail else 30
    for idx, ev in enumerate(d_events[:cap_ev]):
        lines.append(f"[step {idx}] {json.dumps(ev, ensure_ascii=False)}")
    if len(d_events) > cap_ev:
        lines.append(f"... ({len(d_events) - cap_ev} additional duplex frame events omitted)")

    lines += [
        "",
        "=== GEMMA-4 THINKER & TOOL TRACE ===",
        f"[step 100] system_prompt_head: {str(traj.get('system_prompt', ''))[:400]}",
        f"[step 101] raw_model_output: {traj.get('raw_output', '')}",
        f"[step 102] parsed_tool_calls: {json.dumps(traj.get('tool_calls') or [], ensure_ascii=False)}",
        f"[step 103] clean_spoken_text: {traj.get('clean_spoken', '')}",
        f"[step 104] post_tool_spoken_text: {traj.get('post_tool_spoken', '')}",
        "",
        "=== STAGE-2/3 STREAMING AUDIO & ASR TRACE ===",
        f"[step 200] ttfa_ms={traj.get('ttfa_ms')} | total_audio_sec={traj.get('audio_duration_sec')} "
        f"| n_chunks={traj.get('n_audio_chunks')} | max_underrun_ms={traj.get('max_underrun_ms')}",
        f"[step 201] chunk_schedule_ms={json.dumps(traj.get('chunk_trace') or [], ensure_ascii=False)[:800]}",
        f"[step 202] asr_transcript={traj.get('asr_transcript', '')!r} | asr_cer={traj.get('asr_cer')}",
        "",
        "=== VERIFIER DETAILS ===",
        f"FAILURE CLASS: {verdict.get('failure_class', 'NONE')}",
        f"COMBINED SCORE: {verdict.get('score', 0.0):.4f} | PASSED: {verdict.get('passed')}",
        f"AXES: {json.dumps(verdict.get('axes') or {}, ensure_ascii=False)}",
        f"REASONS: {json.dumps(verdict.get('reasons') or [], ensure_ascii=False)}",
        f"META: {json.dumps(meta, ensure_ascii=False)}",
    ]
    return "\n".join(lines)
