#!/usr/bin/env python3
"""Master Stage-0 v2 Orchestrator: Duopra-on-Gemma-4-E2B Dataset Factory (Continuous Timeline + 11 Rules).

Executes the 3 cleanly isolated, checkpointed, VRAM-safe sub-stages in order:
  - Stage 0A (`generate_tool_scripts.py`):
      Local open-source LLM (`Qwen/Qwen2.5-32B-Instruct` or `Qwen/Qwen3-32B` via `vLLM`) generates
      de-templated 10-archetype full-duplex tool-agency scripts across ALL 68 Duopra tools with
      strict OOD isolation (`52 train+rt` | `8 valid` | `8 test`), optional `--on-policy-rewrite`,
      and 5-rule real-time validation.
  - Stage 0B (`ingest_real_duplex.py`):
      Ingests cleaned complete-turn `qualialabsAI/SmoothConv`, `JerryAGENDD/chinese_speech_cosy_audio`
      (100% `self_distill` default via untouched `google/gemma-4-E2B-it`), `KE-Team/SemanticVAD-Dataset`,
      and 2-to-3-turn daily spoken Chinese chats (`--daily-chat-count`, default 2,400).
  - Stage 0C (`materialize_dataset.py`):
      Compiles every session onto `compile_continuous_session(...)` with sub-second turn-taking,
      mid-second barge-in overlap, RIR room physics, zero mock-sine fallback, balanced tool retention
      (`--target-tool-ratio 0.32`), ~8% `idle_and_noise_immunity` negative sessions, balanced
      `sandbox_rl.jsonl`, and 11-rule deterministic validation.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent


def _run(cmd: list[str], title: str) -> None:
    print(f"\n{'=' * 78}\n🚀 {title}\n$ {' '.join(cmd)}\n{'=' * 78}", flush=True)
    t0 = time.time()
    subprocess.run(cmd, check=True)
    print(f"✅ Finished {title} in {time.time() - t0:.1f}s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--duopra-registry", default=None, help="Path to duopra/backend/tools/registry.json")
    ap.add_argument("--out-dir", default="data/duopra_gemma4")
    # Stage 0A (LLM tool script factory)
    ap.add_argument("--llm-backend", choices=["vllm", "openai", "mock"], default="vllm")
    ap.add_argument("--teacher-model", default="Qwen/Qwen2.5-32B-Instruct")
    ap.add_argument("--api-base", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--train-tool-count", type=int, default=3800)
    ap.add_argument("--valid-ood-count", type=int, default=320)
    ap.add_argument("--test-ood-count", type=int, default=320)
    ap.add_argument("--llm-batch-size", type=int, default=64)
    ap.add_argument("--on-policy-rewrite", action="store_true")
    # Stage 0B (Real HF duplex, spoken QA & multi-turn daily chat)
    ap.add_argument("--smoothconv-files", type=int, default=80)
    ap.add_argument("--smoothconv-sessions", type=int, default=1200)
    ap.add_argument("--cosy-qa-count", type=int, default=3200)
    ap.add_argument("--daily-chat-count", type=int, default=2400)
    ap.add_argument("--answer-mode", choices=["hybrid", "self_distill", "dataset", "mock"], default="self_distill")
    ap.add_argument("--base-model", default="google/gemma-4-E2B-it")
    # Stage 0C (Audio rendering, continuous timeline compilation & 11-rule audit)
    ap.add_argument("--tts-backend", choices=["auto", "f5tts", "edge", "mock"], default="auto")
    ap.add_argument("--tts-concurrency", type=int, default=16)
    ap.add_argument("--f5-nfe-step", type=int, default=16)
    ap.add_argument("--target-tool-ratio", type=float, default=0.32)
    ap.add_argument("--idle-immunity-ratio", type=float, default=0.08)
    ap.add_argument("--max-smoothconv-ratio", type=float, default=0.15)
    # Control flags
    ap.add_argument("--skip-0a", action="store_true")
    ap.add_argument("--skip-0b", action="store_true")
    ap.add_argument("--skip-0c", action="store_true")
    ap.add_argument("--offline-mock", action="store_true", help="Instant end-to-end local CI test across all 68 tools")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    out_dir = Path(args.out_dir).resolve()
    s0a_dir = out_dir / "scripts_0a"
    r0b_dir = out_dir / "real_0b"
    final_dir = out_dir / "final"
    py = sys.executable

    reg_args = ["--duopra-registry", str(Path(args.duopra_registry).resolve())] if args.duopra_registry else []

    if args.offline_mock:
        args.llm_backend = "mock"
        args.answer_mode = "mock"
        args.tts_backend = "mock"

    if not args.skip_0a:
        cmd_0a = [
            py, str(SCRIPTS_DIR / "generate_tool_scripts.py"),
            *reg_args,
            "--out-dir", str(s0a_dir),
            "--backend", args.llm_backend,
            "--model", args.teacher_model,
            "--api-base", args.api_base,
            "--batch-size", str(args.llm_batch_size),
            "--train-count", str(args.train_tool_count),
            "--valid-ood-count", str(args.valid_ood_count),
            "--test-ood-count", str(args.test_ood_count),
            "--rewrite-model", args.base_model,
            "--seed", str(args.seed),
        ]
        if args.on_policy_rewrite and not args.offline_mock:
            cmd_0a.append("--on-policy-rewrite")
        _run(cmd_0a, "Stage 0A: Local Open-Source LLM 68-Tool Agency Script Factory")

    if not args.skip_0b:
        cmd_0b = [
            py, str(SCRIPTS_DIR / "ingest_real_duplex.py"),
            *reg_args,
            "--out-dir", str(r0b_dir),
            "--smoothconv-files", str(args.smoothconv_files),
            "--smoothconv-sessions", str(args.smoothconv_sessions),
            "--cosy-qa-count", str(args.cosy_qa_count),
            "--daily-chat-count", str(args.daily_chat_count),
            "--answer-mode", args.answer_mode,
            "--base-model", args.base_model,
            "--teacher-model", args.teacher_model,
            "--seed", str(args.seed),
        ]
        if args.offline_mock:
            cmd_0b.append("--offline-mock")
        _run(cmd_0b, "Stage 0B: Real HF Chinese Full-Duplex + CosyQA + Multi-Turn Daily Chat")

    if not args.skip_0c:
        cmd_0c = [
            py, str(SCRIPTS_DIR / "materialize_dataset.py"),
            *reg_args,
            "--scripts-0a-dir", str(s0a_dir),
            "--real-0b-dir", str(r0b_dir),
            "--out-dir", str(final_dir),
            "--tts-backend", args.tts_backend,
            "--tts-concurrency", str(args.tts_concurrency),
            "--f5-nfe-step", str(args.f5_nfe_step),
            "--target-tool-ratio", str(args.target_tool_ratio),
            "--idle-immunity-ratio", str(args.idle_immunity_ratio),
            "--max-smoothconv-ratio", str(args.max_smoothconv_ratio),
            "--seed", str(args.seed),
        ]
        _run(cmd_0c, "Stage 0C: Continuous-Millisecond Timeline Packager + 11-Rule Audit")

    print(f"\n🎉 Full Duopra-on-Gemma-4 v2 Dataset Suite Ready at: {final_dir}", flush=True)


if __name__ == "__main__":
    main()
