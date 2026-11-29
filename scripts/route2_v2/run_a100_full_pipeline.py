#!/usr/bin/env python3
"""
Master A100 / H100 Orchestrator for Gemma-4-E2B Route 2 V2 Full-Scale Training + Weight-Level RSI:
  1. `data`    : Build 12,000+ intact-audio anti-forgetting full-duplex + expressive Stage-2 datasets
  2. `stage1`  : Train Stage-1 Gemma-4-E2B full-duplex Thinker with KL Anchor Loss + merge BF16
  3. `stage2`  : Train Stage-2 2-Phase Expressive Talker (Bridge Warmup -> Top-4L Polish)
  4. `rsi_dpo` : Run Iterative Online Self-Play Weight-Level RSI (Regularized DPO + OOD Gate)
  5. `push_hf` : Optional automatic backup of final checkpoints to HuggingFace Hub
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent.parent


def _run(cmd: list[str]) -> None:
    print(f"\n{'=' * 74}\n🚀 RUN: {' '.join(cmd)}\n{'=' * 74}", flush=True)
    t0 = time.time()
    r = subprocess.run(cmd, cwd=str(REPO_ROOT))
    if r.returncode != 0:
        raise SystemExit(f"❌ Stage failed (rc={r.returncode}): {' '.join(cmd)}")
    print(f"✅ Finished in {(time.time() - t0) / 60.0:.1f} min.", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stages", default="data,stage1,rsi_dpo,stage2", help="Comma-separated stages to run")
    ap.add_argument("--base-model", default="google/gemma-4-E2B-it")
    ap.add_argument("--data-dir", default="data/gemma4_route2_v2")
    ap.add_argument("--save-root", default="saves/gemma4_route2_v2")
    ap.add_argument("--total-samples", type=int, default=12000)
    ap.add_argument("--stage2-samples", type=int, default=8000)
    ap.add_argument("--stage1-mode", choices=["lora", "full"], default="lora")
    ap.add_argument("--stage1-epochs", type=int, default=3)
    ap.add_argument("--rsi-iters", type=int, default=3)
    ap.add_argument("--rsi-prompts-per-iter", type=int, default=400)
    ap.add_argument("--hf-repo-prefix", default="", help="e.g. kongDeQiang/gemma4-e2b-route2-v2")
    args = ap.parse_args()

    stages = [s.strip().lower() for s in args.stages.split(",") if s.strip()]
    save_root = Path(args.save_root).resolve()
    s1_out = save_root / "stage1"
    s2_out = save_root / "stage2_talker"
    s3_out = save_root / "stage3_rsi_dpo"

    if "data" in stages:
        _run([
            sys.executable, "-u", str(HERE / "build_v2_datasets.py"),
            "--base-model", args.base_model,
            "--out-dir", args.data_dir,
            "--total-samples", str(args.total_samples),
            "--stage2-samples", str(args.stage2_samples),
        ])

    if "stage1" in stages:
        _run([
            sys.executable, "-u", str(HERE / "train_stage1_duplex_a100.py"),
            "--base-model", args.base_model,
            "--data-dir", args.data_dir,
            "--output-dir", str(s1_out),
            "--mode", args.stage1_mode,
            "--epochs", str(args.stage1_epochs),
        ])

    if "rsi_dpo" in stages:
        _run([
            sys.executable, "-u", str(HERE / "train_stage3_weight_rsi_dpo.py"),
            "--stage1-merged", str(s1_out / "merged"),
            "--data-dir", args.data_dir,
            "--output-dir", str(s3_out),
            "--iterations", str(args.rsi_iters),
            "--prompts-per-iter", str(args.rsi_prompts_per_iter),
        ])

    if "stage2" in stages:
        # Prefer RSI-improved Thinker hidden states if rsi_dpo already ran!
        thinker_src = (s3_out / "merged") if (s3_out / "merged").is_dir() else (s1_out / "merged")
        _run([
            sys.executable, "-u", str(HERE / "train_stage2_expressive_talker_a100.py"),
            "--thinker-path", str(thinker_src),
            "--data-dir", args.data_dir,
            "--output-dir", str(s2_out),
        ])

    if "push_hf" in stages and args.hf_repo_prefix:
        from huggingface_hub import HfApi

        api = HfApi()
        final_thinker = (s3_out / "merged") if (s3_out / "merged").is_dir() else (s1_out / "merged")
        if final_thinker.is_dir():
            repo_t = f"{args.hf_repo_prefix}-thinker"
            api.create_repo(repo_t, exist_ok=True)
            api.upload_folder(folder_path=str(final_thinker), repo_id=repo_t)
            print(f"☁️ Uploaded V2 Thinker -> https://huggingface.co/{repo_t}")
        if s2_out.is_dir():
            repo_s2 = f"{args.hf_repo_prefix}-talker"
            api.create_repo(repo_s2, exist_ok=True)
            api.upload_folder(folder_path=str(s2_out), repo_id=repo_s2)
            print(f"☁️ Uploaded V2 Talker -> https://huggingface.co/{repo_s2}")


if __name__ == "__main__":
    main()
