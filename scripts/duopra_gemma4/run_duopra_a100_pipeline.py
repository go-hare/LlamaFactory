#!/usr/bin/env python3
"""Master Stage 1 -> 2 -> 3 -> 4 OOD Eval Orchestrator for Duopra-on-Gemma-4-E2B (A100 40GB & 80GB).

Auto-detects GPU VRAM (`40GB` vs `80GB`) and runs each stage in a clean isolated subprocess so
VRAM is 100% freed between stages, with optional Google Drive backup after every milestone:
  - Stage 1: Full-Duplex Protocol SFT (`1.48s` lookback + KL anchor + row-masked `embed_tokens[6:14]`)
  - Stage 2: Interactive 1.0s-Clock Dr. GRPO (`G=8`, unbiased `r - mean(r)`, OOD valid selection)
  - Stage 3: Exact Duopra Cosine Projector-Only Repair (`< 5 min`, freezes Thinker & 24L Talker)
  - Stage 4A: Blind OOD Evaluation on 8 strictly unseen `test_ood.jsonl` tools + `valid_id.jsonl`!
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

import torch

SCRIPTS_DIR = Path(__file__).resolve().parent


def _run(cmd: list[str], title: str) -> None:
    print(f"\n{'=' * 78}\n🚀 {title}\n$ {' '.join(cmd)}\n{'=' * 78}", flush=True)
    t0 = time.time()
    subprocess.run(cmd, check=True)
    print(f"✅ Finished {title} in {(time.time() - t0)/60:.1f} min", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", required=True, help="Stage-0C final dir (train.jsonl, valid_id.jsonl, valid_ood.jsonl, test_ood.jsonl, sandbox_rl.jsonl, projector_calib.jsonl)")
    ap.add_argument("--duopra-registry", required=True, help="Path to duopra/backend/tools/registry.json")
    ap.add_argument("--base-model", default="google/gemma-4-E2B-it")
    ap.add_argument("--talker-ckpt", default="", help="Optional existing Talker checkpoint to repair in Stage 3")
    ap.add_argument("--work-dir", default="saves/duopra_gemma4_run")
    ap.add_argument("--drive-backup-dir", default="", help="Optional Google Drive dir for automatic checkpoint backups")
    # Stage 1 knobs
    ap.add_argument("--s1-epochs", type=float, default=2.0)
    ap.add_argument("--s1-max-steps", type=int, default=0)
    # Stage 2 knobs
    ap.add_argument("--s2-steps", type=int, default=400)
    ap.add_argument("--s2-group-size", type=int, default=8)
    # Stage 3 knobs
    ap.add_argument("--s3-steps", type=int, default=450)
    # Control flags
    ap.add_argument("--skip-stage1", action="store_true")
    ap.add_argument("--skip-stage2", action="store_true")
    ap.add_argument("--skip-stage3", action="store_true")
    ap.add_argument("--skip-eval", action="store_true")
    args = ap.parse_args()

    vram_gb = (torch.cuda.get_device_properties(0).total_memory / (1024**3)) if torch.cuda.is_available() else 0.0
    is_40g = (0.0 < vram_gb < 60.0)
    is_turbo = (vram_gb >= 75.0)  # RTX PRO 6000 96GB Blackwell / A100-80GB / H100-80GB
    profile = "TURBO-96G/80G" if is_turbo else ("A100-40GB" if is_40g else "STANDARD")
    print(f"🖥️  Detected GPU VRAM: {vram_gb:.1f} GiB -> profile={profile}", flush=True)

    work = Path(args.work_dir).resolve()
    s1_dir = work / "stage1_sft"
    s2_dir = work / "stage2_dr_grpo"
    s3_dir = work / "stage3_talker"
    eval_dir = work / "eval_reports"
    py = sys.executable

    drv = Path(args.drive_backup_dir).resolve() if args.drive_backup_dir else None

    if not args.skip_stage1:
        cmd1 = [
            py, str(SCRIPTS_DIR / "train_stage1_protocol_sft.py"),
            "--data-dir", str(Path(args.data_dir).resolve()),
            "--base-model", args.base_model,
            "--out-dir", str(s1_dir),
            "--epochs", str(args.s1_epochs),
            "--max-steps", str(args.s1_max_steps),
            "--batch-size", "4" if is_turbo else "1",
            "--grad-accum", "4" if is_turbo else ("16" if is_40g else "8"),
            "--num-workers", "4" if is_turbo else "2",
            "--max-seq-len", "2304" if not is_40g else "2048",
            "--optim", "adamw_8bit" if is_40g else "adamw",
        ]
        if is_turbo:
            cmd1.append("--no-grad-ckpt")
        if drv:
            cmd1 += ["--drive-backup-dir", str(drv / "stage1_sft")]
        _run(cmd1, f"Stage 1: Full-Duplex Protocol SFT ({profile}, 1.48s Lookback + KL Anchor)")

    if not args.skip_stage2:
        cmd2 = [
            py, str(SCRIPTS_DIR / "train_stage2_dr_grpo.py"),
            "--data-dir", str(Path(args.data_dir).resolve()),
            "--duopra-registry", str(Path(args.duopra_registry).resolve()),
            "--stage1-model", str(s1_dir / "merged"),
            "--out-dir", str(s2_dir),
            "--steps", str(args.s2_steps),
            "--group-size", str(args.s2_group_size),
            "--rollout-batch", "8" if is_turbo else "4",
            "--optim", "adamw_8bit" if is_40g else "adamw",
        ]
        if is_turbo:
            cmd2.append("--no-grad-ckpt")
        if drv:
            cmd2 += ["--drive-backup-dir", str(drv / "stage2_dr_grpo")]
        _run(cmd2, f"Stage 2: Batched Interactive Dr. GRPO ({profile}, OOD Valid Selection)")

    rl_thinker = s2_dir / "merged_rl" if (s2_dir / "merged_rl").is_dir() else (s1_dir / "merged")

    if not args.skip_stage3:
        cmd3 = [
            py, str(SCRIPTS_DIR / "train_stage3_projector_repair.py"),
            "--data-dir", str(Path(args.data_dir).resolve()),
            "--base-model", args.base_model,
            "--rl-model", str(rl_thinker),
            "--out-dir", str(s3_dir),
            "--steps", str(args.s3_steps),
        ]
        if args.talker_ckpt:
            cmd3 += ["--talker-ckpt", args.talker_ckpt]
        if drv:
            cmd3 += ["--drive-backup-dir", str(drv / "stage3_talker")]
        _run(cmd3, "Stage 3: Exact Duopra Cosine Projector-Only Speech Repair (<5 min)")

    if not args.skip_eval:
        # Compare Stage-1 SFT vs Stage-2 Dr. GRPO on strictly unseen `test_ood` (8 tools) & `valid_id`!
        for label, mpath in [("stage1_sft", s1_dir / "merged"), ("stage2_dr_grpo", s2_dir / "merged_rl")]:
            if not mpath.is_dir():
                continue
            out_j = eval_dir / f"eval_{label}.json"
            cmd_e = [
                py, str(SCRIPTS_DIR / "eval_duopra_ood.py"),
                "--model-path", str(mpath),
                "--data-dir", str(Path(args.data_dir).resolve()),
                "--duopra-registry", str(Path(args.duopra_registry).resolve()),
                "--splits", "test_ood,valid_id",
                "--out-json", str(out_j),
            ]
            _run(cmd_e, f"Stage 4A: Blind OOD Evaluation ({label})")

    print(
        f"\n🎉 Full Duopra-on-Gemma-4-E2B Pipeline Complete!\n"
        f"   RL Thinker:       {rl_thinker}\n"
        f"   Repaired Talker:  {s3_dir}\n"
        f"   OOD Eval Reports: {eval_dir}\n"
        f"   Launch Live 1.0s Server:\n"
        f"     python3 scripts/duopra_gemma4/live_duopra_gemma4_server.py "
        f"--thinker-path {rl_thinker} --talker-ckpt {s3_dir} --duopra-registry {args.duopra_registry}",
        flush=True,
    )


if __name__ == "__main__":
    main()
