#!/usr/bin/env python3
"""Master Stage 0.5 -> 1 -> Real-Mic Gate -> 2 -> 3 -> 4 OOD Eval Orchestrator for Duopra-on-Gemma-4-E2B.

Auto-detects GPU VRAM (`40GB` vs `80GB/96GB`) and runs each stage in a clean isolated subprocess so
VRAM is 100% freed between stages, with optional Google Drive backup and hard Real-Mic Gate:
  - Stage 0.5 (optional): `Gemma-4-Duplex-Base` conversational full-duplex SFT (`--preset duplex_base`)
  - Stage 1: Full-Duplex Protocol SFT (`1.48s` lookback + public-spoken KL anchor + frozen ref `embed_tokens[6:14]`)
  - Real-Mic Gate (optional): 20-clip Zero-VAD `eval_real_mic_gate.py --strict-exit` blocking Stage 2 RL on failure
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
from typing import List, Optional

import torch

SCRIPTS_DIR = Path(__file__).resolve().parent


def _run(cmd: list[str], title: str) -> None:
    print(f"\n{'=' * 78}\n🚀 {title}\n$ {' '.join(cmd)}\n{'=' * 78}", flush=True)
    t0 = time.time()
    subprocess.run(cmd, check=True)
    print(f"✅ Finished {title} in {(time.time() - t0)/60:.1f} min", flush=True)


def parse_pipeline_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", required=True, help="Stage-0C final dir (train.jsonl, valid_id.jsonl, valid_ood.jsonl, test_ood.jsonl, sandbox_rl.jsonl, projector_calib.jsonl)")
    ap.add_argument("--duplex-base-data-dir", default="", help="Optional Stage-0.5 conversational duplex dir; trains Gemma-4-Duplex-Base first and feeds merged/ into Stage 1")
    ap.add_argument("--real-mic-wav-dir", default="", help="Optional 20-clip real-mic WAV dir; runs hard eval_real_mic_gate.py before Stage 2 RL")
    ap.add_argument("--duopra-registry", required=True, help="Path to duopra/backend/tools/registry.json")
    ap.add_argument("--base-model", default="google/gemma-4-E2B-it")
    ap.add_argument("--talker-ckpt", default="", help="Optional existing Talker checkpoint to repair in Stage 3")
    ap.add_argument("--work-dir", default="saves/duopra_gemma4_run")
    ap.add_argument("--drive-backup-dir", default="", help="Optional Google Drive dir for automatic checkpoint backups")
    # Stage 1 knobs
    ap.add_argument("--s1-preset", choices=["custom", "duplex_base", "pilot_tool", "full_tool"], default="custom")
    ap.add_argument("--s1-epochs", type=float, default=None)
    ap.add_argument("--s1-max-steps", type=int, default=None)
    ap.add_argument("--s1-lr", type=float, default=None)
    ap.add_argument("--s1-lora-r", type=int, default=None)
    ap.add_argument("--s1-kl-beta", type=float, default=None)
    # Stage 2 knobs
    ap.add_argument("--s2-steps", type=int, default=400)
    ap.add_argument("--s2-group-size", type=int, default=8)
    # Stage 3 knobs
    ap.add_argument("--s3-steps", type=int, default=450)
    # Control flags
    ap.add_argument("--skip-stage05", action="store_true")
    ap.add_argument("--skip-stage1", action="store_true")
    ap.add_argument("--skip-stage2", action="store_true")
    ap.add_argument("--skip-stage3", action="store_true")
    ap.add_argument("--skip-eval", action="store_true")
    return ap.parse_args(argv)


def main() -> None:
    args = parse_pipeline_args()

    vram_gb = (torch.cuda.get_device_properties(0).total_memory / (1024**3)) if torch.cuda.is_available() else 0.0
    is_40g = (0.0 < vram_gb < 60.0)
    is_turbo = (vram_gb >= 75.0)  # RTX PRO 6000 96GB Blackwell / A100-80GB / H100-80GB
    profile = "TURBO-96G/80G" if is_turbo else ("A100-40GB" if is_40g else "STANDARD")
    print(f"🖥️  Detected GPU VRAM: {vram_gb:.1f} GiB -> profile={profile}", flush=True)

    work = Path(args.work_dir).resolve()
    s05_dir = work / "stage05_duplex_base"
    s1_dir = work / "stage1_sft"
    s2_dir = work / "stage2_dr_grpo"
    s3_dir = work / "stage3_talker"
    eval_dir = work / "eval_reports"
    eval_dir.mkdir(parents=True, exist_ok=True)
    py = sys.executable

    drv = Path(args.drive_backup_dir).resolve() if args.drive_backup_dir else None
    reg_resolved = str(Path(args.duopra_registry).resolve())
    mic_dir_resolved = str(Path(args.real_mic_wav_dir).resolve()) if args.real_mic_wav_dir else ""

    s1_base_model = args.base_model
    if args.duplex_base_data_dir:
        d05_root = str(Path(args.duplex_base_data_dir).resolve())
        if not args.skip_stage05:
            cmd05 = [
                py, str(SCRIPTS_DIR / "train_stage1_protocol_sft.py"),
                "--preset", "duplex_base",
                "--data-dir", d05_root,
                "--base-model", args.base_model,
                "--out-dir", str(s05_dir),
                "--batch-size", "2" if is_turbo else "1",
                "--grad-accum", "8" if is_turbo else ("16" if is_40g else "8"),
                "--num-workers", "4" if is_turbo else "2",
                "--max-seq-len", "2304" if not is_40g else "2048",
                "--optim", "adamw_8bit" if is_40g else "adamw",
            ]
            if is_turbo:
                cmd05.append("--no-grad-ckpt")
            if drv:
                cmd05 += ["--drive-backup-dir", str(drv / "stage05_duplex_base")]
            _run(cmd05, f"Stage 0.5: Gemma-4-Duplex-Base SFT ({profile}, --preset duplex_base)")

            if mic_dir_resolved:
                cmd_g05 = [
                    py, str(SCRIPTS_DIR / "eval_real_mic_gate.py"),
                    "--run-gate",
                    "--strict-exit",
                    "--mode", "duplex_base",
                    "--wav-dir", mic_dir_resolved,
                    "--thinker-path", str(s05_dir / "merged"),
                    "--duopra-registry", reg_resolved,
                    "--out-json", str(eval_dir / "real_mic_gate_stage05.json"),
                ]
                _run(cmd_g05, "Stage 0.5 Gate: 20-Clip Real-Mic Zero-VAD Audit (duplex_base)")
        s1_base_model = str(s05_dir / "merged")

    if not args.skip_stage1:
        cmd1 = [
            py, str(SCRIPTS_DIR / "train_stage1_protocol_sft.py"),
            "--preset", args.s1_preset,
            "--data-dir", str(Path(args.data_dir).resolve()),
            "--base-model", s1_base_model,
            "--out-dir", str(s1_dir),
            "--batch-size", "2" if is_turbo else "1",
            "--grad-accum", "8" if is_turbo else ("16" if is_40g else "8"),
            "--num-workers", "4" if is_turbo else "2",
            "--max-seq-len", "2304" if not is_40g else "2048",
            "--optim", "adamw_8bit" if is_40g else "adamw",
        ]
        if args.s1_epochs is not None:
            cmd1 += ["--epochs", str(args.s1_epochs)]
        if args.s1_max_steps is not None:
            cmd1 += ["--max-steps", str(args.s1_max_steps)]
        if args.s1_lr is not None:
            cmd1 += ["--lr", str(args.s1_lr)]
        if args.s1_lora_r is not None:
            cmd1 += ["--lora-r", str(args.s1_lora_r), "--lora-alpha", str(args.s1_lora_r * 2)]
        if args.s1_kl_beta is not None:
            cmd1 += ["--kl-beta", str(args.s1_kl_beta)]
        if is_turbo:
            cmd1.append("--no-grad-ckpt")
        if drv:
            cmd1 += ["--drive-backup-dir", str(drv / "stage1_sft")]
        _run(cmd1, f"Stage 1: Full-Duplex Protocol SFT ({profile}, preset={args.s1_preset})")

    if mic_dir_resolved and (not args.skip_stage1 or not args.skip_stage2):
        cmd_g1 = [
            py, str(SCRIPTS_DIR / "eval_real_mic_gate.py"),
            "--run-gate",
            "--strict-exit",
            "--mode", "duopra",
            "--wav-dir", mic_dir_resolved,
            "--thinker-path", str(s1_dir / "merged"),
            "--duopra-registry", reg_resolved,
            "--out-json", str(eval_dir / "real_mic_gate_stage1.json"),
        ]
        _run(cmd_g1, "Stage 1 Hard Gate: 20-Clip Real-Mic Zero-VAD Audit (blocks Stage 2 on failure)")

    if not args.skip_stage2:
        cmd2 = [
            py, str(SCRIPTS_DIR / "train_stage2_dr_grpo.py"),
            "--data-dir", str(Path(args.data_dir).resolve()),
            "--duopra-registry", reg_resolved,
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
                "--duopra-registry", reg_resolved,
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
