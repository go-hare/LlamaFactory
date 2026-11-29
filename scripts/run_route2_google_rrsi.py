#!/usr/bin/env python3
"""One-click launcher for Google Research's official `rrsi` on Gemma-4-E2B Route 2 (II-A).

Runs:
  1. Optional neural duplex head pre-check (`duplex_neural_head.npz`)
  2. `rrsi.py --domain gemma4_omni smoke`     (compile + constructor + 4-suite liveness)
  3. `rrsi.py --domain gemma4_omni baseline`  (measure H_0 across all 20 evolve tasks + calibrate noise band delta)
  4. `rrsi.py --domain gemma4_omni run`       (Algorithm 1 + Algorithm 2 regularized evolution in git worktrees)
  5. `rrsi.py --domain gemma4_omni heldout`   (unseen 8-task OOD generalization check!)
  6. `--apply-winner` copies the winning `evolve/gemma4_omni` harness straight into `src/gemma4_omni_route2/harness/`!
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
RRSI_ENTRY = REPO_ROOT / "third_party" / "google_rrsi" / "rrsi.py"
DEFAULT_RUNS = REPO_ROOT / "runs_rrsi"


def _run(cmd: list[str], env: dict) -> None:
    print(f"\n🚀 Executing: {' '.join(cmd)}", flush=True)
    r = subprocess.run(cmd, cwd=str(REPO_ROOT), env=env)
    if r.returncode != 0:
        raise SystemExit(f"Command failed with exit code {r.returncode}: {' '.join(cmd)}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rounds", type=int, default=4, help="Number of RRSI evolution rounds T")
    ap.add_argument("--trials", type=int, default=2, help="Trials per task k")
    ap.add_argument("--variants", type=int, default=2, help="Candidate variants per round m")
    ap.add_argument("--runs-dir", default=str(DEFAULT_RUNS))
    ap.add_argument("--mock", action="store_true", help="Use fast deterministic CPU mock gateway (for CI/smoke)")
    ap.add_argument("--smoke-only", action="store_true", help="Run only `smoke` check and exit")
    ap.add_argument("--baseline-only", action="store_true", help="Run `smoke` + `baseline` + `heldout` without LLM propose rounds")
    ap.add_argument("--apply-winner", action="store_true", help="Apply winning `evolve/gemma4_omni` harness to working tree")
    args = ap.parse_args()

    env = dict(os.environ)
    if args.mock:
        env["RRSI_MOCK_GATEWAY"] = "1"

    runs_dir = Path(args.runs_dir).resolve()
    base_cmd = [
        sys.executable,
        str(RRSI_ENTRY),
        "--domain",
        "gemma4_omni",
        "--runs",
        str(runs_dir),
        "--T",
        str(args.rounds),
        "--k",
        str(args.trials),
        "--m",
        str(args.variants),
    ]

    # Ensure neural duplex head exists
    npz_path = REPO_ROOT / "src" / "gemma4_omni_route2" / "assets" / "duplex_neural_head.npz"
    if not npz_path.is_file():
        _run([sys.executable, str(REPO_ROOT / "scripts" / "train_route2_duplex_head.py")], env)

    # 1. Smoke check
    _run(base_cmd + ["smoke"], env)
    if args.smoke_only:
        return

    # 2. Baseline + Heldout H_0
    fr_path = runs_dir / "gemma4_omni" / "frontier.json"
    if not fr_path.is_file():
        _run(base_cmd + ["baseline"], env)
    _run(base_cmd + ["heldout", "--label", "h0_base"], env)
    if args.baseline_only:
        _run(base_cmd + ["status"], env)
        return

    # 3. Full Regularized Recursive Self-Improvement (Alg. 1 + Alg. 2)
    _run(base_cmd + ["run"], env)

    # 4. OOD Held-out Evaluation of Champion
    _run(base_cmd + ["heldout", "--label", "rrsi_champ"], env)
    _run(base_cmd + ["status"], env)

    # 5. Summary Table
    fr = json.loads(fr_path.read_text(encoding="utf-8"))
    base_ev = json.loads((runs_dir / "gemma4_omni" / "jobs" / "base" / "eval.json").read_text(encoding="utf-8"))
    inc = fr["incumbent"]
    print("\n" + "=" * 72)
    print("📊 Google Official RRSI All-Around Summary (Gemma-4-E2B Route 2)")
    print("=" * 72)
    print(f"  H_0 Baseline Evolve Score : {base_ev['S']:.4f}  |  Breakdown: {json.dumps(base_ev.get('extra', {}))}")
    print(f"  RRSI Champion (t={inc['t']}) Score: {inc['S']:.4f}  |  Commit: {inc['commit']}  |  Breakdown: {json.dumps(inc.get('extra', {}))}")
    print("=" * 72)

    if args.apply_winner and inc["commit"]:
        wt_tmp = runs_dir / "gemma4_omni" / "wt_apply_winner"
        subprocess.run(["git", "-C", str(REPO_ROOT), "worktree", "remove", "--force", str(wt_tmp)], capture_output=True)
        subprocess.run(
            ["git", "-C", str(REPO_ROOT), "worktree", "add", "--detach", str(wt_tmp), inc["commit"]],
            check=True,
        )
        src_h = wt_tmp / "src" / "gemma4_omni_route2" / "harness"
        dst_h = REPO_ROOT / "src" / "gemma4_omni_route2" / "harness"
        for p in src_h.rglob("*"):
            if p.is_file() and "__pycache__" not in p.parts:
                rel = p.relative_to(src_h)
                target = dst_h / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(p, target)
        subprocess.run(["git", "-C", str(REPO_ROOT), "worktree", "remove", "--force", str(wt_tmp)], capture_output=True)
        print(f"✅ Applied winning RRSI harness ({inc['commit']}) to {dst_h}! Restart live_route2_cuda_server.py to use it live.")


if __name__ == "__main__":
    main()
