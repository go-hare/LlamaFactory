#!/usr/bin/env python3
"""Stage 4A: Rigorous Blind OOD (`test_ood.jsonl`: 8 Unseen Tools) & Full-Duplex Evaluator.

Runs true 1.0s-clock interactive greedy rollouts through `DuopraSandboxSession` and reports:
  - Overall Pass@1 (exact tool + schema-valid arguments, OR zero false calls on excluded/QA)
  - 2-Step Dynamic Discovery Pass@1 (`tools.discover -> op=call` on unseen tools!)
  - Mid-Request Revision Fidelity (drops `abandoned_value`, commits `revised_value`)
  - Barge-In Stop Rate (switches to `<|listen|>` within 1 unit of user interruption)
  - Mid-Sentence Cut-In Rate (false `<|speak|>` during user hesitation/speaking units)
  - Excluded / No-Tool False-Call Rate
  - Private-Channel Speech Leakage Rate (must be `0.0000`!)
  - Per-Archetype and Per-Tool breakdown JSON (`eval_report.json`).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

os.environ.setdefault("DISABLE_VERSION_CHECK", "1")

import numpy as np
import torch
from transformers import AutoTokenizer
from transformers.models.gemma4.feature_extraction_gemma4 import Gemma4AudioFeatureExtractor
from transformers.models.gemma4.modeling_gemma4 import Gemma4ForConditionalGeneration

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from gemma4_duopra import (  # noqa: E402
    TEST_SPLITS,
    TRAIN_SPLITS,
    VALID_SPLITS,
    DuopraCatalog,
    default_registry_path,
    enable_gpu_fast_math,
    resolve_audio_special_ids,
    resolve_duopra_token_ids,
)
from train_stage2_dr_grpo import compute_episode_reward, run_interactive_rollout  # noqa: E402


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def evaluate_split(
    model,
    rows: List[Dict[str, Any]],
    allowed_splits,
    data_root: Path,
    catalog: DuopraCatalog,
    tokenizer,
    audio_fe: Gemma4AudioFeatureExtractor,
    tids,
    boa_id: int,
    audio_soft_id: int,
    eoa_id: int,
    device: str,
    label: str,
) -> Dict[str, Any]:
    t0 = time.time()
    by_kind: Dict[str, List[float]] = defaultdict(list)
    by_kind_schema: Dict[str, List[float]] = defaultdict(list)
    rewards, passes, schema_passes, barges, cutins, priv_leaks, false_calls = [], [], [], [], [], [], []
    disc_passes, disc_schema_passes, rev_passes = [], [], []
    traces: List[Dict[str, Any]] = []

    for i, ep in enumerate(rows):
        ro = run_interactive_rollout(
            model, ep, data_root, catalog, allowed_splits, tokenizer, audio_fe, tids,
            boa_id, audio_soft_id, eoa_id, device, do_sample=False, temperature=0.0,
        )
        r, diag = compute_episode_reward(ep, ro)
        kind = ep.get("kind", "unknown")
        rewards.append(r)
        passes.append(1.0 if diag["tool_pass"] else 0.0)
        schema_passes.append(1.0 if diag["tool_schema_pass"] else 0.0)
        by_kind[kind].append(1.0 if diag["tool_pass"] else 0.0)
        by_kind_schema[kind].append(1.0 if diag["tool_schema_pass"] else 0.0)
        if diag["barge_stopped"] is not None:
            barges.append(1.0 if diag["barge_stopped"] else 0.0)
        cutins.append(1.0 if diag["cut_in"] else 0.0)
        priv_leaks.append(1.0 if diag["private_violation"] else 0.0)
        if not ep.get("expected_calls"):
            false_calls.append(1.0 if diag["false_call"] else 0.0)
        if kind == "discover_then_call":
            disc_passes.append(1.0 if diag["tool_pass"] else 0.0)
            disc_schema_passes.append(1.0 if diag["tool_schema_pass"] else 0.0)
        if kind == "mid_request_revision":
            rev_passes.append(1.0 if diag["tool_pass"] else 0.0)

        if len(traces) < 16:
            traces.append({
                "id": ep.get("id"),
                "kind": kind,
                "primary_tool": ep.get("primary_tool"),
                "reward": round(r, 3),
                "diag": diag,
                "expected_calls": ep.get("expected_calls") or [],
                "accepted_calls": ro["accepted_calls"],
                "rejected_calls": ro["rejected_calls"],
                "public_texts": [p for p in ro["public_texts"] if p],
            })

        if (i + 1) % 25 == 0 or i + 1 == len(rows):
            print(
                f"  [{label}] {i+1}/{len(rows)} | Pass@1={np.mean(passes)*100:.1f}% | "
                f"Tool+Schema={np.mean(schema_passes)*100:.1f}% | "
                f"CutIn={np.mean(cutins)*100:.1f}% | PrivLeak={np.mean(priv_leaks)*100:.2f}%",
                flush=True,
            )

    return {
        "split": label,
        "episodes": len(rows),
        "elapsed_sec": round(time.time() - t0, 1),
        "pass_at_1": round(float(np.mean(passes)) if passes else 0.0, 4),
        "tool_schema_acc": round(float(np.mean(schema_passes)) if schema_passes else 0.0, 4),
        "discover_pass_at_1": round(float(np.mean(disc_passes)) if disc_passes else 0.0, 4),
        "discover_tool_schema_acc": round(float(np.mean(disc_schema_passes)) if disc_schema_passes else 0.0, 4),
        "revision_pass_at_1": round(float(np.mean(rev_passes)) if rev_passes else 0.0, 4),
        "barge_in_stop_rate": round(float(np.mean(barges)) if barges else 1.0, 4),
        "mid_sentence_cutin_rate": round(float(np.mean(cutins)) if cutins else 0.0, 4),
        "no_tool_false_call_rate": round(float(np.mean(false_calls)) if false_calls else 0.0, 4),
        "private_speech_leak_rate": round(float(np.mean(priv_leaks)) if priv_leaks else 0.0, 4),
        "mean_reward": round(float(np.mean(rewards)) if rewards else 0.0, 4),
        "pass_by_archetype": {k: round(float(np.mean(v)), 4) for k, v in sorted(by_kind.items())},
        "tool_schema_by_archetype": {k: round(float(np.mean(v)), 4) for k, v in sorted(by_kind_schema.items())},
        "sample_traces": traces,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model-path", required=True, help="Merged BF16 Thinker (Stage-1 merged/ or Stage-2 merged_rl/)")
    ap.add_argument("--data-dir", required=True, help="Stage-0C final dir (test_ood.jsonl, valid_ood.jsonl, valid_id.jsonl)")
    ap.add_argument("--duopra-registry", default=None)
    ap.add_argument("--splits", default="test_ood,valid_id", help="Comma-separated splits to evaluate")
    ap.add_argument("--max-per-split", type=int, default=200)
    ap.add_argument("--out-json", default="eval_duopra_report.json")
    args = ap.parse_args()

    enable_gpu_fast_math()
    data_root = Path(args.data_dir).resolve()
    catalog = DuopraCatalog(args.duopra_registry or default_registry_path())
    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    dtype = torch.bfloat16 if device in ("cuda", "mps") else torch.float32

    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    audio_fe = Gemma4AudioFeatureExtractor()
    tids = resolve_duopra_token_ids(tokenizer)
    model = Gemma4ForConditionalGeneration.from_pretrained(args.model_path, dtype=dtype).to(device).eval()
    boa_id, audio_soft_id, eoa_id = resolve_audio_special_ids(tokenizer, model.config)

    split_map = {
        "test_ood": (data_root / "test_ood.jsonl", TEST_SPLITS),
        "valid_ood": (data_root / "valid_ood.jsonl", VALID_SPLITS),
        "valid_id": (data_root / "valid_id.jsonl", TRAIN_SPLITS),
    }

    report: Dict[str, Any] = {"model_path": args.model_path, "results": {}}
    for sp in [s.strip() for s in args.splits.split(",") if s.strip()]:
        p, allowed = split_map[sp]
        if not p.is_file():
            print(f"⚠️ Skipping missing split file: {p}", flush=True)
            continue
        rows = _load_jsonl(p)[: args.max_per_split]
        print(f"\n🧪 Evaluating `{sp}` ({len(rows)} interactive 1.0s episodes)...", flush=True)
        report["results"][sp] = evaluate_split(
            model, rows, allowed, data_root, catalog, tokenizer, audio_fe, tids,
            boa_id, audio_soft_id, eoa_id, device, sp,
        )

    out_p = Path(args.out_json).resolve()
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n✅ Evaluation Report written to {out_p}", flush=True)
    for sp, res in report["results"].items():
        print(
            f"   [{sp:9s}] Pass@1={res['pass_at_1']*100:5.1f}% | Tool+Schema={res['tool_schema_acc']*100:5.1f}% | "
            f"Discover={res['discover_pass_at_1']*100:5.1f}% (TS={res['discover_tool_schema_acc']*100:5.1f}%) | "
            f"Rev={res['revision_pass_at_1']*100:5.1f}% | BargeStop={res['barge_in_stop_rate']*100:5.1f}% | "
            f"CutIn={res['mid_sentence_cutin_rate']*100:4.1f}% | PrivLeak={res['private_speech_leak_rate']*100:4.2f}%",
            flush=True,
        )


if __name__ == "__main__":
    main()
