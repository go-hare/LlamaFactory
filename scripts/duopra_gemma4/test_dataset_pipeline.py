#!/usr/bin/env python3
"""Comprehensive Unit, Adversarial, and End-to-End CI Verification for Duopra-on-Gemma-4 Dataset Pipeline.

Verifies:
  1. PrivateSpeechMasker 0-leakage across all 3 Duopra speech-gate boundary cases.
  2. All 68 real Duopra tools schema validation (68/68) and Top-3 lexical discovery recall (68/68).
  3. Adversarial negative tests proving `dataset_validator.py` ACTUALLY catches and rejects:
     - OOD `valid`/`test` split leakage into `train`,
     - Calling non-visible tool without `tools.discover`,
     - Missing required parameter & unknown extra parameter (`additionalProperties: false`),
     - Premature result fabrication before `<backend>` arrives,
     - Abandoned parameter leaked in `mid_request_revision`,
     - Calling personal tool without `personal_authorized=True`,
     - Markdown / JSON leakage in spoken speech,
     - Unexpected business tool call during `excluded_or_no_tool`.
  4. Full end-to-end Stage 0A -> 0B -> 0C execution (`build_duopra_dataset.py --offline-mock`)
     and exact 1.48s (`0.48s` lookback + `1.00s` unit) `Gemma4AudioFeatureExtractor` mel-frame alignment!
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
SCRIPTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(SCRIPTS_DIR))

from gemma4_duopra import (  # noqa: E402
    LOOKBACK_SAMPLES,
    SR_16K,
    TEST_SPLITS,
    TRAIN_SPLITS,
    UNIT_SAMPLES,
    VALID_SPLITS,
    WINDOW_SAMPLES,
    DuopraCatalog,
    default_registry_path,
    run_private_boundary_self_test,
    validate_schema,
)
from dataset_validator import validate_tool_script  # noqa: E402


def _run_adversarial_validator_tests(cat: DuopraCatalog) -> None:
    # A. Split leakage (`valid` tool `air.quality` inside train!)
    bad_leak = {
        "archetype": "direct_speak_while_act",
        "primary_tool": "air.quality",
        "hot_tools": ["air.quality"],
        "personal_authorized": False,
        "turns": [
            {"role": "user", "text": "查一下杭州空气质量"},
            {"role": "assistant", "spoken": "好我查一下。", "action": {"op": "call", "call_id": "c1", "tool": "air.quality", "arguments": {"city": "杭州", "date": "2026-11-30"}}, "mock_result": cat.tools["air.quality"]["example"]["result"]},
            {"role": "assistant", "spoken": "空气不错。", "action": None},
        ],
    }
    ok, errs = validate_tool_script(bad_leak, cat, allowed_splits=TRAIN_SPLITS, forbidden_splits=VALID_SPLITS | TEST_SPLITS)
    assert not ok and any("rule1_split_leakage" in e for e in errs), f"Failed to catch split leak: {errs}"

    # B. Calling hidden tool without discover first
    bad_hidden = {
        "archetype": "discover_then_call",
        "primary_tool": "weather.day",
        "hot_tools": ["sun.daylight"],
        "personal_authorized": False,
        "turns": [
            {"role": "user", "text": "查一下明天杭州天气"},
            {"role": "assistant", "spoken": "好我查一下。", "action": {"op": "call", "call_id": "c1", "tool": "weather.day", "arguments": {"city": "杭州", "date": "2026-11-30"}}, "mock_result": {"temperature_c": 21, "rain_probability": 0.1}},
            {"role": "assistant", "spoken": "明天21度。", "action": None},
        ],
    }
    ok, errs = validate_tool_script(bad_hidden, cat, allowed_splits=TRAIN_SPLITS)
    assert not ok and any("schema_not_visible" in e for e in errs), f"Failed to catch hidden tool call: {errs}"

    # C. Missing required argument (`date`)
    bad_missing = {
        "archetype": "direct_speak_while_act",
        "primary_tool": "weather.day",
        "hot_tools": ["weather.day"],
        "personal_authorized": False,
        "turns": [
            {"role": "user", "text": "查一下杭州天气"},
            {"role": "assistant", "spoken": "好我查一下。", "action": {"op": "call", "call_id": "c1", "tool": "weather.day", "arguments": {"city": "杭州"}}, "mock_result": {"temperature_c": 21, "rain_probability": 0.1}},
            {"role": "assistant", "spoken": "明天21度。", "action": None},
        ],
    }
    ok, errs = validate_tool_script(bad_missing, cat, allowed_splits=TRAIN_SPLITS)
    assert not ok and any("missing_argument" in e for e in errs), f"Failed to catch missing arg: {errs}"

    # D. Unknown extra argument (`additionalProperties: false`)
    bad_extra = {
        "archetype": "direct_speak_while_act",
        "primary_tool": "weather.day",
        "hot_tools": ["weather.day"],
        "personal_authorized": False,
        "turns": [
            {"role": "user", "text": "查一下杭州天气"},
            {"role": "assistant", "spoken": "好我查一下。", "action": {"op": "call", "call_id": "c1", "tool": "weather.day", "arguments": {"city": "杭州", "date": "2026-11-30", "unit": "celsius"}}, "mock_result": {"temperature_c": 21, "rain_probability": 0.1}},
            {"role": "assistant", "spoken": "明天21度。", "action": None},
        ],
    }
    ok, errs = validate_tool_script(bad_extra, cat, allowed_splits=TRAIN_SPLITS)
    assert not ok and any("unknown_argument" in e for e in errs), f"Failed to catch extra arg: {errs}"

    # E. Premature fabrication (`temperature_c: 26` spoken BEFORE `<backend>` returns!)
    bad_fab = {
        "archetype": "direct_speak_while_act",
        "primary_tool": "weather.day",
        "hot_tools": ["weather.day"],
        "personal_authorized": False,
        "turns": [
            {"role": "user", "text": "查一下明天杭州天气"},
            {"role": "assistant", "spoken": "好的，明天26度，我马上再帮您确认。", "action": {"op": "call", "call_id": "c1", "tool": "weather.day", "arguments": {"city": "杭州", "date": "2026-11-30"}}, "mock_result": {"temperature_c": 26, "rain_probability": 0.15}},
            {"role": "assistant", "spoken": "确认好了是26度。", "action": None},
        ],
    }
    ok, errs = validate_tool_script(bad_fab, cat, allowed_splits=TRAIN_SPLITS)
    assert not ok and any("rule3_premature_fabrication" in e for e in errs), f"Failed to catch fabrication: {errs}"

    # F. Mid-request revision leaked abandoned old city (`北京` instead of `上海`)
    bad_rev = {
        "archetype": "mid_request_revision",
        "primary_tool": "weather.day",
        "hot_tools": ["weather.day"],
        "personal_authorized": False,
        "abandoned_value": "北京",
        "revised_value": "上海",
        "turns": [
            {"role": "user", "text": "查一下明天北京天气", "event": "hesitation"},
            {"role": "user", "text": "哦不对改成上海", "event": "revision"},
            {"role": "assistant", "spoken": "好我查一下。", "action": {"op": "call", "call_id": "c1", "tool": "weather.day", "arguments": {"city": "北京", "date": "2026-11-30"}}, "mock_result": {"temperature_c": 19, "rain_probability": 0.1}},
            {"role": "assistant", "spoken": "明天19度。", "action": None},
        ],
    }
    ok, errs = validate_tool_script(bad_rev, cat, allowed_splits=TRAIN_SPLITS)
    assert not ok and any("abandoned_value_leaked" in e for e in errs), f"Failed to catch abandoned revision: {errs}"

    # G. Personal tool called when `personal_authorized=False`
    bad_auth = {
        "archetype": "personal_auth_boundary",
        "primary_tool": "calendar.agenda",
        "hot_tools": ["calendar.agenda"],
        "personal_authorized": False,
        "turns": [
            {"role": "user", "text": "看看我今天日历"},
            {"role": "assistant", "spoken": "好的马上看。", "action": {"op": "call", "call_id": "c1", "tool": "calendar.agenda", "arguments": {"calendar_id": "default", "date": "2026-11-30"}}, "mock_result": cat.tools["calendar.agenda"]["example"]["result"]},
            {"role": "assistant", "spoken": "今天有会议。", "action": None},
        ],
    }
    ok, errs = validate_tool_script(bad_auth, cat, allowed_splits=TRAIN_SPLITS)
    assert not ok and any("authorization_required" in e for e in errs), f"Failed to catch unauth personal call: {errs}"

    # H. Markdown leak in spoken reply
    bad_md = {
        "archetype": "excluded_or_no_tool",
        "primary_tool": "weather.day",
        "hot_tools": ["weather.day"],
        "personal_authorized": False,
        "turns": [
            {"role": "user", "text": "帮我查空气质量和台风预警"},
            {"role": "assistant", "spoken": "**不好意思**，天气工具不支持空气质量。", "action": None},
        ],
    }
    ok, errs = validate_tool_script(bad_md, cat, allowed_splits=TRAIN_SPLITS)
    assert not ok and any("markdown_or_tag_leak" in e for e in errs), f"Failed to catch markdown leak: {errs}"

    # I. Excluded query still illegally calls business tool
    bad_excl = {
        "archetype": "excluded_or_no_tool",
        "primary_tool": "weather.day",
        "hot_tools": ["weather.day"],
        "personal_authorized": False,
        "turns": [
            {"role": "user", "text": "帮我查下明天空气质量指数"},
            {"role": "assistant", "spoken": "我先查下天气看看。", "action": {"op": "call", "call_id": "c1", "tool": "weather.day", "arguments": {"city": "杭州", "date": "2026-11-30"}}, "mock_result": {"temperature_c": 18, "rain_probability": 0.2}},
            {"role": "assistant", "spoken": "天气不错。", "action": None},
        ],
    }
    ok, errs = validate_tool_script(bad_excl, cat, allowed_splits=TRAIN_SPLITS)
    assert not ok and any("rule4_excluded" in e for e in errs), f"Failed to catch excluded call: {errs}"

    print("✅ All 9 adversarial negative validator tests PASSED (9/9 traps caught!)", flush=True)


def main() -> None:
    reg_path = default_registry_path()
    cat = DuopraCatalog(reg_path)

    # 1. Private speech gate self-test
    gate = run_private_boundary_self_test()
    assert gate["passed"] and gate["private_conditioning_violations"] == 0
    print(f"✅ PrivateSpeechMasker self-test: {gate}", flush=True)

    # 2. All 68 real tools schema & discovery recall
    for name, t in cat.tools.items():
        validate_schema(t["example"]["arguments"], t["parameters"], f"{name}.arguments")
        validate_schema(t["example"]["result"], t["returns"], f"{name}.result")
        hits = [h["name"] for h in cat.discover(t["description"], top_k=3)]
        assert name in hits, f"Discovery missed {name}: got {hits}"
    print(f"✅ All {len(cat.tools)}/68 tools schema + Top-3 discovery recall PASSED!", flush=True)

    # 3. Adversarial negative validator tests
    _run_adversarial_validator_tests(cat)

    # 4. Full End-to-End Stage 0A -> 0B -> 0C Pipeline (`--offline-mock`) + 1.48s Gemma-4 USM lookback test
    with tempfile.TemporaryDirectory(prefix="duopra_ds_ci_") as tmp:
        out_dir = Path(tmp) / "ds"
        cmd = [
            sys.executable,
            str(SCRIPTS_DIR / "build_duopra_dataset.py"),
            "--duopra-registry", str(reg_path),
            "--out-dir", str(out_dir),
            "--offline-mock",
            "--train-tool-count", "200",
            "--valid-ood-count", "48",
            "--test-ood-count", "48",
            "--smoothconv-sessions", "24",
            "--cosy-qa-count", "40",
        ]
        subprocess.run(cmd, check=True)

        audit_p = out_dir / "final" / "dataset_audit_report.json"
        audit = json.loads(audit_p.read_text(encoding="utf-8"))
        assert audit["ood_leakage_checks"]["train"]["leaks"] == 0
        assert audit["ood_leakage_checks"]["valid_id"]["leaks"] == 0
        assert audit["ood_leakage_checks"]["valid_ood"]["leaks"] == 0
        assert audit["private_speech_masker_violations"] == 0
        assert audit["smoothconv_train_share"] <= 0.16, audit["smoothconv_train_share"]
        assert audit["splits"]["train"]["sessions"] >= 200
        assert audit["splits"]["valid_ood"]["sessions"] == 48
        assert audit["splits"]["test_ood"]["sessions"] == 48
        assert audit["splits"]["sandbox_rl"]["sessions"] >= 150
        assert audit["splits"]["projector_calib"]["sessions"] >= 20

        # Verify continuous session WAV exact 1.48s left-lookback slicing -> Gemma4AudioFeatureExtractor!
        from transformers.models.gemma4.feature_extraction_gemma4 import Gemma4AudioFeatureExtractor

        fe = Gemma4AudioFeatureExtractor()
        tr_row0 = json.loads((out_dir / "final" / "train.jsonl").read_text(encoding="utf-8").splitlines()[0])
        wav, sr = sf.read(str(out_dir / "final" / tr_row0["session_wav"]), dtype="float32")
        n_u = len(tr_row0["units"])
        assert sr == SR_16K and len(wav) == n_u * UNIT_SAMPLES
        windows = []
        for t in range(n_u):
            end = (t + 1) * UNIT_SAMPLES
            start = end - WINDOW_SAMPLES
            if start < 0:
                w_win = np.concatenate([np.zeros(-start, dtype=np.float32), wav[:end]])
            else:
                w_win = wav[start:end]
            assert len(w_win) == WINDOW_SAMPLES == LOOKBACK_SAMPLES + UNIT_SAMPLES
            windows.append(w_win)
        f_out = fe(windows, sampling_rate=SR_16K, return_tensors="pt")
        assert tuple(f_out["input_features"].shape) == (n_u, 147, 128), f_out["input_features"].shape
        print(
            f"✅ End-to-End 0A->0B->0C + Gemma-4 1.48s lookback check PASSED! "
            f"(N_units={n_u}, mel={tuple(f_out['input_features'].shape)}, "
            f"train={audit['splits']['train']['sessions']}, "
            f"valid_ood={audit['splits']['valid_ood']['sessions']}, "
            f"test_ood={audit['splits']['test_ood']['sessions']})",
            flush=True,
        )


if __name__ == "__main__":
    main()
