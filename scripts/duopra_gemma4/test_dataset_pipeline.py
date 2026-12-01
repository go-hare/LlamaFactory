#!/usr/bin/env python3
"""Comprehensive Unit, Adversarial, and End-to-End CI Verification for Stage-0.5 & Stage-0 v2 Datasets.

Verifies:
  1. `PrivateSpeechMasker` 0-leakage across all 3 Duopra speech-gate boundary cases.
  2. All 68 real Duopra tools schema validation (68/68) and Top-3 lexical discovery recall (68/68).
  3. Adversarial negative tests proving `dataset_validator.py` (Rules 1-11) catches and rejects:
     - Rules 1-5 (`validate_tool_script`): OOD split leak, hidden tool call, missing/extra args,
       premature fabrication, abandoned revision leak, unauthorized personal call, Markdown leak,
       and excluded-boundary business call.
     - Rules 8-10 (`validate_materialized_session`):
         * `<unused3>口语内容` prompt placeholder trap (Rule 8),
         * dangling `<unused4><unused1>` -> `<unused2><unused1>` without `barge_unit_idx` (Rule 9),
         * consecutive `<unused3>对` loop (Rule 9),
         * `_legacy_synth_mock_speech` 135Hz stationary sine-wave WAV & dead-zero WAV when
           `allow_mock_audio=False` (Rule 10).
  4. End-to-end Stage-0 v2 (`build_duopra_dataset.py --offline-mock`) verification:
     balanced ~32% tool ratio, ~8% idle immunity, balanced `sandbox_rl.jsonl`, causal `cancel_pending`,
     `allow_mock_audio=False` cleanliness, and 1.48s `Gemma4AudioFeatureExtractor` `(N, 147, 128)`.
  5. End-to-end Stage-0.5 (`build_duplex_base_dataset.py --offline-mock --total-sessions 120`)
     verification: all 5 Stage-0.5 buckets, `subsecond_turn_take_share > 0`, `leading_silence_share >= 0.5`,
     `idle_immunity_sessions >= 8`, 0 prompt traps, 0 tool/delegate tokens, and exact 1.48s `(N, 147, 128)`.
"""

from __future__ import annotations

import hashlib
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
    DUOPRA_TOKENS,
    LOOKBACK_SAMPLES,
    SR_16K,
    TEST_SPLITS,
    TRAIN_SPLITS,
    UNIT_SAMPLES,
    VALID_SPLITS,
    WINDOW_SAMPLES,
    DuopraCatalog,
    build_duplex_base_system_prompt,
    default_registry_path,
    run_private_boundary_self_test,
    slice_lookback_windows,
    validate_schema,
)
from dataset_validator import validate_materialized_session, validate_tool_script  # noqa: E402
from materialize_dataset import AcousticBank, MultiSpeakerTTSRenderer, synth_broadband_mock_speech  # noqa: E402


def _legacy_synth_mock_speech_135hz(dur_sec: float = 2.0) -> np.ndarray:
    """Reproduce the legacy v1 135Hz stationary sine-comb mock speech for Rule 10 adversarial testing."""
    rng = np.random.RandomState(7)
    n = int(round(dur_sec * SR_16K))
    t = np.arange(n, dtype=np.float32) / float(SR_16K)
    f0 = 135.0
    sig = (
        0.52 * np.sin(2.0 * np.pi * f0 * t)
        + 0.28 * np.sin(2.0 * np.pi * 2.0 * f0 * t)
        + 0.18 * np.sin(2.0 * np.pi * 880.0 * t)
        + 0.02 * rng.randn(n).astype(np.float32)
    )
    env = 0.45 + 0.55 * (np.sin(2.0 * np.pi * 4.2 * t) ** 2)
    arr = (sig * env).astype(np.float32)
    return (arr * (0.085 / float(np.sqrt(np.mean(arr**2) + 1e-12)))).astype(np.float32)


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

    # J..M: Adversarial materialized-session tests for Rules 8, 9, and 10
    u_end = DUOPRA_TOKENS["unit_end"]
    t_lis = DUOPRA_TOKENS["listen"]
    t_spk = DUOPRA_TOKENS["speak"]
    t_chk = DUOPRA_TOKENS["chunk_eos"]
    t_trn = DUOPRA_TOKENS["turn_eos"]

    with tempfile.TemporaryDirectory(prefix="duopra_adv_mat_") as td:
        td_p = Path(td)
        clean_wav = synth_broadband_mock_speech("你好听得见我说话吗", "zh-CN-XiaoxiaoNeural", dur_override=3.0)
        assert len(clean_wav) == 3 * UNIT_SAMPLES
        sf.write(str(td_p / "clean.wav"), clean_wav, SR_16K)

        # J. Rule 8: `<unused3>口语内容` prompt placeholder trap
        bad_prompt_sess = {
            "id": "bad_rule8",
            "system_prompt": "<|turn>system\n请输出 <unused3>口语内容 并以 <unused5><unused1> 结束。<turn|>\n",
            "session_wav": "clean.wav",
            "units": [
                {"obs": "", "target": f"{t_lis}{u_end}"},
                {"obs": "", "target": f"{t_spk}你好呀，听得很清楚。{t_trn}{u_end}"},
                {"obs": "", "target": f"{t_lis}{u_end}"},
            ],
        }
        ok, errs = validate_materialized_session(bad_prompt_sess, td_p, check_audio=True, allow_mock_audio=False)
        assert not ok and any("rule8_prompt_trap" in e for e in errs), f"Failed to catch Rule 8 prompt trap: {errs}"

        # K. Rule 9a: dangling `<unused4><unused1>` -> `<unused2><unused1>` without `barge_unit_idx`
        bad_dangling_sess = {
            "id": "bad_rule9_dangling",
            "system_prompt": build_duplex_base_system_prompt(),
            "session_wav": "clean.wav",
            "units": [
                {"obs": "", "target": f"{t_lis}{u_end}"},
                {"obs": "", "target": f"{t_spk}这句话还没说完就断了，{t_chk}{u_end}"},
                {"obs": "", "target": f"{t_lis}{u_end}"},
            ],
        }
        ok, errs = validate_materialized_session(bad_dangling_sess, td_p, check_audio=True, allow_mock_audio=False)
        assert not ok and any("rule9_dangling_chunk_eos_without_barge" in e for e in errs), f"Failed to catch Rule 9 dangling chunk_eos: {errs}"

        # L. Rule 9b: consecutive `<unused3>对` short backchannel loop
        bad_loop_sess = {
            "id": "bad_rule9_loop",
            "system_prompt": build_duplex_base_system_prompt(),
            "session_wav": "clean.wav",
            "units": [
                {"obs": "", "target": f"{t_lis}{u_end}"},
                {"obs": "", "target": f"{t_spk}对{t_chk}{u_end}"},
                {"obs": "", "target": f"{t_spk}对。{t_trn}{u_end}"},
            ],
        }
        ok, errs = validate_materialized_session(bad_loop_sess, td_p, check_audio=True, allow_mock_audio=False)
        assert not ok and any("rule9_repetitive_short_loop" in e for e in errs), f"Failed to catch Rule 9 short loop: {errs}"

        # M. Rule 10: `_legacy_synth_mock_speech` 135Hz sine comb WAV & embedded 1s sine unit when `allow_mock_audio=False`
        sine_wav = _legacy_synth_mock_speech_135hz(dur_sec=3.0)
        sf.write(str(td_p / "sine.wav"), sine_wav, SR_16K)
        bad_sine_sess = {
            "id": "bad_rule10_sine",
            "system_prompt": build_duplex_base_system_prompt(),
            "session_wav": "sine.wav",
            "units": [
                {"obs": "", "target": f"{t_lis}{u_end}"},
                {"obs": "", "target": f"{t_spk}你好呀，听得很清楚。{t_trn}{u_end}"},
                {"obs": "", "target": f"{t_lis}{u_end}"},
            ],
        }
        ok, errs = validate_materialized_session(bad_sine_sess, td_p, check_audio=True, allow_mock_audio=False)
        assert not ok and any("rule10_mock_harmonic_tone" in e for e in errs), f"Failed to catch Rule 10 sine comb: {errs}"

        # Also verify a single 1s 135Hz sine utterance embedded in 2s of broadband noise is caught!
        rng_np = np.random.RandomState(99)
        embedded_wav = np.concatenate([
            rng_np.randn(UNIT_SAMPLES).astype(np.float32) * 0.01,
            _legacy_synth_mock_speech_135hz(dur_sec=1.0),
            rng_np.randn(UNIT_SAMPLES).astype(np.float32) * 0.01,
        ])
        sf.write(str(td_p / "embedded_sine.wav"), embedded_wav, SR_16K)
        bad_emb_sess = dict(bad_sine_sess, id="bad_rule10_embedded", session_wav="embedded_sine.wav")
        ok_emb, errs_emb = validate_materialized_session(bad_emb_sess, td_p, check_audio=True, allow_mock_audio=False)
        assert not ok_emb and any("rule10_mock_harmonic_tone" in e for e in errs_emb), f"Failed to catch embedded sine unit: {errs_emb}"

        # And verify `allow_mock_audio=True` explicitly bypasses Rule 10 when requested
        ok_allow, errs_allow = validate_materialized_session(bad_sine_sess, td_p, check_audio=True, allow_mock_audio=True)
        assert ok_allow, f"Expected allow_mock_audio=True to pass otherwise-valid session: {errs_allow}"

        # N. Verify MultiSpeakerTTSRenderer NEVER silently falls back to mock sine on non-mock failure
        #    and boosts `nfe_step >= 32` on ASCII alphanumeric utterances (`[A-Za-z0-9]{2,}`).
        seen_nfes: list[int] = []

        class _StubF5:
            def infer(self, *, ref_file: str, ref_text: str, gen_text: str, nfe_step: int, speed: float):
                seen_nfes.append(nfe_step)
                if "FAIL_CASE" in gen_text:
                    raise RuntimeError("simulated f5 error")
                return synth_broadband_mock_speech(gen_text, "f5_stub"), SR_16K, None

        ref_p = td_p / "ref_stub.wav"
        sf.write(str(ref_p), synth_broadband_mock_speech("参考说话人样本", "ref"), SR_16K)
        bank_stub = AcousticBank(extra_speaker_refs=[{"wav_abs": str(ref_p), "text": "参考说话人样本", "speaker": "s0"}])
        rend = MultiSpeakerTTSRenderer("mock", td_p / "_stub_cache", bank_stub, f5_nfe_step=16)
        rend.backend = "f5tts"
        rend.f5_model = _StubF5()
        out_tts = rend.render_all([
            ("请帮我查一下CA1832航班状态", "f5ref:0", "1.00"),
            ("纯中文日常问候没有字母", "f5ref:0", "1.00"),
            ("FAIL_CASE_UTTERANCE", "f5ref:0", "1.00"),
        ])
        assert ("请帮我查一下CA1832航班状态", "f5ref:0", "1.00") in out_tts
        assert ("纯中文日常问候没有字母", "f5ref:0", "1.00") in out_tts
        assert ("FAIL_CASE_UTTERANCE", "f5ref:0", "1.00") not in out_tts
        assert rend.failed_renders == 1, rend.failed_renders
        assert seen_nfes[:2] == [32, 16], f"Expected alphanumeric nfe=32 & plain zh nfe=16, got {seen_nfes}"

    print("✅ All 15 adversarial validator & TTS zero-fallback tests PASSED!", flush=True)


def _verify_gemma4_feature_extractor_alignment(fe, session_row: dict, data_root: Path) -> int:
    wav, sr = sf.read(str(data_root / session_row["session_wav"]), dtype="float32")
    n_u = len(session_row["units"])
    assert sr == SR_16K and len(wav) == n_u * UNIT_SAMPLES
    windows = slice_lookback_windows(wav, n_u)
    assert len(windows) == n_u and all(len(w) == WINDOW_SAMPLES == LOOKBACK_SAMPLES + UNIT_SAMPLES for w in windows)
    f_out = fe(windows, sampling_rate=SR_16K, return_tensors="pt")
    assert tuple(f_out["input_features"].shape) == (n_u, 147, 128), f_out["input_features"].shape
    return n_u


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

    # 3. Adversarial negative validator tests (Rules 1-10)
    _run_adversarial_validator_tests(cat)

    from transformers.models.gemma4.feature_extraction_gemma4 import Gemma4AudioFeatureExtractor

    fe = Gemma4AudioFeatureExtractor()

    # 4. End-to-End Stage-0.5 (`build_duplex_base_dataset.py --offline-mock --total-sessions 120`)
    with tempfile.TemporaryDirectory(prefix="duplex_base_ci_") as tmp_db:
        db_dir = Path(tmp_db) / "duplex_base"
        cmd_db = [
            sys.executable,
            str(SCRIPTS_DIR / "build_duplex_base_dataset.py"),
            "--out-dir", str(db_dir),
            "--offline-mock",
            "--total-sessions", "120",
        ]
        subprocess.run(cmd_db, check=True)

        db_audit = json.loads((db_dir / "dataset_audit_report.json").read_text(encoding="utf-8"))
        db_dist = db_audit["distribution"]
        expected_5_buckets = {
            "multi_turn_daily_chat",
            "real_spoken_qa",
            "duplex_barge_and_backchannel",
            "real_duplex_smoothconv",
            "idle_and_noise_immunity",
        }
        assert db_dist["sessions"] == 120, db_dist
        assert set(db_dist["kinds"].keys()) == expected_5_buckets, db_dist["kinds"]
        assert db_dist["subsecond_turn_take_share"] > 0.0, db_dist
        assert db_dist["leading_silence_share"] >= 0.50, db_dist
        assert db_dist["idle_immunity_sessions"] >= 8, db_dist
        assert db_audit["prompt_trap_violations"] == 0
        assert db_audit["delegate_token_violations"] == 0
        assert db_audit["dropped_on_audit"] == {}, db_audit["dropped_on_audit"]

        db_train_rows = [json.loads(ln) for ln in (db_dir / "train.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert len(db_train_rows) >= 100
        for row in db_train_rows:
            assert "<unused6>" not in row["system_prompt"] and "tools.discover" not in row["system_prompt"]
            for u in row["units"]:
                assert u["obs"] == "" and "<unused6>" not in u["target"]
            ok_s, errs_s = validate_materialized_session(row, db_dir, check_audio=True, allow_mock_audio=False)
            assert ok_s, f"Stage-0.5 row failed strict allow_mock_audio=False: {errs_s}"
        n_u_db = _verify_gemma4_feature_extractor_alignment(fe, db_train_rows[0], db_dir)
        print(
            f"✅ Stage-0.5 Duplex-Base E2E PASSED! (sessions={db_dist['sessions']}, "
            f"subsec_share={db_dist['subsecond_turn_take_share']}, lead_sil={db_dist['leading_silence_share']}, "
            f"idle={db_dist['idle_immunity_sessions']}, mel=({n_u_db}, 147, 128))",
            flush=True,
        )

    # 5. Full End-to-End Stage 0A -> 0B -> 0C v2 Pipeline (`build_duopra_dataset.py --offline-mock`)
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
        assert all(v == 0 for v in audit["dropped_on_audit"].values()), audit["dropped_on_audit"]
        assert 0.25 <= audit["tool_train_share"] <= 0.40, audit["tool_train_share"]
        assert audit["idle_train_share"] >= 0.05, audit["idle_train_share"]
        assert audit["smoothconv_train_share"] <= 0.16, audit["smoothconv_train_share"]
        assert audit["splits"]["train"]["sessions"] >= 200
        assert audit["splits"]["train"]["leading_silence_share"] >= 0.50
        assert audit["splits"]["train"]["subsecond_turn_take_share"] > 0.0
        assert audit["splits"]["valid_ood"]["sessions"] == 48
        assert audit["splits"]["test_ood"]["sessions"] == 48
        assert audit["splits"]["sandbox_rl"]["sessions"] >= 150
        assert audit["splits"]["sandbox_rl"]["tool_sessions"] == audit["splits"]["sandbox_rl"]["non_tool_sessions"]
        assert audit["splits"]["projector_calib"]["sessions"] >= 20

        tr_rows = [json.loads(ln) for ln in (out_dir / "final" / "train.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
        for s in tr_rows:
            ok_s, errs_s = validate_materialized_session(
                s, out_dir / "final", cat, forbidden_splits=VALID_SPLITS | TEST_SPLITS, check_audio=True, allow_mock_audio=False
            )
            assert ok_s, f"Stage-0 v2 row failed strict allow_mock_audio=False: {errs_s}"
            if s["kind"] == "cancel_pending" and s.get("expected_calls"):
                c_u = s["expected_calls"][-1]["unit"]
                assert all(u["obs"] == "" for u in s["units"][c_u + 1 :]), f"Stale backend obs after cancel in {s['id']}"

        n_u = _verify_gemma4_feature_extractor_alignment(fe, tr_rows[0], out_dir / "final")
        print(
            f"✅ Stage-0 v2 E2E 0A->0B->0C + Gemma-4 1.48s lookback check PASSED! "
            f"(N_units={n_u}, mel=({n_u}, 147, 128), "
            f"train={audit['splits']['train']['sessions']}, tool_share={audit['tool_train_share']}, "
            f"idle_share={audit['idle_train_share']}, rl={audit['splits']['sandbox_rl']})",
            flush=True,
        )


if __name__ == "__main__":
    main()
