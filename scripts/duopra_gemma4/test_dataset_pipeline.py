#!/usr/bin/env python3
from __future__ import annotations

import hashlib
import json
import random
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import soundfile as sf
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
SCRIPTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(SCRIPTS_DIR))

from gemma4_duopra import (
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
    resolve_audio_special_ids,
    resolve_duopra_token_ids,
    run_private_boundary_self_test,
    slice_lookback_windows,
    validate_schema,
)
from build_duplex_base_dataset import (
    _CHECKPOINT_MANIFEST_FILES,
    SCALE_TIERS,
    _distill_barge_followups,
    _restore_checkpoint_manifests,
    build_arg_parser as build_duplex_arg_parser,
    resolve_daily_chat_source,
    resolve_total_sessions,
)
from collections import Counter
from build_duopra_dataset import build_arg_parser as build_duopra_arg_parser
from dataset_validator import (
    audit_text_uniqueness,
    enforce_uniqueness_gate,
    extract_session_spoken_signature,
    validate_discover_query,
    validate_materialized_session,
    validate_tool_script,
)
from generate_tool_scripts import (
    _build_mock_discover_query,
    _plan_specs,
    _synthesize_mock_script,
    generate_split_scripts,
)
from ingest_real_duplex import (
    Gemma4Distiller,
    _distill_multi_turn_gemma4,
    _load_local_or_hub_gemma4,
    _slice_ramc_conversation_worker,
    ingest_magicdata_ramc,
    ingest_smoothconv,
    resolve_distill_batch_size,
    synth_broadband_speech_proxy,
)
from materialize_dataset import (
    AcousticBank,
    MultiSpeakerTTSRenderer,
    _materialize_daily_chat_sessions,
    synth_broadband_mock_speech,
    write_session_audio,
)
from train_stage1_protocol_sft import encode_session_for_sft


def _legacy_synth_mock_speech_135hz(dur_sec: float = 2.0) -> np.ndarray:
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

        bad_duia_loop_sess = {
            "id": "bad_rule9_duia_loop",
            "system_prompt": build_duplex_base_system_prompt(),
            "session_wav": "clean.wav",
            "units": [
                {"obs": "", "target": f"{t_lis}{u_end}"},
                {"obs": "", "target": f"{t_spk}对啊对{t_chk}{u_end}"},
                {"obs": "", "target": f"{t_spk}对啊对。{t_trn}{u_end}"},
            ],
        }
        ok, errs = validate_materialized_session(bad_duia_loop_sess, td_p, check_audio=True, allow_mock_audio=False)
        assert not ok and any("rule9_repetitive_short_loop" in e for e in errs), f"Failed to catch 对啊对 loop: {errs}"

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

        ok_allow, errs_allow = validate_materialized_session(bad_sine_sess, td_p, check_audio=True, allow_mock_audio=True)
        assert ok_allow, f"Expected allow_mock_audio=True to pass otherwise-valid session: {errs_allow}"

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
        assert any(p.suffix == ".flac" for p in (td_p / "_stub_cache").iterdir())

        flac_rel = write_session_audio(td_p, "sub/test_clip.wav", clean_wav, audio_format="flac", sr=SR_16K)
        assert flac_rel == "sub/test_clip.flac" and (td_p / flac_rel).is_file()
        pcm_rel = write_session_audio(td_p, "sub/test_pcm.flac", clean_wav, audio_format="pcm16", sr=SR_16K)
        assert pcm_rel == "sub/test_pcm.wav" and (td_p / pcm_rel).is_file()

    d_open = DUOPRA_TOKENS["delegate_open"]
    d_close = DUOPRA_TOKENS["delegate_close"]
    sig_priv = extract_session_spoken_signature({
        "kind": "direct_speak_while_act",
        "units": [
            {"obs": "", "target": f"{t_lis}{u_end}"},
            {"obs": "", "target": f'{t_spk}好的，马上查！{d_open}{{"op":"call","call_id":"c1","tool":"weather.day","arguments":{{"city":"杭州"}}}}{d_close}{t_chk}{u_end}'},
            {"obs": "", "target": f"{t_spk}明天晴天二十二度。{t_trn}{u_end}"},
        ],
    })
    assert sig_priv == "好的马上查明天晴天二十二度", sig_priv

    idle_rows = [
        {
            "kind": "idle_and_noise_immunity",
            "units": [{"obs": "", "target": f"{t_lis}{u_end}"} for _ in range(6)],
        }
        for _ in range(5)
    ]
    assert all(extract_session_spoken_signature(r) == "" for r in idle_rows)

    dup_20_rows = [
        {
            "kind": "multi_turn_daily_chat",
            "units": [
                {"obs": "", "target": f"{t_lis}{u_end}"},
                {"obs": "", "target": f"{t_spk}完全一致的重复回复内容。{t_trn}{u_end}"},
            ],
        }
        for _ in range(3)
    ] + [
        {
            "kind": "multi_turn_daily_chat",
            "units": [
                {"obs": "", "target": f"{t_lis}{u_end}"},
                {"obs": "", "target": f"{t_spk}这是第{idx + 1}条独一无二的口语回答。{t_trn}{u_end}"},
            ],
        }
        for idx in range(17)
    ]
    u_bad = audit_text_uniqueness(dup_20_rows + idle_rows)
    assert u_bad["non_idle_sessions"] == 20, u_bad
    assert u_bad["unique_spoken_signatures"] == 18, u_bad
    assert u_bad["duplicate_sessions"] == 2, u_bad
    assert u_bad["duplicate_rate"] == 0.10, u_bad
    assert u_bad["top_duplicates"] == [["完全一致的重复回复内容", 3]], u_bad

    caught_rule12 = False
    try:
        enforce_uniqueness_gate(dup_20_rows + idle_rows, max_duplicate_rate=0.05)
    except ValueError as e_r12:
        assert "rule12_duplicate_rate_exceeded" in str(e_r12), e_r12
        caught_rule12 = True
    assert caught_rule12, "Expected enforce_uniqueness_gate to reject 10% duplicate rate!"

    pass_20_rows = dup_20_rows[1:] + [
        {
            "kind": "multi_turn_daily_chat",
            "units": [
                {"obs": "", "target": f"{t_lis}{u_end}"},
                {"obs": "", "target": f"{t_spk}新增独特口语回复二十号。{t_trn}{u_end}"},
            ],
        }
    ]
    u_pass = enforce_uniqueness_gate(pass_20_rows + idle_rows, max_duplicate_rate=0.05)
    assert u_pass["non_idle_sessions"] == 20 and u_pass["duplicate_rate"] == 0.05, u_pass

    assert SCALE_TIERS["prod"] == 60000 and SCALE_TIERS["pilot"] == 3000 and SCALE_TIERS["ci"] == 120, SCALE_TIERS
    db_def_args = build_duplex_arg_parser().parse_args([])
    assert resolve_total_sessions(db_def_args) == 60000
    assert resolve_daily_chat_source(db_def_args) == "ramc"
    assert db_def_args.audio_format == "flac" and db_def_args.max_duplicate_rate == 0.05
    assert db_def_args.smoothconv_files == 180 and db_def_args.distill_backend == "auto"
    assert db_def_args.distill_batch_size == 0

    for bad_q, expected_tag in [
        ("查询指定门店单个SKU的现货数量", "verbatim_description_copy"),
        ("查询门店指定日期营业时段", "verbatim_description_copy"),
        ("查询保修截止日和项目", "bad_length"),
        ("查询指定车位", "boilerplate_prefix"),
        ("门店指定日期", "description_substring_copy"),
        ("charging.connector", "internal_tool_name"),
        ("查", "bad_length"),
    ]:
        q_errs = validate_discover_query(bad_q, None, cat)
        assert any(expected_tag in e for e in q_errs), f"Expected {expected_tag} for {bad_q!r}, got {q_errs}"

    for good_q in [
        "门店现货", "空闲充电枪", "报销审批", "报销状态",
        "食堂菜单", "剩余车位", "恢复日程", "修改待办", "SKU现货", "停水时段",
    ]:
        q_errs = validate_discover_query(good_q, None, cat)
        assert not q_errs, f"Legitimate discover query {good_q!r} rejected: {q_errs}"

    bad_copy_script = {
        "archetype": "discover_then_call",
        "primary_tool": "stock.item",
        "hot_tools": ["weather.day"],
        "personal_authorized": False,
        "turns": [
            {"role": "user", "text": "帮我看看朝阳门店里SKU1001还有没有现货"},
            {"role": "assistant", "spoken": "", "action": {"op": "call", "call_id": "d1", "tool": "tools.discover", "arguments": {"query": "查询指定门店单个SKU的现货数量"}}},
            {"role": "assistant", "spoken": "马上帮您查。", "action": {"op": "call", "call_id": "c1", "tool": "stock.item", "arguments": cat.tools["stock.item"]["example"]["arguments"]}, "mock_result": cat.tools["stock.item"]["example"]["result"]},
            {"role": "assistant", "spoken": "查到了，门店还有现货。", "action": None},
        ],
    }
    ok_cp, errs_cp = validate_tool_script(bad_copy_script, cat, allowed_splits=TRAIN_SPLITS)
    assert not ok_cp and any("rule4_discover_query" in e for e in errs_cp), f"Failed to reject copied discover query: {errs_cp}"

    with tempfile.TemporaryDirectory(prefix="stage0a_resume_prune_") as td_rp:
        resume_p = Path(td_rp) / "train_scripts.jsonl"
        valid_seed = _synthesize_mock_script(
            {
                "spec_id": 0,
                "archetype": "discover_then_call",
                "primary_tool": "stock.item",
                "secondary_tool": None,
                "hot_tools": ["weather.day"],
                "personal_authorized": False,
                "session_date": "2026-11-30",
                "style_hint": "",
            },
            cat,
            random.Random(7),
        )
        ok_vs, errs_vs = validate_tool_script(
            valid_seed, cat, allowed_splits=TRAIN_SPLITS, forbidden_splits=VALID_SPLITS | TEST_SPLITS
        )
        assert ok_vs, errs_vs

        stale_row = dict(bad_copy_script, script_id="stale_copied_desc_000")
        resume_p.write_text(
            json.dumps(stale_row, ensure_ascii=False)
            + "\n"
            + json.dumps(valid_seed, ensure_ascii=False)
            + "\n",
            encoding="utf-8",
        )
        res_rp = generate_split_scripts(
            "train",
            TRAIN_SPLITS,
            VALID_SPLITS | TEST_SPLITS,
            target_count=3,
            out_path=resume_p,
            catalog=cat,
            backend="mock",
            generator=None,
            batch_size=4,
            seed=42,
        )
        assert res_rp["validated"] == 3, res_rp
        raw_after = resume_p.read_text(encoding="utf-8")
        assert "stale_copied_desc_000" not in raw_after
        assert not resume_p.with_suffix(".jsonl.tmp").exists()
        disk_rows = [json.loads(ln) for ln in raw_after.splitlines() if ln.strip()]
        assert len(disk_rows) == 3, len(disk_rows)
        for dr in disk_rows:
            assert dr.get("script_id") != "stale_copied_desc_000"
            for tr in dr.get("turns", []):
                act = tr.get("action") or {}
                if act.get("tool") == "tools.discover":
                    assert (act.get("arguments") or {}).get("query") != "查询指定门店单个SKU的现货数量"
            ok_dr, errs_dr = validate_tool_script(
                dr, cat, allowed_splits=TRAIN_SPLITS, forbidden_splits=VALID_SPLITS | TEST_SPLITS
            )
            assert ok_dr, errs_dr

        resume_p.write_text(
            json.dumps(stale_row, ensure_ascii=False)
            + "\n"
            + "\n".join(json.dumps(dr, ensure_ascii=False) for dr in disk_rows[:2])
            + "\n",
            encoding="utf-8",
        )
        res_rp2 = generate_split_scripts(
            "train",
            TRAIN_SPLITS,
            VALID_SPLITS | TEST_SPLITS,
            target_count=2,
            out_path=resume_p,
            catalog=cat,
            backend="mock",
            generator=None,
            batch_size=4,
            seed=42,
        )
        assert res_rp2["validated"] == 2, res_rp2
        raw_after2 = resume_p.read_text(encoding="utf-8")
        assert "stale_copied_desc_000" not in raw_after2
        assert len([ln for ln in raw_after2.splitlines() if ln.strip()]) == 2

    plan_9500 = _plan_specs(cat, TRAIN_SPLITS, 9500, random.Random(42))
    arch_counts = Counter(s["archetype"] for s in plan_9500)
    assert len(plan_9500) == 9500, len(plan_9500)
    assert arch_counts["discover_then_call"] >= 1400, arch_counts
    for weak_arch in (
        "personal_auth_boundary",
        "multi_step_chained",
        "excluded_or_no_tool",
        "interrupt_result_reading",
        "mid_request_revision",
    ):
        assert arch_counts[weak_arch] >= 950, (weak_arch, arch_counts[weak_arch])

    dp_def_args = build_duopra_arg_parser().parse_args([])
    assert dp_def_args.train_tool_count == 9500
    assert dp_def_args.target_tool_ratio == 0.55
    assert dp_def_args.smoothconv_files == 500 and dp_def_args.smoothconv_sessions == 1800
    assert dp_def_args.cosy_qa_count == 4200 and dp_def_args.daily_chat_count == 3600
    assert dp_def_args.audio_format == "flac" and dp_def_args.max_duplicate_rate == 0.05

    print("✅ All adversarial validator (Rules 1-12), FLAC & scale-tier tests PASSED!", flush=True)


def _run_ramc_and_distiller_tests() -> None:
    assert resolve_distill_batch_size(32) == 32
    assert resolve_distill_batch_size(0) >= 16

    class _StubBatch(dict):
        def to(self, _device):
            return self

    class _StubTokenizer:
        pad_token = "<pad>"
        eos_token_id = 1

        def encode(self, text: str, add_special_tokens: bool = False):
            if text == "<turn|>":
                return [2]
            return [10 + (ord(ch) % 200) for ch in text]

        def __call__(self, texts, return_tensors="pt", padding=True, truncation=True, max_length=768):
            encoded = [[ord(ch) for ch in t[:max_length]] for t in texts]
            max_l = max(len(seq) for seq in encoded)
            padded = [[0] * (max_l - len(seq)) + seq for seq in encoded]
            return _StubBatch({"input_ids": torch.tensor(padded, dtype=torch.long)})

        def decode(self, ids, skip_special_tokens: bool = False):
            return "".join(chr(int(x)) for x in ids.tolist() if int(x) >= 32)

    seen_batch_lengths: list[list[int]] = []

    class _StubModel:
        def generate(self, input_ids, **kwargs):
            lens = [int((row != 0).sum().item()) for row in input_ids]
            seen_batch_lengths.append(lens)
            out_rows = []
            for row in input_ids:
                txt = "".join(chr(int(x)) for x in row.tolist() if int(x) >= 32)
                tag = txt.split("::")[0]
                reply = f"R:{tag}"
                out_rows.append(row.tolist() + [ord(c) for c in reply] + [0] * max(0, 12 - len(reply)))
            max_w = max(len(r) for r in out_rows)
            return torch.tensor([r + [0] * (max_w - len(r)) for r in out_rows], dtype=torch.long)

    dist = Gemma4Distiller("stub-gemma4", backend="hf", batch_size=2)
    dist._tok = _StubTokenizer()
    dist._hf_model = _StubModel()
    dist._device = "cpu"
    dist._initialized = True

    unsorted_prompts = [
        "P0::" + "很长的中文日常口语对话上下文内容" * 3,
        "P1::短句测试",
        "P2::中等长度的日常聊天问题示例内容",
        "P3::嗨",
        "P4::" + "最长的一段多轮全双工语音对话测试输入" * 4,
    ]
    outs = dist.generate_prompts(unsorted_prompts, max_new_tokens=16, temperature=0.0)
    assert outs == ["R:P0", "R:P1", "R:P2", "R:P3", "R:P4"], outs
    flat_lens = [x for batch in seen_batch_lengths for x in batch]
    assert flat_lens == sorted(flat_lens), f"Expected ascending length-sorted batches, got {seen_batch_lengths}"

    oom_attempted_bs: list[int] = []

    class _OomStubModel:
        def generate(self, input_ids, **kwargs):
            bs = int(input_ids.shape[0])
            oom_attempted_bs.append(bs)
            if bs > 2:
                raise RuntimeError("CUDA out of memory")
            out_rows = []
            for row in input_ids:
                txt = "".join(chr(int(x)) for x in row.tolist() if int(x) >= 32)
                tag = txt.split("::")[0]
                reply = f"R:{tag}"
                out_rows.append(row.tolist() + [ord(c) for c in reply] + [0] * max(0, 12 - len(reply)))
            max_w = max(len(r) for r in out_rows)
            return torch.tensor([r + [0] * (max_w - len(r)) for r in out_rows], dtype=torch.long)

    oom_dist = Gemma4Distiller("stub-gemma4", backend="hf", batch_size=4)
    oom_dist._tok = _StubTokenizer()
    oom_dist._hf_model = _OomStubModel()
    oom_dist._device = "cpu"
    oom_dist._initialized = True

    oom_prompts = [
        "P0::" + "长提示文本用来触发不同长度排序验证" * 3,
        "P1::短句",
        "P2::中等长度的日常语音测试输入内容",
        "P3::你好呀",
        "P4::" + "超长多轮对话上下文用来验证动态减半批大小" * 4,
        "P5::稍微长一点的提问测试句",
    ]
    oom_outs = oom_dist.generate_prompts(oom_prompts, max_new_tokens=16, temperature=0.0)
    assert oom_outs == ["R:P0", "R:P1", "R:P2", "R:P3", "R:P4", "R:P5"], oom_outs
    assert oom_dist.batch_size <= 2, oom_dist.batch_size
    assert oom_attempted_bs == [4, 2, 2, 2], oom_attempted_bs

    class _AlwaysOomModel:
        def generate(self, input_ids, **kwargs):
            raise RuntimeError("CUDA out of memory")

    single_oom_dist = Gemma4Distiller("stub-gemma4", backend="hf", batch_size=1)
    single_oom_dist._tok = _StubTokenizer()
    single_oom_dist._hf_model = _AlwaysOomModel()
    single_oom_dist._device = "cpu"
    single_oom_dist._initialized = True
    caught_single_oom = False
    try:
        single_oom_dist.generate_prompts(["P0::单条也内存不足"], max_new_tokens=8, temperature=0.0)
    except RuntimeError as exc_oom:
        assert "out of memory" in str(exc_oom).lower(), exc_oom
        caught_single_oom = True
    assert caught_single_oom, "Expected single-item OOM to re-raise RuntimeError"

    class _DummyLoadedTok:
        padding_side = "right"
        truncation_side = "right"
        pad_token_id = None
        eos_token_id = 1

    class _DummyLoadedModel:
        def to(self, _device):
            return self

        def eval(self):
            return self

        def requires_grad_(self, _flag):
            return self

    with (
        patch("transformers.AutoTokenizer.from_pretrained", return_value=_DummyLoadedTok()),
        patch(
            "transformers.models.gemma4.modeling_gemma4.Gemma4ForConditionalGeneration.from_pretrained",
            return_value=_DummyLoadedModel(),
        ),
    ):
        loaded_tok, _, _ = _load_local_or_hub_gemma4("stub-gemma4")
        assert loaded_tok.padding_side == "left", loaded_tok.padding_side
        assert loaded_tok.truncation_side == "left", loaded_tok.truncation_side

    assert "smoothconv_progress.json" not in _CHECKPOINT_MANIFEST_FILES
    assert "ramc_raw_manifest.json" not in _CHECKPOINT_MANIFEST_FILES
    assert "smoothconv_sessions.jsonl" not in _CHECKPOINT_MANIFEST_FILES
    assert "acoustic_bank/bank_index.json" not in _CHECKPOINT_MANIFEST_FILES
    for req_cache in (
        "daily_chat_cache.json",
        "ramc_barge_cache.json",
        "qa_answers_cache.json",
        "barge_followup_cache.json",
    ):
        assert req_cache in _CHECKPOINT_MANIFEST_FILES, req_cache

    with tempfile.TemporaryDirectory(prefix="ramc_zero_tts_") as td:
        td_p = Path(td)
        ckpt_dir = td_p / "drive_ckpt"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        (ckpt_dir / "daily_chat_cache.json").write_text(
            json.dumps({"缓存问题": ["缓存回答"]}, ensure_ascii=False), encoding="utf-8"
        )
        (ckpt_dir / "smoothconv_progress.json").write_text(
            json.dumps({"done": True, "max_files": 180, "completed_files": ["edu_10h_2ch/a.json"]}),
            encoding="utf-8",
        )
        (ckpt_dir / "ramc_raw_manifest.json").write_text(
            json.dumps({"daily_raw": [], "barge_raw": []}), encoding="utf-8"
        )
        fresh_work = td_p / "fresh_vm_work"
        fresh_work.mkdir(parents=True, exist_ok=True)
        restored_n = _restore_checkpoint_manifests(ckpt_dir, fresh_work)
        assert restored_n == 1, restored_n
        assert (fresh_work / "daily_chat_cache.json").is_file()
        assert not (fresh_work / "smoothconv_progress.json").exists()
        assert not (fresh_work / "ramc_raw_manifest.json").exists()

        stale_sc_work = td_p / "stale_sc_work"
        (stale_sc_work / "acoustic_bank").mkdir(parents=True, exist_ok=True)
        (stale_sc_work / "smoothconv_progress.json").write_text(
            json.dumps({"done": True, "max_files": 180, "completed_files": ["edu_10h_2ch/a.json"]}),
            encoding="utf-8",
        )
        (stale_sc_work / "smoothconv_sessions.jsonl").write_text(
            json.dumps({"id": "smoothconv_000000", "source": "smoothconv:edu_10h_2ch/a.json", "session_wav": "audio_smoothconv/sc_000000.flac"}) + "\n",
            encoding="utf-8",
        )
        (stale_sc_work / "acoustic_bank" / "bank_index.json").write_text(
            json.dumps({"backchannels": [], "noises": ["acoustic_bank/noises/noise_0000.wav"], "speaker_refs": []}),
            encoding="utf-8",
        )

        sc_fix_dir = td_p / "sc_fixture"
        sc_fix_dir.mkdir(parents=True, exist_ok=True)
        sc_ch0 = synth_broadband_speech_proxy("sc_fix_ch0", 16.0, target_rms=0.08)
        sc_ch1 = synth_broadband_speech_proxy("sc_fix_ch1", 16.0, target_rms=0.08)
        sc_stereo = np.stack([sc_ch0, sc_ch1], axis=-1).astype(np.float32)
        sc_fix_wav = sc_fix_dir / "a.wav"
        sc_fix_json = sc_fix_dir / "a.json"
        sf.write(str(sc_fix_wav), sc_stereo, SR_16K, format="WAV", subtype="PCM_16")
        sc_fix_json.write_text(
            json.dumps(
                {
                    "instances": [
                        {"channelIndex": 0, "start": 0.5, "end": 2.5, "text": "老师这道题第一步怎么做呀", "attributes": {"turn": "complete", "speaker": "u0"}},
                        {"channelIndex": 1, "start": 3.0, "end": 6.5, "text": "先把已知条件整理出来再代入公式算一下就好啦", "attributes": {"turn": "complete", "speaker": "a0"}},
                        {"channelIndex": 0, "start": 7.0, "end": 7.5, "text": "嗯嗯", "attributes": {"turn": "backchannel", "speaker": "u0"}},
                        {"channelIndex": 0, "start": 8.0, "end": 9.5, "text": "<噪声>", "attributes": {"turn": "noise", "speaker": "u0"}},
                    ]
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

        downloaded_sc_files: list[str] = []

        class _StubHfApi:
            def list_repo_files(self, repo_id, repo_type="dataset"):
                return [
                    "edu_10h_2ch/a.json",
                    "edu_10h_2ch/a.wav",
                    "edu_10h_2ch/b.json",
                    "edu_10h_2ch/b.wav",
                ]

        def _stub_hf_download(repo_id, filename, repo_type="dataset"):
            downloaded_sc_files.append(filename)
            if filename == "edu_10h_2ch/a.json":
                return str(sc_fix_json)
            if filename == "edu_10h_2ch/a.wav":
                return str(sc_fix_wav)
            raise ConnectionError("simulated transient network failure")

        with (
            patch("huggingface_hub.HfApi", return_value=_StubHfApi()),
            patch("huggingface_hub.hf_hub_download", side_effect=_stub_hf_download),
        ):
            sc_rep = ingest_smoothconv(
                stale_sc_work,
                max_files=2,
                max_sessions=2,
                offline_mock=False,
                download_workers=1,
                seed=42,
            )
        assert sc_rep["mode"] == "real_hf", sc_rep
        assert "edu_10h_2ch/a.json" in downloaded_sc_files, downloaded_sc_files
        assert sc_rep["smoothconv_sessions"] >= 1, sc_rep
        sc_prog = json.loads((stale_sc_work / "smoothconv_progress.json").read_text(encoding="utf-8"))
        assert "edu_10h_2ch/a.json" in sc_prog["completed_files"], sc_prog
        assert "edu_10h_2ch/b.json" not in sc_prog["completed_files"], sc_prog
        assert sc_prog["done"] is False, sc_prog

        mirror_dir = td_p / "mirror_ckpt"
        local_distill_dir = td_p / "local_distill"
        local_distill_dir.mkdir(parents=True, exist_ok=True)
        fallback_init_calls: list[str] = []

        class _FallbackStubDistiller(Gemma4Distiller):
            def ensure_initialized(self) -> None:
                fallback_init_calls.append(self.backend)
                self.backend = "hf"
                self._initialized = True

            def generate_prompts(self, prompts, *, max_new_tokens=92, temperature=0.68, top_p=0.90):
                return [f"好的没问题，这是第{i + 1}条清晰自然的口语回复。" for i in range(len(prompts))]

        fb_dist = _FallbackStubDistiller("stub-gemma4", backend="vllm", batch_size=2)
        sample_trajs = [
            {
                "category": "magicdata_ramc_daily",
                "turns": [
                    {"user": "今晚吃什么比较清爽呀？", "assistant": "喝碗番茄蛋汤挺清爽。"},
                    {"user": "听着不错再配个拍黄瓜吧。", "assistant": "配拍黄瓜刚好解腻。"},
                ],
            }
        ]
        distilled_items = _distill_multi_turn_gemma4(
            sample_trajs,
            base_model="stub-gemma4",
            cache_path=local_distill_dir / "daily_chat_cache.json",
            distiller=fb_dist,
            mirror_cache_dir=mirror_dir,
        )
        assert fallback_init_calls == ["vllm"] and fb_dist.backend == "hf"
        assert len(distilled_items) == 1
        assert (mirror_dir / "daily_chat_cache.json").is_file()
        assert json.loads((mirror_dir / "daily_chat_cache.json").read_text(encoding="utf-8")) == json.loads(
            (local_distill_dir / "daily_chat_cache.json").read_text(encoding="utf-8")
        )

        bf_cache = _distill_barge_followups(
            [("煮鸡蛋怎么剥壳", "冷水下锅煮八分钟", "等一下先告诉我炒菜怎么控油")],
            fb_dist,
            local_distill_dir / "barge_followup_cache.json",
            mirror_cache_dir=mirror_dir,
        )
        assert "煮鸡蛋怎么剥壳||等一下先告诉我炒菜怎么控油" in bf_cache
        assert (mirror_dir / "barge_followup_cache.json").is_file()
        assert json.loads((mirror_dir / "barge_followup_cache.json").read_text(encoding="utf-8")) == bf_cache

        work_0b = td_p / "work_0b"
        out_dir = td_p / "out"
        out_dir.mkdir(parents=True, exist_ok=True)

        rep1 = ingest_magicdata_ramc(
            work_0b,
            max_daily_sessions=12,
            max_barge_items=8,
            audio_format="flac",
            offline_mock=True,
            seed=42,
        )
        assert rep1["daily_chat_sessions"] == 12, rep1
        assert rep1["ramc_barge_items"] == 8, rep1
        assert rep1["daily_hesitation_sessions"] >= 1, rep1
        assert not rep1["resumed_raw"], rep1
        mf1 = json.loads((work_0b / "ramc_raw_manifest.json").read_text(encoding="utf-8"))
        assert mf1["target_daily"] == 12 and mf1["target_barge"] == 8 and mf1["exhausted"] is False, mf1

        daily_items = [
            json.loads(ln)
            for ln in (work_0b / "daily_chat_items.jsonl").read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        barge_items = [
            json.loads(ln)
            for ln in (work_0b / "ramc_barge_items.jsonl").read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        assert len(daily_items) == 12 and len(barge_items) == 8
        has_hes_wavs = False
        for it in daily_items:
            for t in it["turns"]:
                assert t.get("wav_path") and (work_0b / t["wav_path"]).is_file(), t
                if t.get("hesitation_wav1") and t.get("hesitation_wav2"):
                    assert (work_0b / t["hesitation_wav1"]).is_file()
                    assert (work_0b / t["hesitation_wav2"]).is_file()
                    assert 0.65 <= float(t["hesitation_pause_sec"]) <= 1.65
                    has_hes_wavs = True
        assert has_hes_wavs, "Expected RAMC mock daily_chat_items to include hesitation wav pairs"
        for bi in barge_items:
            assert bi.get("id") and bi.get("question") and bi.get("answer")
            assert bi.get("wav_path") and (work_0b / bi["wav_path"]).is_file(), bi

        bank_idx_1 = json.loads((work_0b / "acoustic_bank" / "bank_index.json").read_text(encoding="utf-8"))
        assert len(bank_idx_1["backchannels"]) >= 4 and len(bank_idx_1["noises"]) >= 2

        rep2 = ingest_magicdata_ramc(
            work_0b,
            max_daily_sessions=12,
            max_barge_items=8,
            audio_format="flac",
            offline_mock=True,
            seed=42,
        )
        assert rep2["resumed_raw"] is True, rep2
        bank_idx_2 = json.loads((work_0b / "acoustic_bank" / "bank_index.json").read_text(encoding="utf-8"))
        assert len(bank_idx_2["backchannels"]) == len(bank_idx_1["backchannels"])
        assert len(bank_idx_2["noises"]) == len(bank_idx_1["noises"])

        class _ForbiddenTTSRenderer:
            def sample_session_voice(self, _rng):
                raise AssertionError("TTS sample_session_voice must never be called for real-wav RAMC items")

            def render_all(self, _specs):
                raise AssertionError("TTS render_all must never be called for real-wav RAMC items")

        bank = AcousticBank(work_0b)
        daily_sess, calib_daily, drop_tts = _materialize_daily_chat_sessions(
            daily_items,
            _ForbiddenTTSRenderer(),
            None,
            bank,
            out_dir,
            random.Random(42),
            duplex_base=True,
            id_prefix="ramc_daily",
            audio_format="flac",
            real_0b_dir=work_0b,
            workers=2,
        )
        assert len(daily_sess) == 12 and drop_tts == 0, (len(daily_sess), drop_tts)
        assert len(calib_daily) >= 1
        assert any(bool(s.get("hesitation_units")) for s in daily_sess)
        for row in daily_sess:
            assert row["session_wav"].endswith(".flac") and (out_dir / row["session_wav"]).is_file()
            ok_s, errs_s = validate_materialized_session(row, out_dir, check_audio=True, allow_mock_audio=False)
            assert ok_s, f"RAMC real-audio daily session failed strict validation: {errs_s}"

        rep3 = ingest_magicdata_ramc(
            work_0b,
            max_daily_sessions=20,
            max_barge_items=8,
            audio_format="flac",
            offline_mock=True,
            seed=42,
        )
        assert rep3["resumed_raw"] is False, rep3
        assert rep3["daily_chat_sessions"] == 20, rep3

        rep4 = ingest_magicdata_ramc(
            work_0b,
            max_daily_sessions=20,
            max_barge_items=8,
            audio_format="flac",
            offline_mock=True,
            seed=42,
        )
        assert rep4["resumed_raw"] is True, rep4
        assert rep4["daily_chat_sessions"] == 20, rep4

        mf4 = json.loads((work_0b / "ramc_raw_manifest.json").read_text(encoding="utf-8"))
        mf4["exhausted"] = True
        (work_0b / "ramc_raw_manifest.json").write_text(json.dumps(mf4, ensure_ascii=False), encoding="utf-8")
        rep5 = ingest_magicdata_ramc(
            work_0b,
            max_daily_sessions=30,
            max_barge_items=8,
            splits=("train", "dev"),
            audio_format="flac",
            offline_mock=True,
            seed=42,
        )
        assert rep5["resumed_raw"] is True and rep5["daily_chat_sessions"] == 20, rep5

        synth_dir = td_p / "ramc_parser_test"
        synth_dir.mkdir(parents=True, exist_ok=True)
        total_s = 30
        conv_wav = np.random.RandomState(7).randn(total_s * SR_16K).astype(np.float32) * 0.008

        def _place(st_s: float, en_s: float, tag: str) -> None:
            seg = synth_broadband_speech_proxy(tag, en_s - st_s, target_rms=0.085)
            s0 = int(round(st_s * SR_16K))
            s1 = min(len(conv_wav), s0 + len(seg))
            conv_wav[s0:s1] = seg[: s1 - s0]

        _place(2.0, 3.0, "u1a")
        _place(4.0, 5.2, "u1b")
        _place(6.0, 7.6, "p1")
        _place(8.2, 9.8, "u2")
        _place(10.5, 12.1, "p2")
        _place(14.0, 15.6, "ov_a")
        _place(15.0, 16.5, "ov_b")
        _place(18.0, 19.6, "barge1")
        _place(21.0, 21.5, "bc1")

        txt_p = synth_dir / "CTS-CN-F2F-TEST.txt"
        wav_p = synth_dir / "CTS-CN-F2F-TEST.wav"
        sf.write(str(wav_p), conv_wav, SR_16K, format="WAV", subtype="PCM_16")
        txt_lines = [
            "[0.000,1.500]\tG00000000\t无,无\t爱数智慧版权声明",
            "[2.000,3.000]\tG00000580\t男,普通话\t哎你知道周末",
            "[4.000,5.200]\tG00000580\t男,普通话\t咱们去哪儿逛逛好",
            "[6.000,7.600]\tG00000581\t女,普通话\t去江边吹吹风挺不错呀",
            "[8.200,9.800]\tG00000580\t男,普通话\t行那顺路还能吃顿热面",
            "[10.500,12.100]\tG00000581\t女,普通话\t好嘞就这么定下来吧",
            "[13.000,13.800]\tG00000580\t男,普通话\t[*]听不清[噪音]",
            "[14.000,15.600]\tG00000580\t男,普通话\t重叠说话应该被过滤掉",
            "[15.000,16.500]\tG00000581\t女,普通话\t对方同时开口也应该过滤",
            "[18.000,19.600]\tG00000580\t男,普通话\t等一下帮我换个轻松话题吧",
            "[21.000,21.500]\tG00000581\t女,普通话\t嗯嗯对",
            "[24.000,26.000]\tG00000000\t无,无\t",
        ]
        txt_p.write_text("\n".join(txt_lines) + "\n", encoding="utf-8")

        parsed_res = _slice_ramc_conversation_worker(
            ("test_conv", str(txt_p), str(wav_p), str(synth_dir), "flac", 3, 2, 10, False, 42)
        )
        assert len(parsed_res["daily"]) == 2, parsed_res
        d0_turns = parsed_res["daily"][0]["turns"]
        d1_turns = parsed_res["daily"][1]["turns"]
        assert len(d0_turns) == 2 and len(d1_turns) == 2
        assert d0_turns[0].get("hesitation_wav1") and d0_turns[0].get("hesitation_wav2"), d0_turns[0]
        assert 0.95 <= float(d0_turns[0]["hesitation_pause_sec"]) <= 1.05, d0_turns[0]
        assert d0_turns[0].get("partner_hint") == "去江边吹吹风挺不错呀"
        assert "partner_hint" not in d0_turns[1]
        assert d1_turns[0].get("partner_hint") == "行那顺路还能吃顿热面"
        assert "partner_hint" not in d1_turns[1]
        assert {t["user"] for t in d0_turns}.isdisjoint({t["user"] for t in d1_turns})
        assert any("换个轻松话题" in b["question"] for b in parsed_res["barge"]), parsed_res["barge"]
        assert not any("重叠说话" in b["question"] or "听不清" in b["question"] for b in parsed_res["barge"])
        assert len(parsed_res["backchannels"]) == 1 and parsed_res["backchannels"][0]["text"] == "嗯嗯对"
        assert len(parsed_res["noises"]) == 1

        ov_dir = td_p / "ramc_overlap_exact_test"
        ov_dir.mkdir(parents=True, exist_ok=True)
        ov_wav = np.random.RandomState(11).randn(26 * SR_16K).astype(np.float32) * 0.008

        def _place_ov(st_s: float, en_s: float, tag: str) -> None:
            seg = synth_broadband_speech_proxy(tag, en_s - st_s, target_rms=0.085)
            s0 = int(round(st_s * SR_16K))
            s1 = min(len(ov_wav), s0 + len(seg))
            ov_wav[s0:s1] = seg[: s1 - s0]

        _place_ov(2.0, 22.0, "long_span")
        _place_ov(3.0, 4.0, "short_gap")
        _place_ov(20.5, 21.5, "escaped_ov")
        _place_ov(23.0, 24.5, "clean_after")

        ov_txt_p = ov_dir / "CTS-CN-F2F-OVERLAP.txt"
        ov_wav_p = ov_dir / "CTS-CN-F2F-OVERLAP.wav"
        sf.write(str(ov_wav_p), ov_wav, SR_16K, format="WAV", subtype="PCM_16")
        ov_txt_lines = [
            "[2.000,22.000]\tG00000580\t男,普通话\t这是一段很长的发言用来覆盖后面二十秒左右区间",
            "[3.000,4.000]\tG00000580\t男,普通话\t短插句内容",
            "[20.500,21.500]\tG00000581\t女,普通话\t测试重叠逃逸应该过滤",
            "[23.000,24.500]\tG00000581\t女,普通话\t这条无重叠测试应该保留",
        ]
        ov_txt_p.write_text("\n".join(ov_txt_lines) + "\n", encoding="utf-8")
        parsed_ov = _slice_ramc_conversation_worker(
            ("ov_conv", str(ov_txt_p), str(ov_wav_p), str(ov_dir), "flac", 3, 2, 10, False, 42)
        )
        assert not any("重叠逃逸" in b["question"] for b in parsed_ov["barge"]), parsed_ov["barge"]
        assert any("无重叠测试应该保留" in b["question"] for b in parsed_ov["barge"]), parsed_ov["barge"]

    print("✅ RAMC ingestion, checkpoint/resume safety, overlap exactness & OOM-halving distiller tests PASSED!", flush=True)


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

    gate = run_private_boundary_self_test()
    assert gate["passed"] and gate["private_conditioning_violations"] == 0
    print(f"✅ PrivateSpeechMasker self-test: {gate}", flush=True)

    rng_mock = random.Random(42)
    for name, t in cat.tools.items():
        validate_schema(t["example"]["arguments"], t["parameters"], f"{name}.arguments")
        validate_schema(t["example"]["result"], t["returns"], f"{name}.result")
        hits = [h["name"] for h in cat.discover(t["description"], top_k=3)]
        assert name in hits, f"Discovery missed {name}: got {hits}"
        mock_q = _build_mock_discover_query(t, cat)
        assert not validate_discover_query(mock_q, t, cat), f"Invalid mock query for {name}: {mock_q!r}"
        mock_hits = [h["name"] for h in cat.discover(mock_q, top_k=3)]
        assert name in mock_hits, f"Mock query {mock_q!r} missed {name}: got {mock_hits}"
        mock_spec = {
            "spec_id": 0,
            "archetype": "discover_then_call",
            "primary_tool": name,
            "secondary_tool": None,
            "hot_tools": [],
            "personal_authorized": bool(t.get("requires_session_authorization")),
            "session_date": "2026-11-30",
            "style_hint": "",
        }
        sc = _synthesize_mock_script(mock_spec, cat, rng_mock)
        ok_sc, errs_sc = validate_tool_script(sc, cat, allowed_splits={t["split"]})
        assert ok_sc, f"Mock discover script failed validation for {name}: {errs_sc}"

    for short_q, exp_tool in [
        ("恢复日程", "calendar.restore"),
        ("改期日程", "calendar.update"),
        ("改日程", "calendar.update"),
        ("修改待办", "task.update"),
        ("改待办", "task.update"),
        ("恢复待办", "task.restore"),
        ("创建日程", "calendar.create"),
        ("加日程", "calendar.create"),
        ("加待办", "task.create"),
        ("删日程", "calendar.delete"),
        ("删待办", "task.delete"),
        ("充电枪", "charging.connector"),
        ("报销状态", "expense.status"),
        ("食堂菜单", "canteen.menu"),
        ("球队比赛", "sports.fixture"),
        ("花粉等级", "pollen.level"),
        ("停水时段", "water.outage"),
        ("无障碍", "venue.accessibility"),
        ("城市时差", "timezone.offset"),
    ]:
        short_hits = [h["name"] for h in cat.discover(short_q, top_k=3)]
        assert exp_tool in short_hits, f"Short query {short_q!r} missed {exp_tool}: got {short_hits}"
    print(f"✅ All {len(cat.tools)}/68 tools schema + description & spoken-intent Top-3 discovery recall PASSED!", flush=True)

    _run_adversarial_validator_tests(cat)
    _run_ramc_and_distiller_tests()

    from transformers import AutoTokenizer
    from transformers.models.gemma4.feature_extraction_gemma4 import Gemma4AudioFeatureExtractor

    fe = Gemma4AudioFeatureExtractor()
    try:
        tok = AutoTokenizer.from_pretrained("google/gemma-4-E2B-it", local_files_only=True)
    except Exception:
        tok = AutoTokenizer.from_pretrained("google/gemma-4-E2B-it")
    tids = resolve_duopra_token_ids(tok)
    boa_id, audio_soft_id, eoa_id = resolve_audio_special_ids(tok, SimpleNamespace())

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
        assert db_audit["audio_format"] == "flac", db_audit
        assert "uniqueness" in db_audit and "uniqueness" in db_dist, db_audit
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
            assert row["session_wav"].endswith(".flac") and (db_dir / row["session_wav"]).is_file(), row["session_wav"]
            assert "<unused6>" not in row["system_prompt"] and "tools.discover" not in row["system_prompt"]
            for u in row["units"]:
                assert u["obs"] == "" and "<unused6>" not in u["target"]
            ok_s, errs_s = validate_materialized_session(row, db_dir, check_audio=True, allow_mock_audio=False)
            assert ok_s, f"Stage-0.5 row failed strict allow_mock_audio=False: {errs_s}"
        n_u_db = _verify_gemma4_feature_extractor_alignment(fe, db_train_rows[0], db_dir)
        sft_db = encode_session_for_sft(
            db_train_rows[0], db_dir, tok, fe, tids, boa_id, audio_soft_id, eoa_id, include_speak_first=False
        )
        assert sft_db is not None
        assert tuple(sft_db["input_features"].shape) == (n_u_db, 147, 128), sft_db["input_features"].shape
        assert sft_db["input_ids"].shape == sft_db["labels"].shape == sft_db["kl_mask"].shape
        print(
            f"✅ Stage-0.5 Duplex-Base E2E PASSED! (sessions={db_dist['sessions']}, format=flac, "
            f"subsec_share={db_dist['subsecond_turn_take_share']}, lead_sil={db_dist['leading_silence_share']}, "
            f"idle={db_dist['idle_immunity_sessions']}, mel=({n_u_db}, 147, 128), sft_tokens={len(sft_db['input_ids'])})",
            flush=True,
        )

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
        assert audit["audio_format"] == "flac", audit
        assert "uniqueness_train" in audit, audit
        assert audit["ood_leakage_checks"]["train"]["leaks"] == 0
        assert audit["ood_leakage_checks"]["valid_id"]["leaks"] == 0
        assert audit["ood_leakage_checks"]["valid_ood"]["leaks"] == 0
        assert audit["private_speech_masker_violations"] == 0
        assert all(v == 0 for v in audit["dropped_on_audit"].values()), audit["dropped_on_audit"]
        assert 0.45 <= audit["tool_train_share"] <= 0.65, audit["tool_train_share"]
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
            assert s["session_wav"].endswith(".flac") and (out_dir / "final" / s["session_wav"]).is_file(), s["session_wav"]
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
