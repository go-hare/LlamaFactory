#!/usr/bin/env python3
"""Behavioral Verification Suite for Stage-0.5 Duplex-Base Protocol & Continuous Timeline Engine."""

from __future__ import annotations

import hashlib
import random
import sys
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import butter, lfilter

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
SCRIPTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(SCRIPTS_DIR))

from gemma4_duopra import (  # noqa: E402
    DUOPRA_TOKENS,
    LOOKBACK_SAMPLES,
    SR_16K,
    UNIT_SAMPLES,
    WINDOW_SAMPLES,
    AssistantBargeInTurn,
    AssistantSpeakTurn,
    DuopraCatalog,
    IdleSilenceTurn,
    UserHesitationTurn,
    UserUtteranceTurn,
    apply_utterance_acoustics,
    build_duopra_system_prompt,
    build_duplex_base_system_prompt,
    check_prompt_placeholder_trap,
    compile_continuous_session,
    default_registry_path,
    encode_duopra_text,
    format_delegate_call,
    is_mock_harmonic_tone,
    resolve_duopra_token_ids,
    sample_acoustic_profile,
    slice_lookback_windows,
    truncate_clean_spoken_sentences,
)
from dataset_validator import validate_materialized_session  # noqa: E402

REAL_AUDIO_DIR = Path("/Users/apple/work-py/hare-code/LlamaFactory/data/gemma4_route2_stage1/audios")
REAL_STAGE2_DIR = Path("/Users/apple/work-py/hare-code/LlamaFactory/data/gemma4_route2_stage2")
FALLBACK_REGISTRY = Path("/Users/apple/work-py/hare-code/duopra/backend/tools/registry.json")


def _resolve_registry_for_test() -> Path:
    try:
        return default_registry_path()
    except FileNotFoundError:
        if FALLBACK_REGISTRY.is_file():
            return FALLBACK_REGISTRY
        raise


def _synth_broadband_speech_like(dur_sec: float, seed: int = 0) -> np.ndarray:
    """Generate broadband time-varying formant speech proxy for timeline timing tests."""
    rng = np.random.RandomState(seed)
    n = max(320, int(round(dur_sec * SR_16K)))
    t = np.arange(n, dtype=np.float32) / float(SR_16K)
    f0_traj = 155.0 + 38.0 * np.sin(2.0 * np.pi * 2.1 * t) + 17.0 * np.cos(2.0 * np.pi * 3.7 * t)
    phase = 2.0 * np.pi * np.cumsum(f0_traj) / float(SR_16K)
    voiced = sum((0.45 / k) * np.sin(k * phase) for k in range(1, 14)).astype(np.float32)
    unvoiced = rng.randn(n).astype(np.float32) * 0.12
    b, a = butter(2, [180.0 / 8000.0, 3600.0 / 8000.0], btype="bandpass")
    shaped = lfilter(b, a, voiced + unvoiced).astype(np.float32)
    rms = float(np.sqrt(np.mean(shaped**2) + 1e-12))
    return (shaped * (0.08 / rms)).astype(np.float32)


def _legacy_synth_mock_speech(text: str, voice_id: str) -> np.ndarray:
    h = int(hashlib.md5(f"{voice_id}|{text}".encode("utf-8")).hexdigest()[:8], 16)
    rng = np.random.RandomState(h)
    dur = max(0.85, min(4.2, 0.16 * max(4, len(text))))
    n = int(round(dur * SR_16K))
    t = np.arange(n, dtype=np.float32) / float(SR_16K)
    f0 = 135.0 + (h % 110)
    sig = (
        0.52 * np.sin(2 * np.pi * f0 * t)
        + 0.28 * np.sin(2 * np.pi * 2 * f0 * t)
        + 0.18 * np.sin(2 * np.pi * 880.0 * t)
        + 0.02 * rng.randn(n).astype(np.float32)
    )
    env = 0.45 + 0.55 * (np.sin(2 * np.pi * 4.2 * t) ** 2)
    arr = (sig * env).astype(np.float32)
    return (arr * (0.085 / float(np.sqrt(np.mean(arr**2) + 1e-12)))).astype(np.float32)


def _legacy_synth_mock_wav(seed_text: str, dur_sec: float) -> np.ndarray:
    h = int(hashlib.md5(seed_text.encode("utf-8")).hexdigest()[:8], 16)
    rng = np.random.RandomState(h)
    n = max(int(0.3 * SR_16K), int(round(dur_sec * SR_16K)))
    t = np.arange(n, dtype=np.float32) / float(SR_16K)
    f0 = 145.0 + (h % 95)
    sig = 0.5 * np.sin(2 * np.pi * f0 * t) + 0.25 * np.sin(2 * np.pi * 2 * f0 * t) + 0.02 * rng.randn(n).astype(np.float32)
    env = 0.45 + 0.55 * (np.sin(2 * np.pi * 4.1 * t) ** 2)
    arr = (sig * env).astype(np.float32)
    return (arr * (0.08 / float(np.sqrt(np.mean(arr**2) + 1e-12)))).astype(np.float32)


def test_prompts_and_atomic_encoding() -> None:
    old_trap_1 = "1. 话轮控制：<unused2><unused1> 或 <unused3>口语内容（未说完以<unused4><unused1>结尾）；"
    old_trap_2 = "3. 静默行动通道：<unused6>单个完整JSON对象<unused7>。"
    old_trap_3 = "示例：<unused6>{\"op\":\"call\"}<unused7> 或 <unused3>spoken_words"

    e1 = check_prompt_placeholder_trap(old_trap_1)
    e2 = check_prompt_placeholder_trap(old_trap_2)
    e3 = check_prompt_placeholder_trap(old_trap_3)
    assert len(e1) >= 1 and any("<unused3>" in x for x in e1), e1
    assert len(e2) >= 1 and any("<unused6>" in x for x in e2), e2
    assert len(e3) >= 2, e3

    cat = DuopraCatalog(_resolve_registry_for_test())
    tools_json = cat.format_initial_tools_json(["weather.day"])
    sys_full = build_duopra_system_prompt(tools_json, session_date="2026-11-30", personal_authorized=False)
    sys_base = build_duplex_base_system_prompt(session_date="2026-11-30")

    assert check_prompt_placeholder_trap(sys_full) == []
    assert check_prompt_placeholder_trap(sys_base) == []
    assert sys_base.startswith("<|turn>system\n") and sys_base.endswith("<turn|>\n")
    assert "<unused6>" not in sys_base and "<unused7>" not in sys_base and "<backend>" not in sys_base
    assert "tools.discover" not in sys_base

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained("google/gemma-4-E2B-it", local_files_only=True)
    tids = resolve_duopra_token_ids(tok)
    assert tids.control_ids == {6, 7, 8, 9, 10, 11, 12, 13}

    ids_full = encode_duopra_text(tok, sys_full, tids)
    ids_base = encode_duopra_text(tok, sys_base, tids)
    assert {tids.unit_end, tids.listen, tids.speak, tids.chunk_eos, tids.turn_eos, tids.delegate_open, tids.delegate_close}.issubset(
        set(ids_full)
    )
    assert {tids.unit_end, tids.listen, tids.speak, tids.chunk_eos, tids.turn_eos}.issubset(set(ids_base))
    assert tids.delegate_open not in ids_base and tids.delegate_close not in ids_base
    print("✅ Test 1 PASSED: Zero placeholder traps & atomic token IDs 6..13 verified on Gemma-4 tokenizer.", flush=True)


def test_truncate_clean_spoken_sentences() -> None:
    s_multi = "今天杭州天气晴朗，最高二十二度。出门散步很舒服！不过明天可能会降温并且下起连绵小雨需要注意保暖。"
    out1 = truncate_clean_spoken_sentences(s_multi, max_chars=28)
    assert out1 == "今天杭州天气晴朗，最高二十二度。出门散步很舒服！", repr(out1)

    s_clause = "关于这个问题其实有好几个方面的原因，首先是空气湿度比较大的，其次是冷暖气流交汇导致局部降雨。"
    out2 = truncate_clean_spoken_sentences(s_clause, max_chars=31)
    assert len(out2) <= 31 and out2.endswith("。"), repr(out2)
    assert not any(out2[:-1].endswith(p) for p in ("的", "了", "和", "但", "如果", "因为", "所以")), repr(out2)
    assert out2 == "关于这个问题其实有好几个方面的原因，首先是空气湿度比较大。", repr(out2)

    s_word = "你可以直接查看 weatherForecastSystem 了解今天下午的气温和因为"
    out3 = truncate_clean_spoken_sentences(s_word, max_chars=22)
    assert len(out3) <= 22 and out3.endswith("。"), repr(out3)
    assert "weatherForecast" not in out3, f"Cut mid-word: {out3!r}"
    assert out3 == "你可以直接查看。", repr(out3)

    s_dangling = "**请注意**，明天出门记得带伞因为"
    out4 = truncate_clean_spoken_sentences(s_dangling, max_chars=58)
    assert out4 == "请注意，明天出门记得带伞。", repr(out4)
    print("✅ Test 2 PASSED: Clean sentence/clause truncation without mid-word cuts or dangling particles.", flush=True)


def test_lookback_window_t0_padding() -> None:
    rng = np.random.RandomState(7)
    quiet_wav = (rng.randn(2 * UNIT_SAMPLES).astype(np.float32) * 0.006)
    wins_reflect = slice_lookback_windows(quiet_wav, 2, zero_pad_t0=False)
    wins_zero = slice_lookback_windows(quiet_wav, 2, zero_pad_t0=True)
    assert len(wins_reflect) == 2 and all(w.shape == (WINDOW_SAMPLES,) and w.dtype == np.float32 for w in wins_reflect)
    assert float(np.max(np.abs(wins_zero[0][:LOOKBACK_SAMPLES]))) == 0.0
    assert float(np.sqrt(np.mean(wins_reflect[0][:LOOKBACK_SAMPLES] ** 2))) > 0.003
    assert np.isclose(wins_reflect[0][LOOKBACK_SAMPLES - 1], quiet_wav[0])

    loud_wav = _synth_broadband_speech_like(2.0, seed=11)
    assert float(np.sqrt(np.mean(loud_wav[:LOOKBACK_SAMPLES] ** 2))) > 0.05
    wins_loud_a = slice_lookback_windows(loud_wav, 2, zero_pad_t0=False)
    wins_loud_b = slice_lookback_windows(loud_wav, 2, zero_pad_t0=False)
    assert np.allclose(wins_loud_a[0], wins_loud_b[0])
    t0_floor_rms = float(np.sqrt(np.mean(wins_loud_a[0][:LOOKBACK_SAMPLES] ** 2)))
    assert abs(t0_floor_rms - 0.003) < 2e-4, f"Unexpected t0 floor rms: {t0_floor_rms}"
    print("✅ Test 2b PASSED: 1.48s lookback t=0 ambient reflection & deterministic 0.003 room floor verified.", flush=True)


def test_subsecond_turn_taking_law() -> None:
    rng = random.Random(101)
    prof = sample_acoustic_profile(rng, clean_prob=0.0)
    reply_txt = "好的没问题，今天杭州最高二十二度，下午很适合出门散步。"

    # Case A: User finishes at 1.22s, reaction_delay=0.35s -> t_spk=1.57s, rem=0.43s >= 0.35s -> unit 1 speaks!
    u_early = _synth_broadband_speech_like(1.22, seed=1)
    comp_a = compile_continuous_session(
        [
            UserUtteranceTurn(wav=u_early),
            AssistantSpeakTurn(spoken_text=reply_txt, reaction_delay_sec=0.35),
        ],
        prof,
        random.Random(202),
        leading_silence_sec=0.0,
        trailing_silence_sec=0.5,
    )
    assert len(comp_a.wav) == len(comp_a.units) * UNIT_SAMPLES
    assert comp_a.subsecond_turn_takes == 1, comp_a
    assert comp_a.units[0]["target"] == f"{DUOPRA_TOKENS['listen']}{DUOPRA_TOKENS['unit_end']}"
    assert comp_a.units[1]["target"].startswith(DUOPRA_TOKENS["speak"]), comp_a.units
    assert comp_a.units[1]["target"].endswith(f"{DUOPRA_TOKENS['chunk_eos']}{DUOPRA_TOKENS['unit_end']}")
    # Last speak unit must end with <|turn_eos|>
    speak_idxs_a = [i for i, u in enumerate(comp_a.units) if u["target"].startswith(DUOPRA_TOKENS["speak"])]
    assert comp_a.units[speak_idxs_a[-1]]["target"].endswith(f"{DUOPRA_TOKENS['turn_eos']}{DUOPRA_TOKENS['unit_end']}")

    # Case B: User finishes at 1.82s, reaction_delay=0.35s -> t_spk=2.17s, rem=-0.17s < 0.35s -> unit 1 listens, unit 2 speaks!
    u_late = _synth_broadband_speech_like(1.82, seed=2)
    comp_b = compile_continuous_session(
        [
            UserUtteranceTurn(wav=u_late),
            AssistantSpeakTurn(spoken_text=reply_txt, reaction_delay_sec=0.35),
        ],
        prof,
        random.Random(203),
        leading_silence_sec=0.0,
        trailing_silence_sec=0.5,
    )
    assert comp_b.subsecond_turn_takes == 0
    assert comp_b.units[0]["target"] == f"{DUOPRA_TOKENS['listen']}{DUOPRA_TOKENS['unit_end']}"
    assert comp_b.units[1]["target"] == f"{DUOPRA_TOKENS['listen']}{DUOPRA_TOKENS['unit_end']}"
    assert comp_b.units[2]["target"].startswith(DUOPRA_TOKENS["speak"])
    speak_idxs_b = [i for i, u in enumerate(comp_b.units) if u["target"].startswith(DUOPRA_TOKENS["speak"])]
    assert comp_b.units[speak_idxs_b[-1]]["target"].endswith(f"{DUOPRA_TOKENS['turn_eos']}{DUOPRA_TOKENS['unit_end']}")
    print("✅ Test 3 PASSED: Sub-second turn-taking law verified at 1.22s (unit 1 speaks) vs 1.82s (unit 2 speaks).", flush=True)


def test_overlapping_barge_in_and_strict_closure() -> None:
    rng = random.Random(303)
    prof = sample_acoustic_profile(rng, clean_prob=0.0)
    u_q = _synth_broadband_speech_like(1.75, seed=10)
    u_barge = _synth_broadband_speech_like(1.40, seed=11)

    barge_hook_seen: list[int] = []
    comp = compile_continuous_session(
        [
            UserUtteranceTurn(wav=u_q),
            AssistantBargeInTurn(
                spoken_text="今天上海白天是晴到多云的天气，最高温度二十四度，东南风两到三级非常适合外出。",
                barge_user_wav=u_barge,
                barge_after_chunks=1,
                barge_subsec_offset=0.35,
                reaction_delay_sec=0.40,
                on_barge_unit=lambda u: barge_hook_seen.append(u),
            ),
            AssistantSpeakTurn(
                spoken_text="好的没问题，那我先停下，您说想查哪个城市？",
                reaction_delay_sec=0.40,
            ),
        ],
        prof,
        random.Random(304),
        leading_silence_sec=0.0,
        trailing_silence_sec=0.8,
    )
    # u_q ends at 1.75s -> units 0, 1 listen; unit 2 speaks chunk 0; u_ov == 3
    u_ov = 3
    assert comp.barge_unit_idx == u_ov, (comp.barge_unit_idx, comp.units)
    assert barge_hook_seen == [u_ov]
    assert comp.units[2]["target"].endswith(f"{DUOPRA_TOKENS['chunk_eos']}{DUOPRA_TOKENS['unit_end']}")
    assert comp.units[u_ov]["target"] == f"{DUOPRA_TOKENS['listen']}{DUOPRA_TOKENS['unit_end']}"
    # Verify user barge audio actually overlaps unit u_ov [3.0s..4.0s]
    ov_rms = float(np.sqrt(np.mean(comp.wav[u_ov * UNIT_SAMPLES : (u_ov + 1) * UNIT_SAMPLES] ** 2)))
    assert ov_rms > prof.ambient_rms * 1.8, f"Expected user overlap energy in u_ov, got {ov_rms} vs {prof.ambient_rms}"

    # Verify subsequent AssistantSpeakTurn answers after barge ends and closes with <|turn_eos|>
    post_speak = [i for i in range(u_ov + 1, len(comp.units)) if comp.units[i]["target"].startswith(DUOPRA_TOKENS["speak"])]
    assert len(post_speak) >= 1
    assert comp.units[post_speak[-1]]["target"].endswith(f"{DUOPRA_TOKENS['turn_eos']}{DUOPRA_TOKENS['unit_end']}")

    # Also verify late sub-second barge-in (> 0.55s) speaks chunk on u_ov and yields on u_ov + 1
    comp_late = compile_continuous_session(
        [
            UserUtteranceTurn(wav=u_q),
            AssistantBargeInTurn(
                spoken_text="今天上海白天是晴到多云的天气，最高温度二十四度，东南风两到三级非常适合外出。",
                barge_user_wav=u_barge,
                barge_after_chunks=1,
                barge_subsec_offset=0.68,
                reaction_delay_sec=0.40,
            ),
        ],
        prof,
        random.Random(305),
        leading_silence_sec=0.0,
        trailing_silence_sec=0.5,
    )
    assert comp_late.units[3]["target"].startswith(DUOPRA_TOKENS["speak"])
    assert comp_late.barge_unit_idx == 4
    assert comp_late.units[4]["target"] == f"{DUOPRA_TOKENS['listen']}{DUOPRA_TOKENS['unit_end']}"

    # Verify tool action + wait_units > 0 passes dataset_validator Rule 6 & Rule 7
    act_s = format_delegate_call("weather.day", {"city": "杭州", "date": "2026-11-30"}, call_id="c1")
    comp_tool = compile_continuous_session(
        [
            UserUtteranceTurn(wav=u_q),
            AssistantSpeakTurn(
                spoken_text="好我马上帮您查。",
                action_str=act_s,
                on_action_unit=lambda _u: 1,
            ),
            AssistantSpeakTurn(spoken_text="查到了，杭州明天晴天二十一度。"),
        ],
        prof,
        random.Random(306),
    )
    with tempfile.TemporaryDirectory(prefix="duopra_tl_val_") as td:
        td_p = Path(td)
        sf.write(str(td_p / "sess.wav"), comp_tool.wav, SR_16K)
        ok, errs = validate_materialized_session(
            {
                "id": "tl_tool_test",
                "system_prompt": build_duplex_base_system_prompt(),
                "session_wav": "sess.wav",
                "units": comp_tool.units,
            },
            td_p,
        )
        assert ok, f"validate_materialized_session failed: {errs}"
    print("✅ Test 4 PASSED: Mid-second overlapping barge-in (<=0.55 & >0.55) + strict closure + Rule 6/7 validator.", flush=True)


def test_hesitation_and_idle_silence() -> None:
    rng = random.Random(404)
    prof = sample_acoustic_profile(rng, clean_prob=0.0)
    w1 = _synth_broadband_speech_like(1.15, seed=21)
    w2 = _synth_broadband_speech_like(1.30, seed=22)

    comp_h = compile_continuous_session(
        [
            UserHesitationTurn(wav_part1=w1, pause_sec=1.45, wav_part2=w2),
            AssistantSpeakTurn(spoken_text="好的，我已经帮您记下来了。", reaction_delay_sec=0.45),
        ],
        prof,
        random.Random(405),
        leading_silence_sec=0.0,
        trailing_silence_sec=0.6,
    )
    assert len(comp_h.hesitation_units) >= 1, comp_h.hesitation_units
    first_speak = next(i for i, u in enumerate(comp_h.units) if u["target"].startswith(DUOPRA_TOKENS["speak"]))
    for hu in comp_h.hesitation_units:
        assert hu < first_speak
        assert comp_h.units[hu]["target"] == f"{DUOPRA_TOKENS['listen']}{DUOPRA_TOKENS['unit_end']}"
    # Zero premature <|speak|> before wav_part2 finishes (~3.90s -> unit >= 3)
    assert first_speak >= 3, (first_speak, comp_h.units)

    comp_idle = compile_continuous_session(
        [IdleSilenceTurn(duration_sec=8.0, add_transients=True)],
        prof,
        random.Random(406),
        leading_silence_sec=0.0,
        trailing_silence_sec=0.0,
    )
    assert len(comp_idle.units) == 8 and len(comp_idle.wav) == 8 * UNIT_SAMPLES
    assert all(u["target"] == f"{DUOPRA_TOKENS['listen']}{DUOPRA_TOKENS['unit_end']}" for u in comp_idle.units)
    idle_rms = float(np.sqrt(np.mean(comp_idle.wav**2)))
    assert 0.001 < idle_rms < 0.05, idle_rms
    print("✅ Test 5 & 6 PASSED: UserHesitationTurn holds <|listen|> across pause; 8s IdleSilenceTurn 100% <|listen|>.", flush=True)


def test_mock_harmonic_tone_detector() -> None:
    # 1. Mock harmonic tones & dead zero WAVs -> True
    assert is_mock_harmonic_tone(np.zeros(UNIT_SAMPLES, dtype=np.float32))
    for i in range(12):
        ms = _legacy_synth_mock_speech(f"测试模拟语音第{i}句", f"voice_{i}")
        mw = _legacy_synth_mock_wav(f"mock_seed_{i}", 0.9)
        assert is_mock_harmonic_tone(ms), f"Failed on mock_speech {i}"
        assert is_mock_harmonic_tone(mw), f"Failed on mock_wav {i}"
        prof = sample_acoustic_profile(random.Random(500 + i), clean_prob=0.0)
        ms_rir = apply_utterance_acoustics(ms, prof, random.Random(600 + i))
        assert is_mock_harmonic_tone(ms_rir), f"Failed on RIR-convolved mock_speech {i}"

    # 2. Room noise & broadband speech proxy -> False
    np_rng = np.random.RandomState(99)
    white = (np_rng.randn(2 * UNIT_SAMPLES).astype(np.float32) * 0.015)
    b, a = butter(1, 750.0 / 8000.0, btype="lowpass")
    pink = lfilter(b, a, white).astype(np.float32)
    assert not is_mock_harmonic_tone(white)
    assert not is_mock_harmonic_tone(pink)
    assert not is_mock_harmonic_tone(_synth_broadband_speech_like(1.5, seed=77))

    # 3. Real speech clips on disk -> False
    checked_real = 0
    if REAL_AUDIO_DIR.is_dir():
        real_files = [
            p
            for p in sorted(REAL_AUDIO_DIR.iterdir())
            if p.suffix in (".flac", ".wav") and p.name.startswith(("B1_daily", "B2_real", "C2_tool", "A3_barge"))
        ]
        for rf in real_files[:120]:
            w, sr = sf.read(str(rf), dtype="float32")
            if float(np.sqrt(np.mean((w - np.mean(w)) ** 2))) < 1e-3:
                continue
            assert not is_mock_harmonic_tone(w, sr=sr), f"False positive on real clip {rf.name}"
            prof = sample_acoustic_profile(random.Random(checked_real), clean_prob=0.0)
            w_rir = apply_utterance_acoustics(w, prof, random.Random(checked_real + 1000))
            assert not is_mock_harmonic_tone(w_rir, sr=SR_16K), f"False positive on RIR real clip {rf.name}"
            checked_real += 1

    if REAL_STAGE2_DIR.is_dir():
        for wf in sorted(REAL_STAGE2_DIR.glob("*.wav")):
            w, sr = sf.read(str(wf), dtype="float32")
            if float(np.sqrt(np.mean((w - np.mean(w)) ** 2))) >= 1e-3:
                assert not is_mock_harmonic_tone(w, sr=sr), f"False positive on {wf.name}"
                checked_real += 1

    assert checked_real >= 50, f"Expected >=50 real audio files checked, got {checked_real}"
    print(f"✅ Test 7 PASSED: is_mock_harmonic_tone caught 100% mock/zero WAVs and 0/{checked_real} real speech clips.", flush=True)


def main() -> None:
    test_prompts_and_atomic_encoding()
    test_truncate_clean_spoken_sentences()
    test_lookback_window_t0_padding()
    test_subsecond_turn_taking_law()
    test_overlapping_barge_in_and_strict_closure()
    test_hesitation_and_idle_silence()
    test_mock_harmonic_tone_detector()
    print("\n🎉 ALL Stage-0.5 Protocol & Continuous Timeline Behavioral Tests PASSED!", flush=True)


if __name__ == "__main__":
    main()
