"""Continuous-Millisecond Acoustic Timeline & Room Physics Engine for Gemma-4 Full-Duplex.

Single owner for:
  - Room impulse response (RIR) synthesis & far-field/MacBook utterance acoustics,
  - Deterministic mock sine-comb / zero-audio detector (`is_mock_harmonic_tone`),
  - Continuous floating-point sample timeline (`compile_continuous_session`) with:
      * Sub-second turn-taking law (`rem >= 0.35s` emits `<|speak|>` on `u_end` itself),
      * Overlapping mid-second user barge-in + reverberant speaker echo bleed,
      * Mid-utterance user hesitation holding (`hesitation_units` stay `<|listen|>`),
      * Idle room silence with soft non-speech transients (`100%` `<|listen|>`),
      * Strict `<|turn_eos|>` (`<unused5><unused1>`) closure & causal sandbox hooks.
"""

from __future__ import annotations

import math
import random
import re
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from scipy.signal import butter, fftconvolve, lfilter

from .protocol import DUOPRA_TOKENS, SR_16K, UNIT_SAMPLES, sanitize_spoken_text

U_END = DUOPRA_TOKENS["unit_end"]
T_LISTEN = DUOPRA_TOKENS["listen"]
T_SPEAK = DUOPRA_TOKENS["speak"]
T_CHUNK = DUOPRA_TOKENS["chunk_eos"]
T_TURN = DUOPRA_TOKENS["turn_eos"]


@dataclass(frozen=True)
class AcousticProfile:
    room_rt60: float
    wet_mix: float
    highpass_hz: float
    lowpass_hz: float
    speech_rms: float
    ambient_rms: float
    snr_db: float
    echo_gain: float


@dataclass(frozen=True)
class IdleSilenceTurn:
    duration_sec: float
    add_transients: bool = True


@dataclass(frozen=True)
class UserUtteranceTurn:
    wav: np.ndarray
    gap_before_sec: float = 0.0
    on_start: Optional[Callable[[int], None]] = None


@dataclass(frozen=True)
class UserHesitationTurn:
    wav_part1: np.ndarray
    pause_sec: float
    wav_part2: np.ndarray
    gap_before_sec: float = 0.0


@dataclass(frozen=True)
class AssistantSpeakTurn:
    spoken_text: str
    reaction_delay_sec: float = 0.42
    action_str: str = ""
    on_action_unit: Optional[Callable[[int], int]] = None
    overlay_backchannel_prob: float = 0.22


@dataclass(frozen=True)
class AssistantBargeInTurn:
    spoken_text: str
    barge_user_wav: np.ndarray
    barge_after_chunks: int = 1
    barge_subsec_offset: float = 0.36
    reaction_delay_sec: float = 0.42
    on_barge_unit: Optional[Callable[[int], None]] = None


TimelineTurnItem = Union[
    IdleSilenceTurn,
    UserUtteranceTurn,
    UserHesitationTurn,
    AssistantSpeakTurn,
    AssistantBargeInTurn,
]


@dataclass
class CompiledTimeline:
    wav: np.ndarray
    units: List[Dict[str, str]]
    hesitation_units: List[int]
    barge_unit_idx: Optional[int]
    leading_silence_sec: float
    trailing_silence_sec: float
    subsecond_turn_takes: int
    turn_take_delays_sec: List[float]


def sample_acoustic_profile(rng: random.Random, *, clean_prob: float = 0.15) -> AcousticProfile:
    """Sample realistic MacBook / desktop far-field or clean close-talk acoustic profile."""
    if rng.random() < clean_prob:
        speech_rms = rng.uniform(0.055, 0.135)
        ambient_rms = min(rng.uniform(0.004, 0.0065), 0.22 * speech_rms)
        return AcousticProfile(
            room_rt60=rng.uniform(0.10, 0.16),
            wet_mix=0.0,
            highpass_hz=rng.uniform(70.0, 90.0),
            lowpass_hz=rng.uniform(6800.0, 7400.0),
            speech_rms=speech_rms,
            ambient_rms=ambient_rms,
            snr_db=rng.uniform(25.0, 30.0),
            echo_gain=rng.uniform(0.03, 0.045),
        )

    speech_rms = rng.uniform(0.032, 0.145)
    ambient_rms = min(rng.uniform(0.004, 0.022), 0.22 * speech_rms)
    return AcousticProfile(
        room_rt60=rng.uniform(0.10, 0.52),
        wet_mix=rng.uniform(0.12, 0.42),
        highpass_hz=rng.uniform(70.0, 130.0),
        lowpass_hz=rng.uniform(5500.0, 7400.0),
        speech_rms=speech_rms,
        ambient_rms=ambient_rms,
        snr_db=rng.uniform(14.0, 30.0),
        echo_gain=rng.uniform(0.03, 0.09),
    )


def synthesize_room_rir(
    rt60: float,
    sr: int = SR_16K,
    rng: Optional[random.Random] = None,
) -> np.ndarray:
    """Synthesize unit-energy room impulse response (direct + 5-8 early reflections + velvet tail)."""
    r = rng if rng is not None else random.Random(0)
    rt60_c = max(0.05, float(rt60))
    rir_len = max(int(round(0.06 * sr)), int(round(min(rt60_c * 1.05, 0.75) * sr)))
    rir = np.zeros(rir_len, dtype=np.float32)
    rir[0] = 1.0

    decay_rate = 6.907755 / rt60_c  # -60 dB at t = rt60
    early_lo = max(1, int(round(0.008 * sr)))
    early_hi = min(rir_len - 1, max(early_lo + 1, int(round(0.045 * sr))))
    n_early = r.randint(5, 8)
    for _ in range(n_early):
        delay = r.randint(early_lo, early_hi)
        sign = -1.0 if r.random() < 0.5 else 1.0
        amp = r.uniform(0.18, 0.46) * math.exp(-decay_rate * (delay / float(sr)))
        rir[delay] += float(sign * amp)

    tail_start = min(rir_len, int(round(0.045 * sr)))
    grid = max(4, int(round(sr / 2200.0)))
    np_rng = np.random.RandomState(r.randint(0, 2**31 - 1))
    for k in range(tail_start, rir_len, grid):
        span = min(grid, rir_len - k)
        idx = k + int(np_rng.randint(0, span))
        sign = -1.0 if float(np_rng.rand()) < 0.5 else 1.0
        env = 0.085 * math.exp(-decay_rate * (idx / float(sr)))
        rir[idx] += float(sign * env)

    norm = float(np.sqrt(np.sum(rir**2) + 1e-12))
    return (rir / norm).astype(np.float32)


def _active_speech_rms(wav: np.ndarray, sr: int = SR_16K) -> float:
    frame = max(64, int(round(0.02 * sr)))
    if len(wav) < frame:
        return float(np.sqrt(np.mean(wav**2) + 1e-12))
    n_fr = len(wav) // frame
    trimmed = wav[: n_fr * frame].reshape(n_fr, frame)
    fr_rms = np.sqrt(np.mean(trimmed**2, axis=1) + 1e-12)
    peak = float(np.max(fr_rms))
    if peak < 1e-6:
        return float(np.sqrt(np.mean(wav**2) + 1e-12))
    mask = fr_rms >= (0.15 * peak)
    if not np.any(mask):
        return float(np.sqrt(np.mean(wav**2) + 1e-12))
    return float(np.sqrt(np.mean(trimmed[mask] ** 2) + 1e-12))


def apply_utterance_acoustics(
    wav: np.ndarray,
    profile: AcousticProfile,
    rng: random.Random,
) -> np.ndarray:
    """Apply room RIR, Butterworth high-pass/low-pass EQ, and active-RMS normalization."""
    arr = np.asarray(wav, dtype=np.float32)
    if arr.ndim > 1:
        arr = arr.mean(axis=-1)
    if len(arr) == 0:
        return arr.astype(np.float32)
    if float(np.sqrt(np.mean(arr**2))) < 1e-6:
        return np.zeros_like(arr, dtype=np.float32)

    out = arr.astype(np.float32, copy=True)
    if profile.wet_mix > 0.0 and profile.room_rt60 > 0.0:
        rir = synthesize_room_rir(profile.room_rt60, sr=SR_16K, rng=rng)
        rir_rev = rir.copy()
        rir_rev[0] = 0.0
        rev_norm = float(np.sqrt(np.sum(rir_rev**2) + 1e-12))
        if rev_norm > 1e-6:
            rir_rev = rir_rev / rev_norm
        wet = fftconvolve(out, rir_rev, mode="full")[: len(out)].astype(np.float32)
        w = float(np.clip(profile.wet_mix, 0.0, 0.85))
        out = (1.0 - w) * out + w * wet

    nyq = 0.5 * float(SR_16K)
    if 15.0 < profile.highpass_hz < (nyq - 100.0):
        b_hp, a_hp = butter(1, profile.highpass_hz / nyq, btype="highpass")
        out = lfilter(b_hp, a_hp, out).astype(np.float32)
    if 400.0 < profile.lowpass_hz < (nyq - 50.0):
        b_lp, a_lp = butter(1, profile.lowpass_hz / nyq, btype="lowpass")
        out = lfilter(b_lp, a_lp, out).astype(np.float32)

    act_rms = _active_speech_rms(out, sr=SR_16K)
    if act_rms > 1e-6 and profile.speech_rms > 0.0:
        out = out * (float(profile.speech_rms) / act_rms)
    return np.clip(out, -0.95, 0.95).astype(np.float32)


def is_mock_harmonic_tone(wav: np.ndarray, sr: int = SR_16K) -> bool:
    """Return True on `_synth_mock_speech`/`_synth_mock_wav` stationary sine combs and dead zero WAVs."""
    arr = np.asarray(wav, dtype=np.float32)
    if arr.ndim > 1:
        arr = arr.mean(axis=-1)
    if len(arr) == 0 or not np.isfinite(arr).all():
        return True
    arr = arr - float(np.mean(arr))
    rms = float(np.sqrt(np.mean(arr**2)))
    if rms < 1e-5:
        return True
    if len(arr) < int(0.22 * sr):
        return False

    win_len = min(len(arr), int(0.24 * sr))
    hop = max(1, int(0.05 * sr))
    win = np.hanning(win_len).astype(np.float32)
    freqs = np.fft.rfftfreq(win_len, d=1.0 / float(sr))
    band_mask = (freqs >= 85.0) & (freqs <= 4500.0)
    f0_mask = (freqs >= 110.0) & (freqs <= 1200.0)
    f0_freqs = freqs[f0_mask]

    frames: List[Tuple[float, np.ndarray]] = []
    for st in range(0, len(arr) - win_len + 1, hop):
        seg = arr[st : st + win_len]
        frames.append((float(np.sqrt(np.mean(seg**2))), seg))
    if not frames:
        return False

    peak_r = max(r for r, _ in frames)
    active = [seg for r, seg in frames if r >= 0.25 * peak_r]
    if len(active) < 2:
        return False

    top_ratios: List[float] = []
    flatnesses: List[float] = []
    dom_freqs: List[float] = []
    f0_shares: List[float] = []
    specs: List[np.ndarray] = []

    for seg in active:
        full_p = np.abs(np.fft.rfft(seg * win)) ** 2
        p = full_p[band_mask]
        tot = float(np.sum(p))
        if tot <= 1e-12:
            continue
        p_f0 = full_p[f0_mask]
        f0_shares.append(float(np.sum(p_f0)) / tot)
        if len(p_f0) > 0:
            dom_freqs.append(float(f0_freqs[int(np.argmax(p_f0))]))
        top_ratios.append(float(np.sum(np.sort(p)[-12:])) / tot)
        specs.append(p / tot)
        geom = float(np.exp(np.mean(np.log(p + 1e-18))))
        arith = float(np.mean(p) + 1e-18)
        flatnesses.append(geom / arith)

    if len(specs) < 2 or not dom_freqs:
        return False

    med_top = float(np.median(top_ratios))
    med_flat = float(np.median(flatnesses))
    med_f0_share = float(np.median(f0_shares))
    f0_std_hz = float(np.std(dom_freqs))
    half = len(specs) // 2
    half_l1 = float(np.sum(np.abs(np.mean(specs[:half], axis=0) - np.mean(specs[half:], axis=0))))

    return bool(
        med_top > 0.68
        and med_flat < 0.025
        and med_f0_share > 0.25
        and f0_std_hz < 1.5
        and half_l1 < 0.09
    )


def _split_timeline_spoken_chunks(
    text: str,
    *,
    max_chars_per_sec: int = 16,
    first_chunk_max_chars: Optional[int] = None,
) -> List[str]:
    """Split sanitized Chinese spoken text into natural ~1.0s chunks (`<= 22` chars)."""
    clean = sanitize_spoken_text(text)
    if not clean:
        return []

    first_piece: Optional[str] = None
    rest = clean
    if first_chunk_max_chars is not None and len(clean) > first_chunk_max_chars:
        budget = max(3, min(22, int(first_chunk_max_chars)))
        punct_hits = [m.end() for m in re.finditer(r"[，。！？、；,!?]", clean[:budget]) if m.end() >= 3]
        if punct_hits:
            cut = punct_hits[-1]
        else:
            cut = budget
            if cut < len(clean) and clean[cut - 1].isascii() and clean[cut - 1].isalnum() and clean[cut].isascii() and clean[cut].isalnum():
                while cut > 3 and clean[cut - 1].isascii() and clean[cut - 1].isalnum():
                    cut -= 1
        first_piece = clean[:cut].strip()
        rest = clean[cut:].strip()

    chunks: List[str] = []
    if first_piece:
        chunks.append(first_piece)
    if not rest:
        return chunks

    if len(rest) <= max_chars_per_sec + 2:
        chunks.append(rest)
        return chunks

    parts = [p for p in re.split(r"(?<=[，。！？、；,!?])", rest) if p.strip()]
    grouped: List[str] = []
    cur = ""
    for p in parts:
        if not cur or len(cur) + len(p) <= max_chars_per_sec + 2:
            cur += p
        else:
            grouped.append(cur)
            cur = p
    if cur:
        grouped.append(cur)

    for c in grouped:
        rem_c = c
        while len(rem_c) > 22:
            cut = max_chars_per_sec
            if cut < len(rem_c) and rem_c[cut - 1].isascii() and rem_c[cut - 1].isalnum() and rem_c[cut].isascii() and rem_c[cut].isalnum():
                while cut > 4 and rem_c[cut - 1].isascii() and rem_c[cut - 1].isalnum():
                    cut -= 1
            chunks.append(rem_c[:cut])
            rem_c = rem_c[cut:]
        if rem_c:
            chunks.append(rem_c)
    return chunks


def _apply_tiny_edge_fade(wav: np.ndarray, fade_samples: int = 80) -> np.ndarray:
    if len(wav) < 2 * fade_samples or fade_samples <= 1:
        return wav
    out = wav.copy()
    ramp = np.linspace(0.0, 1.0, fade_samples, dtype=np.float32)
    out[:fade_samples] *= ramp
    out[-fade_samples:] *= ramp[::-1]
    return out


def _build_continuous_ambient_bed(
    total_samples: int,
    profile: AcousticProfile,
    rng: random.Random,
    ambient_clips: Sequence[np.ndarray],
) -> np.ndarray:
    if total_samples <= 0:
        return np.zeros(0, dtype=np.float32)

    np_rng = np.random.RandomState(rng.randint(0, 2**31 - 1))
    white = np_rng.randn(total_samples).astype(np.float32)
    nyq = 0.5 * float(SR_16K)
    b_lp, a_lp = butter(1, 850.0 / nyq, btype="lowpass")
    b_hp, a_hp = butter(1, 45.0 / nyq, btype="highpass")
    room_floor = lfilter(b_hp, a_hp, lfilter(b_lp, a_lp, white)).astype(np.float32)

    valid_clips = [
        (np.asarray(c, dtype=np.float32).mean(axis=-1) if np.asarray(c).ndim > 1 else np.asarray(c, dtype=np.float32))
        for c in ambient_clips
        if len(c) >= 1600
    ]
    if valid_clips:
        stitched = np.zeros(total_samples, dtype=np.float32)
        xfade = min(800, total_samples // 8)
        pos = 0
        while pos < total_samples:
            clip = valid_clips[rng.randrange(len(valid_clips))].copy()
            c_rms = float(np.sqrt(np.mean(clip**2) + 1e-12))
            if c_rms > 1e-6:
                clip = clip / c_rms
            take = min(len(clip), total_samples - pos)
            seg = clip[:take]
            if pos > 0 and xfade > 1 and take > xfade and pos >= xfade:
                alpha = np.linspace(0.0, 1.0, xfade, dtype=np.float32)
                stitched[pos - xfade : pos] = stitched[pos - xfade : pos] * (1.0 - alpha) + seg[:xfade] * alpha
                stitched[pos : pos + take - xfade] = seg[xfade:]
                pos += take - xfade
            else:
                stitched[pos : pos + take] = seg
                pos += take
        bed = 0.72 * stitched + 0.28 * (room_floor / float(np.sqrt(np.mean(room_floor**2) + 1e-12)))
    else:
        bed = room_floor

    b_rms = float(np.sqrt(np.mean(bed**2) + 1e-12))
    target_rms = max(1e-4, float(profile.ambient_rms))
    if b_rms > 1e-8:
        bed = bed * (target_rms / b_rms)
    return bed.astype(np.float32)


def _synthesize_soft_transient(rng: random.Random, ambient_rms: float) -> np.ndarray:
    """Synthesize a soft non-speech room transient (desk tap, paper rustle, mic puff)."""
    dur_s = rng.uniform(0.025, 0.085)
    n = max(160, int(round(dur_s * SR_16K)))
    np_rng = np.random.RandomState(rng.randint(0, 2**31 - 1))
    noise = np_rng.randn(n).astype(np.float32)
    nyq = 0.5 * float(SR_16K)
    cutoff = rng.uniform(350.0, 2600.0)
    b, a = butter(1, cutoff / nyq, btype="lowpass")
    shaped = lfilter(b, a, noise).astype(np.float32)
    t = np.linspace(0.0, 1.0, n, dtype=np.float32)
    env = np.exp(-5.0 * t) * np.sin(np.pi * np.minimum(1.0, t * 8.0))
    burst = shaped * env
    b_rms = float(np.sqrt(np.mean(burst**2) + 1e-12))
    target = min(0.045, max(0.0025, ambient_rms * rng.uniform(1.6, 3.2)))
    if b_rms > 1e-8:
        burst = burst * (target / b_rms)
    return burst.astype(np.float32)


def _synthesize_echo_proxy(
    duration_sec: float,
    profile: AcousticProfile,
    rng: random.Random,
) -> np.ndarray:
    """Synthesize attenuated reverberant assistant speaker bleed prior to barge-in cutoff."""
    n = max(320, int(round(duration_sec * SR_16K)))
    np_rng = np.random.RandomState(rng.randint(0, 2**31 - 1))
    exc = np_rng.randn(n).astype(np.float32)
    nyq = 0.5 * float(SR_16K)
    b_bp, a_bp = butter(2, [220.0 / nyq, 2900.0 / nyq], btype="bandpass")
    murmur = lfilter(b_bp, a_bp, exc).astype(np.float32)
    t = np.arange(n, dtype=np.float32) / float(SR_16K)
    syl_env = 0.35 + 0.65 * (np.sin(2.0 * np.pi * rng.uniform(3.4, 5.1) * t + rng.uniform(0.0, 3.14)) ** 2)
    murmur = murmur * syl_env.astype(np.float32)
    rir = synthesize_room_rir(max(0.16, profile.room_rt60), sr=SR_16K, rng=rng)
    rev = fftconvolve(murmur, rir, mode="full")[:n].astype(np.float32)
    fade_out = min(n // 2, int(round(0.12 * SR_16K)))
    if fade_out > 4:
        rev[-fade_out:] *= np.linspace(1.0, 0.0, fade_out, dtype=np.float32)
    target_rms = max(0.0, float(profile.speech_rms) * float(profile.echo_gain))
    cur_rms = float(np.sqrt(np.mean(rev**2) + 1e-12))
    if cur_rms > 1e-8 and target_rms > 0.0:
        rev = rev * (target_rms / cur_rms)
    return _apply_tiny_edge_fade(rev, fade_samples=64)


def compile_continuous_session(
    turns: Sequence[TimelineTurnItem],
    profile: AcousticProfile,
    rng: random.Random,
    *,
    ambient_clips: Sequence[np.ndarray] = (),
    backchannel_clips: Sequence[np.ndarray] = (),
    obs_provider: Optional[Callable[[int], str]] = None,
    leading_silence_sec: float = 1.2,
    trailing_silence_sec: float = 1.2,
    apply_acoustics: bool = True,
) -> CompiledTimeline:
    """Compile high-level duplex turn specs onto a continuous 16kHz sample timeline & 1.0s unit grid."""
    lead_s = max(0.0, float(leading_silence_sec))
    trail_s = max(0.0, float(trailing_silence_sec))
    cursor_sec: float = lead_s
    last_user_end_sec: Optional[float] = None
    min_speak_unit: int = 0

    units: List[Dict[str, str]] = []
    hesitation_units: List[int] = []
    barge_unit_idx: Optional[int] = None
    subsecond_turn_takes: int = 0
    turn_take_delays_sec: List[float] = []

    overlays: List[Tuple[float, np.ndarray]] = []
    idle_spans: List[Tuple[float, float, bool]] = []

    def _emit_unit(target: str, pre_obs_hook: Optional[Callable[[int], None]] = None) -> int:
        u_idx = len(units)
        if pre_obs_hook is not None:
            pre_obs_hook(u_idx)
        obs_s = obs_provider(u_idx) if obs_provider is not None else ""
        units.append({"obs": obs_s, "target": target})
        return u_idx

    def _flush_listen_until(target_unit_idx: int) -> None:
        while len(units) < target_unit_idx:
            _emit_unit(f"{T_LISTEN}{U_END}")

    def _prep_user_wav(raw_wav: np.ndarray) -> np.ndarray:
        arr = np.asarray(raw_wav, dtype=np.float32)
        if arr.ndim > 1:
            arr = arr.mean(axis=-1)
        if apply_acoustics:
            arr = apply_utterance_acoustics(arr, profile, rng)
        return _apply_tiny_edge_fade(arr, fade_samples=64)

    def _resolve_assistant_start(reaction_delay_sec: float) -> Tuple[int, Optional[int]]:
        nonlocal subsecond_turn_takes, last_user_end_sec
        delay = max(0.0, float(reaction_delay_sec))
        if last_user_end_sec is not None:
            t_end = last_user_end_sec
            t_spk = t_end + delay
            u_end = int(math.floor(max(0.0, t_end - 1e-9)))
            rem = (float(u_end) + 1.0) - t_spk
            if rem >= 0.35 and u_end >= len(units) and u_end >= min_speak_unit:
                _flush_listen_until(u_end)
                first_max = max(3, min(14, int(round(16.0 * rem))))
                subsecond_turn_takes += 1
                turn_take_delays_sec.append(round(t_spk - t_end, 4))
                last_user_end_sec = None
                return u_end, first_max

            u_start = max(u_end + 1, int(math.floor(t_spk)), len(units), min_speak_unit)
            _flush_listen_until(u_start)
            turn_take_delays_sec.append(round(max(t_spk, float(u_start)) - t_end, 4))
            last_user_end_sec = None
            return u_start, None

        u_start = max(len(units), min_speak_unit, int(math.ceil(cursor_sec - 1e-9)))
        _flush_listen_until(u_start)
        return u_start, None

    for turn in turns:
        if isinstance(turn, IdleSilenceTurn):
            dur = max(0.0, float(turn.duration_sec))
            idle_spans.append((cursor_sec, cursor_sec + dur, bool(turn.add_transients)))
            cursor_sec += dur
            last_user_end_sec = None
            min_speak_unit = max(min_speak_unit, int(math.ceil(cursor_sec - 1e-9)))
            continue

        if isinstance(turn, UserUtteranceTurn):
            cursor_sec += max(0.0, float(turn.gap_before_sec))
            u_user_start = max(len(units), int(math.floor(cursor_sec + 1e-9)))
            _flush_listen_until(u_user_start)
            if turn.on_start is not None:
                _emit_unit(f"{T_LISTEN}{U_END}", pre_obs_hook=turn.on_start)
            w_u = _prep_user_wav(turn.wav)
            t_start = cursor_sec
            t_end = t_start + len(w_u) / float(SR_16K)
            overlays.append((t_start, w_u))
            cursor_sec = t_end
            last_user_end_sec = t_end
            continue

        if isinstance(turn, UserHesitationTurn):
            cursor_sec += max(0.0, float(turn.gap_before_sec))
            w1 = _prep_user_wav(turn.wav_part1)
            w2 = _prep_user_wav(turn.wav_part2)
            t1_start = cursor_sec
            t1_end = t1_start + len(w1) / float(SR_16K)
            pause_s = max(0.0, float(turn.pause_sec))
            t2_start = t1_end + pause_s
            t2_end = t2_start + len(w2) / float(SR_16K)

            overlays.append((t1_start, w1))
            overlays.append((t2_start, w2))

            u_p_lo = int(math.floor(max(0.0, t1_end - 1e-9)))
            u_p_hi = int(math.ceil(t2_start - 1e-9))
            u_w2_end = int(math.floor(max(0.0, t2_end - 1e-9)))
            recorded_this_hes: List[int] = []
            for u in range(u_p_lo, max(u_p_lo + 1, u_p_hi)):
                ov = min(float(u) + 1.0, t2_start) - max(float(u), t1_end)
                if ov >= 0.15 and u < u_w2_end:
                    recorded_this_hes.append(u)
            if not recorded_this_hes and pause_s > 0.0:
                cand_u = min(int(math.floor(0.5 * (t1_end + t2_start))), max(0, u_w2_end - 1))
                recorded_this_hes.append(cand_u)
            for hu in recorded_this_hes:
                if hu not in hesitation_units:
                    hesitation_units.append(hu)

            # Flush all units strictly prior to u_w2_end as <|listen|> so pause never emits <|speak|>
            _flush_listen_until(u_w2_end)
            cursor_sec = t2_end
            last_user_end_sec = t2_end
            min_speak_unit = max(min_speak_unit, (max(recorded_this_hes) + 1) if recorded_this_hes else 0)
            continue

        if isinstance(turn, AssistantSpeakTurn):
            u_start, first_max = _resolve_assistant_start(turn.reaction_delay_sec)
            has_action = bool(turn.action_str) or (turn.on_action_unit is not None)
            chunks = _split_timeline_spoken_chunks(
                turn.spoken_text,
                max_chars_per_sec=16,
                first_chunk_max_chars=first_max,
            )
            if not chunks:
                chunks = [""] if has_action else ["好的。"]

            if has_action:
                for fc in chunks[:-1]:
                    _emit_unit(f"{T_SPEAK}{fc}{T_CHUNK}{U_END}")
                u_act = len(units)
                obs_act = obs_provider(u_act) if obs_provider is not None else ""
                wait_units = int(turn.on_action_unit(u_act)) if turn.on_action_unit is not None else 0
                wait_units = max(0, wait_units)
                end_tok = T_CHUNK if (turn.action_str and wait_units > 0) else T_TURN
                units.append({
                    "obs": obs_act,
                    "target": f"{T_SPEAK}{chunks[-1]}{turn.action_str}{end_tok}{U_END}",
                })
                for _ in range(wait_units):
                    _emit_unit(f"{T_LISTEN}{U_END}")
                cursor_sec = float(len(units))
                min_speak_unit = len(units)
                continue

            for ci, ch in enumerate(chunks):
                end_tok = T_TURN if ci == len(chunks) - 1 else T_CHUNK
                u_cur = _emit_unit(f"{T_SPEAK}{ch}{end_tok}{U_END}")
                if (
                    len(chunks) >= 2
                    and ci < len(chunks) - 1
                    and backchannel_clips
                    and rng.random() < float(turn.overlay_backchannel_prob)
                ):
                    bc = np.asarray(backchannel_clips[rng.randrange(len(backchannel_clips))], dtype=np.float32)
                    if bc.ndim > 1:
                        bc = bc.mean(axis=-1)
                    bc_dur = min(0.85, len(bc) / float(SR_16K))
                    bc = bc[: int(round(bc_dur * SR_16K))]
                    bc_rms = float(np.sqrt(np.mean(bc**2) + 1e-12))
                    if bc_rms > 1e-6:
                        bc = bc * (profile.speech_rms * rng.uniform(0.50, 0.82) / bc_rms)
                    bc_off = rng.uniform(0.08, max(0.10, 0.92 - bc_dur))
                    overlays.append((float(u_cur) + bc_off, _apply_tiny_edge_fade(bc, fade_samples=48)))

            cursor_sec = float(len(units))
            min_speak_unit = len(units)
            continue

        if isinstance(turn, AssistantBargeInTurn):
            u_start, first_max = _resolve_assistant_start(turn.reaction_delay_sec)
            chunks = _split_timeline_spoken_chunks(
                turn.spoken_text,
                max_chars_per_sec=16,
                first_chunk_max_chars=first_max,
            ) or ["好的我跟您说，"]
            n_pre = min(max(1, int(turn.barge_after_chunks)), len(chunks))
            for ci in range(n_pre):
                _emit_unit(f"{T_SPEAK}{chunks[ci]}{T_CHUNK}{U_END}")

            u_ov = len(units)
            offset = float(np.clip(turn.barge_subsec_offset, 0.0, 0.95))
            w_barge = _prep_user_wav(turn.barge_user_wav)
            t_barge_start = float(u_ov) + offset
            t_barge_end = t_barge_start + len(w_barge) / float(SR_16K)

            echo_dur = offset + 0.20
            if profile.echo_gain > 0.0 and echo_dur > 0.05:
                overlays.append((float(u_ov), _synthesize_echo_proxy(echo_dur, profile, rng)))
            overlays.append((t_barge_start, w_barge))

            if offset > 0.55 and len(chunks) > n_pre:
                _emit_unit(f"{T_SPEAK}{chunks[n_pre]}{T_CHUNK}{U_END}")
                barge_unit_idx = len(units)
                _emit_unit(f"{T_LISTEN}{U_END}", pre_obs_hook=turn.on_barge_unit)
            else:
                barge_unit_idx = u_ov
                _emit_unit(f"{T_LISTEN}{U_END}", pre_obs_hook=turn.on_barge_unit)

            cursor_sec = max(t_barge_end, float(barge_unit_idx) + 0.05)
            last_user_end_sec = cursor_sec
            min_speak_unit = barge_unit_idx + 1
            continue

        raise TypeError(f"Unsupported timeline turn item: {type(turn)!r}")

    total_end_sec = max(cursor_sec + trail_s, float(len(units)))
    n_units = max(1, len(units), int(math.ceil(total_end_sec - 1e-9)))
    _flush_listen_until(n_units)

    total_samples = n_units * UNIT_SAMPLES
    wav = _build_continuous_ambient_bed(total_samples, profile, rng, ambient_clips)

    for idle_s0, idle_s1, add_tr in idle_spans:
        if not add_tr or (idle_s1 - idle_s0) < 0.8:
            continue
        n_bursts = max(1, int(round((idle_s1 - idle_s0) * rng.uniform(0.35, 0.75))))
        for _ in range(n_bursts):
            burst = _synthesize_soft_transient(rng, profile.ambient_rms)
            t_b = rng.uniform(idle_s0 + 0.1, max(idle_s0 + 0.12, idle_s1 - 0.15))
            s0 = max(0, int(round(t_b * SR_16K)))
            s1 = min(total_samples, s0 + len(burst))
            if s1 > s0:
                wav[s0:s1] += burst[: s1 - s0]

    for t_ov, clip in overlays:
        if len(clip) == 0:
            continue
        s0 = max(0, int(round(t_ov * SR_16K)))
        if s0 >= total_samples:
            continue
        s1 = min(total_samples, s0 + len(clip))
        wav[s0:s1] += clip[: s1 - s0]

    wav = np.clip(wav, -0.97, 0.97).astype(np.float32)
    return CompiledTimeline(
        wav=wav,
        units=units,
        hesitation_units=hesitation_units,
        barge_unit_idx=barge_unit_idx,
        leading_silence_sec=lead_s,
        trailing_silence_sec=trail_s,
        subsecond_turn_takes=subsecond_turn_takes,
        turn_take_delays_sec=turn_take_delays_sec,
    )
