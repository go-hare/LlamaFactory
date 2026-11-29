"""Full-duplex VAD, barge-in, speaker-echo rejection, and audio conditioning controller.

RRSI component tag: `control_flow`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

from .config import DEFAULT_CONFIG, OmniHarnessConfig

DEFAULT_NEURAL_HEAD_NPZ = (
    Path(__file__).resolve().parent.parent / "assets" / "duplex_neural_head.npz"
)


def extract_frame_acoustic_features(
    wav_frame: np.ndarray,
    rms: float,
    noise_floor: float,
    echo_rms_ema: float,
    sr: int = 16000,
) -> np.ndarray:
    """Compute a compact 12-dim acoustic feature vector in ~0.04ms on CPU."""
    x = wav_frame.astype(np.float32)
    n = max(1, len(x))
    peak = float(np.max(np.abs(x)) + 1e-8)
    crest = peak / max(rms, 1e-6)
    zcr = float(np.mean(np.abs(np.diff(np.signbit(x)))))

    spec = np.abs(np.fft.rfft(x)) ** 2 + 1e-12
    tot = float(np.sum(spec))
    freqs = np.fft.rfftfreq(n, d=1.0 / sr)

    def _band_frac(lo: float, hi: float) -> float:
        m = (freqs >= lo) & (freqs < hi)
        return float(np.sum(spec[m])) / tot if np.any(m) else 0.0

    b_low = _band_frac(0.0, 120.0)
    b_f0 = _band_frac(120.0, 450.0)       # fundamental pitch band (human voice strong)
    b_form1 = _band_frac(450.0, 1800.0)   # 1st/2nd vowel formants
    b_form2 = _band_frac(1800.0, 4000.0)  # consonant/fricative clarity
    b_high = _band_frac(4000.0, 7500.0)
    flatness = float(np.exp(np.mean(np.log(spec))) / (np.mean(spec) + 1e-12))
    snr_noise = float(np.log1p(rms / max(noise_floor, 1e-4)))
    snr_echo = float(np.log1p(rms / max(echo_rms_ema, 1e-4)))

    return np.array(
        [
            rms * 10.0,
            snr_noise,
            snr_echo,
            min(crest / 10.0, 1.5),
            zcr * 5.0,
            flatness * 4.0,
            b_low,
            b_f0,
            b_form1,
            b_form2,
            b_high,
            b_f0 + b_form1 + b_form2,
        ],
        dtype=np.float32,
    )


class DuplexNeuralHead:
    """Tiny 2-layer NumPy MLP (`12 -> 32 -> 4`) for 0.02ms real-time duplex frame classification.

    Classes:
      0: silence_or_echo
      1: transient_impulse_or_cough
      2: clean_human_speech
      3: active_barge_in_speech
    """

    def __init__(self, weights_path: Optional[Path] = None) -> None:
        self.loaded = False
        self.w1: Optional[np.ndarray] = None
        self.b1: Optional[np.ndarray] = None
        self.w2: Optional[np.ndarray] = None
        self.b2: Optional[np.ndarray] = None
        p = weights_path or DEFAULT_NEURAL_HEAD_NPZ
        if p is not None and Path(p).is_file():
            try:
                data = np.load(str(p))
                self.w1 = data["w1"].astype(np.float32)
                self.b1 = data["b1"].astype(np.float32)
                self.w2 = data["w2"].astype(np.float32)
                self.b2 = data["b2"].astype(np.float32)
                self.loaded = True
            except Exception:
                self.loaded = False

    def predict_probs(self, feat_12d: np.ndarray) -> Optional[np.ndarray]:
        if not self.loaded or self.w1 is None or self.w2 is None or self.b1 is None or self.b2 is None:
            return None
        h = np.maximum(0.0, feat_12d @ self.w1 + self.b1)
        logits = h @ self.w2 + self.b2
        logits = logits - np.max(logits)
        exp_l = np.exp(logits)
        return exp_l / (np.sum(exp_l) + 1e-9)


def is_human_speech_frame(
    wav_frame: np.ndarray,
    rms: float,
    noise_floor: float,
    already_speaking: bool,
    cfg: OmniHarnessConfig = DEFAULT_CONFIG,
    min_vband_override: Optional[float] = None,
) -> bool:
    """0.03ms spectral + crest-factor + adaptive SNR check preserving Chinese consonants while rejecting clicks/hum."""
    min_rms = (
        max(cfg.cont_min_rms, noise_floor * cfg.cont_snr_mult)
        if already_speaking
        else max(cfg.onset_min_rms, noise_floor * cfg.onset_snr_mult)
    )
    if rms < min_rms:
        return False

    # Reject sharp mechanical clicks / desk taps (single-sample spike with huge crest factor)
    peak = float(np.max(np.abs(wav_frame)) + 1e-9)
    if not already_speaking and (peak / max(rms, 1e-6)) > 9.5:
        return False

    n = len(wav_frame)
    spec = np.abs(np.fft.rfft(wav_frame)) ** 2
    tot = float(np.sum(spec) + 1e-12)
    b_lo = max(1, int(cfg.vband_lo_hz * n / cfg.sample_rate_in))
    b_hi = min(len(spec), int(cfg.vband_hi_hz * n / cfg.sample_rate_in))
    vband_ratio = float(np.sum(spec[b_lo:b_hi])) / tot
    req_ratio = (
        min_vband_override
        if min_vband_override is not None
        else (cfg.cont_vband_ratio if already_speaking else cfg.onset_vband_ratio)
    )
    return vband_ratio >= req_ratio


def prepare_utterance_audio(
    frames: List[np.ndarray],
    cfg: OmniHarnessConfig = DEFAULT_CONFIG,
) -> np.ndarray:
    """Concatenate 16kHz speech frames, trim outer dead air (keeping pad), and normalize RMS."""
    if not frames:
        return np.zeros(cfg.frame_samples, dtype=np.float32)
    wav = np.concatenate(frames).astype(np.float32)
    win = cfg.trim_win_samples
    nf = len(wav) // win
    if nf > 4:
        f_rms = np.sqrt(np.mean(wav[: nf * win].reshape(nf, win) ** 2, axis=1))
        thr = max(0.006, float(np.percentile(f_rms, 20)) * 1.8)
        nz = np.where(f_rms > thr)[0]
        if len(nz) > 0:
            s = max(0, (int(nz[0]) - cfg.trim_pad_pre_wins) * win)
            e = min(len(wav), (int(nz[-1]) + cfg.trim_pad_post_wins) * win)
            wav = wav[s:e]
    if len(wav) < cfg.min_conditioned_samples:
        wav = np.pad(wav, (0, cfg.min_conditioned_samples - len(wav)))
    rms = float(np.sqrt(np.mean(wav**2) + 1e-12))
    if rms >= 0.003:
        gain = min(cfg.max_utterance_gain, cfg.target_utterance_rms / rms)
        wav = np.clip(wav * gain, -cfg.clip_peak, cfg.clip_peak)
    return wav.astype(np.float32)


@dataclass
class DuplexDecision:
    trigger_barge_in: bool = False
    speech_started: bool = False
    submit_utterance: Optional[np.ndarray] = None
    state_tag: Optional[str] = None


@dataclass
class DuplexTurnController:
    """Stateful real-time full-duplex turn-taking & barge-in controller."""

    cfg: OmniHarnessConfig = field(default_factory=lambda: DEFAULT_CONFIG)
    duplex_mode: str = "speaker"  # "speaker" or "headset"
    neural_head: DuplexNeuralHead = field(default_factory=DuplexNeuralHead)

    valid_speech_frames: int = 0
    silence_frames: int = 0
    barge_frames: int = 0
    noise_floor: float = 0.006
    echo_rms_ema: float = 0.018
    pre_roll_frames: List[np.ndarray] = field(default_factory=list)
    utterance_frames: List[np.ndarray] = field(default_factory=list)

    server_play_until: float = 0.0
    cooldown_until: float = 0.0
    barge_capture_until: float = 0.0

    def reset(self) -> None:
        self.valid_speech_frames = 0
        self.silence_frames = 0
        self.barge_frames = 0
        self.noise_floor = self.cfg.init_noise_floor
        self.echo_rms_ema = 0.018
        self.pre_roll_frames.clear()
        self.utterance_frames.clear()
        self.server_play_until = 0.0
        self.cooldown_until = 0.0
        self.barge_capture_until = 0.0

    def set_mode(self, mode: str) -> str:
        self.duplex_mode = "headset" if mode == "headset" else "speaker"
        return self.duplex_mode

    def on_ai_audio_emitted(self, now_m: float, chunk_dur_sec: float) -> None:
        if now_m < self.barge_capture_until:
            return
        self.server_play_until = max(now_m, self.server_play_until) + chunk_dur_sec
        self.cooldown_until = self.server_play_until + 0.75

    def on_playback_done(self, now_m: float) -> None:
        if now_m < self.barge_capture_until:
            return
        self.valid_speech_frames = 0
        self.silence_frames = 0
        self.pre_roll_frames.clear()
        self.utterance_frames.clear()
        self.cooldown_until = max(self.cooldown_until, now_m + 0.85)

    def on_manual_barge_in(self, now_m: float) -> None:
        self.valid_speech_frames = 0
        self.silence_frames = 0
        self.barge_frames = 0
        self.utterance_frames.clear()
        self.server_play_until = 0.0
        self.cooldown_until = now_m + 0.25
        self.barge_capture_until = 0.0

    def _check_barge_candidate(self, wav: np.ndarray, rms: float) -> bool:
        if self.duplex_mode == "headset":
            ok_spec = rms >= self.cfg.headset_barge_min_rms and is_human_speech_frame(
                wav,
                rms,
                self.noise_floor,
                already_speaking=True,
                cfg=self.cfg,
                min_vband_override=self.cfg.headset_barge_vband_ratio,
            )
        else:
            if not self.cfg.speaker_barge_enabled:
                return False
            req_rms = max(
                self.cfg.speaker_barge_min_rms,
                self.echo_rms_ema * self.cfg.speaker_barge_snr_over_echo,
            )
            ok_spec = rms >= req_rms and is_human_speech_frame(
                wav,
                rms,
                self.noise_floor,
                already_speaking=False,
                cfg=self.cfg,
                min_vband_override=self.cfg.speaker_barge_vband_ratio,
            )

        if not ok_spec:
            return False

        if self.cfg.use_neural_duplex_head and self.neural_head.loaded:
            feat = extract_frame_acoustic_features(
                wav, rms, self.noise_floor, self.echo_rms_ema, self.cfg.sample_rate_in
            )
            probs = self.neural_head.predict_probs(feat)
            if probs is not None:
                voice_prob = float(probs[2] + probs[3])
                if voice_prob < self.cfg.neural_barge_prob_threshold:
                    return False
        return True

    def step_frame(
        self,
        wav: np.ndarray,
        rms: float,
        now_m: float,
        is_generating: bool,
        client_ai_playing: bool,
    ) -> DuplexDecision:
        """Process a single 80ms 16kHz PCM frame and return full-duplex action."""
        dec = DuplexDecision()

        # CRITICAL FIX: Once barge-in has fired (`now_m < barge_capture_until`),
        # ignore stale in-flight `client_ai_playing=True` flags from WebSocket transit
        # so we NEVER wipe `utterance_frames` or double-fire `stop_audio`!
        in_barge_capture = now_m < self.barge_capture_until
        if client_ai_playing and not in_barge_capture:
            self.cooldown_until = max(
                self.cooldown_until, now_m + self.cfg.post_playback_cooldown_sec
            )

        in_playback_window = (not in_barge_capture) and (
            is_generating
            or client_ai_playing
            or (now_m < self.server_play_until)
            or (now_m < self.cooldown_until)
        )

        # ---- Branch 1: AI is currently speaking or in post-playback reverb tail
        if in_playback_window:
            self.valid_speech_frames = 0
            self.silence_frames = 0
            self.utterance_frames.clear()

            self.pre_roll_frames.append(wav)
            if len(self.pre_roll_frames) > self.cfg.pre_roll_frames + 1:
                self.pre_roll_frames.pop(0)

            if self._check_barge_candidate(wav, rms):
                self.barge_frames += 1
                need_barge = (
                    self.cfg.headset_barge_confirm_frames
                    if self.duplex_mode == "headset"
                    else self.cfg.speaker_barge_confirm_frames
                )
                if self.barge_frames >= need_barge:
                    self.server_play_until = 0.0
                    self.cooldown_until = 0.0
                    self.barge_capture_until = now_m + self.cfg.barge_capture_grace_sec
                    self.utterance_frames = list(self.pre_roll_frames)
                    self.valid_speech_frames = len(self.utterance_frames)
                    self.silence_frames = 0
                    self.barge_frames = 0
                    dec.trigger_barge_in = True
                    dec.state_tag = "<unused6><unused1>"
            else:
                self.barge_frames = 0
                # Track ambient/residual echo bleed envelope only on non-barge frames
                if rms < 0.055:
                    self.echo_rms_ema = float(0.90 * self.echo_rms_ema + 0.10 * max(rms, 0.010))
            return dec

        # ---- Branch 2: Active user listening / post-barge utterance capture ---
        self.barge_frames = 0
        is_speech = is_human_speech_frame(
            wav,
            rms,
            self.noise_floor,
            already_speaking=(self.valid_speech_frames > 0),
            cfg=self.cfg,
        )
        if is_speech and self.cfg.use_neural_duplex_head and self.neural_head.loaded and self.valid_speech_frames == 0:
            feat = extract_frame_acoustic_features(
                wav, rms, self.noise_floor, self.echo_rms_ema, self.cfg.sample_rate_in
            )
            probs = self.neural_head.predict_probs(feat)
            if probs is not None and float(probs[1]) > 0.72:
                # Neural head detected transient cough / desk knock on onset
                is_speech = False

        if is_speech:
            if self.valid_speech_frames == 0:
                keep_pre = self.cfg.pre_roll_frames
                self.utterance_frames = (
                    list(self.pre_roll_frames[-keep_pre:]) + [wav] if keep_pre > 0 else [wav]
                )
                dec.speech_started = True
                dec.state_tag = "<unused1>"
            else:
                self.utterance_frames.append(wav)
            self.valid_speech_frames += 1
            self.silence_frames = 0

            if len(self.utterance_frames) >= self.cfg.max_utterance_frames:
                dec.submit_utterance = prepare_utterance_audio(self.utterance_frames, self.cfg)
                self.utterance_frames.clear()
                self.pre_roll_frames.clear()
                self.valid_speech_frames = 0
                self.silence_frames = 0
                self.barge_capture_until = 0.0
                self.cooldown_until = now_m + self.cfg.post_submit_cooldown_sec
        else:
            if self.valid_speech_frames == 0:
                self.pre_roll_frames.append(wav)
                if len(self.pre_roll_frames) > self.cfg.pre_roll_frames + 1:
                    self.pre_roll_frames.pop(0)
                if rms < 0.030:
                    self.noise_floor = float(
                        min(
                            self.cfg.max_noise_floor,
                            (1.0 - self.cfg.noise_ema_alpha) * self.noise_floor
                            + self.cfg.noise_ema_alpha * rms,
                        )
                    )
            else:
                self.utterance_frames.append(wav)
                self.silence_frames += 1
                # Short initial clause (<560ms voiced) gets slightly longer hesitation tolerance
                # so "我想查一下……北京天气" isn't chopped after "我想查一下"!
                req_sil = self.cfg.endpoint_silence_frames
                if self.valid_speech_frames <= 6 and not in_barge_capture:
                    req_sil += self.cfg.hesitation_extra_frames

                if self.silence_frames >= req_sil:
                    if self.valid_speech_frames >= self.cfg.min_utterance_speech_frames:
                        dec.submit_utterance = prepare_utterance_audio(
                            self.utterance_frames, self.cfg
                        )
                        self.cooldown_until = now_m + self.cfg.post_submit_cooldown_sec
                    self.utterance_frames.clear()
                    self.pre_roll_frames.clear()
                    self.valid_speech_frames = 0
                    self.silence_frames = 0
                    self.barge_capture_until = 0.0
        return dec
