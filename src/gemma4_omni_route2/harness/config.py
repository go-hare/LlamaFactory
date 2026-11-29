"""Evolvable configuration parameters for the Gemma-4-E2B Route 2 Omni-Voice Harness.

RRSI component tag: `config`.
All real-time acoustic, full-duplex turn-taking, prosody, streaming bucket, and
context-window thresholds live here so both `live_route2_cuda_server.py` and the
official Google RRSI benchmark runner share a single source of truth.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Tuple


@dataclass
class OmniHarnessConfig:
    # ---- 1. Full-Duplex VAD, Barge-In & Speaker Echo Rejection --------------
    frame_samples: int = 1280                 # 80ms @ 16kHz
    sample_rate_in: int = 16000
    sample_rate_out: int = 24000
    init_noise_floor: float = 0.006
    max_noise_floor: float = 0.020
    noise_ema_alpha: float = 0.08

    # Speech onset / continuation thresholds (quiet turn)
    onset_min_rms: float = 0.018
    onset_snr_mult: float = 2.4
    cont_min_rms: float = 0.010
    cont_snr_mult: float = 1.6
    vband_lo_hz: float = 100.0
    vband_hi_hz: float = 6500.0
    onset_vband_ratio: float = 0.46
    cont_vband_ratio: float = 0.40

    # Endpointing & pre-roll
    pre_roll_frames: int = 3                  # 240ms pre-roll preserves initial consonants
    endpoint_silence_frames: int = 4          # 320ms end-of-turn pause
    hesitation_extra_frames: int = 2          # extra 160ms allowance on short (<0.56s) unfinished clauses
    min_utterance_speech_frames: int = 2      # reject <=80ms impulse clicks/taps
    max_utterance_frames: int = 140           # 11.2s safety auto-flush

    # Full-duplex barge-in gating (headset & high-SNR speakerphone)
    headset_barge_min_rms: float = 0.024
    headset_barge_confirm_frames: int = 2     # 160ms sustained human voice to interrupt in headset mode
    headset_barge_vband_ratio: float = 0.48
    speaker_barge_enabled: bool = True
    speaker_barge_min_rms: float = 0.068      # well above WebRTC AEC residual bleed (~0.015-0.030)
    speaker_barge_snr_over_echo: float = 2.5
    speaker_barge_confirm_frames: int = 3     # 240ms sustained close-talk voice to interrupt on speakerphone
    speaker_barge_vband_ratio: float = 0.52
    barge_capture_grace_sec: float = 2.5      # ignore stale in-flight `ai_playing=True` flags while capturing barge-in speech!
    post_playback_cooldown_sec: float = 0.65
    post_submit_cooldown_sec: float = 0.45

    # Optional neural duplex head weight blending (vetoes echo/transient false triggers)
    use_neural_duplex_head: bool = True
    neural_barge_prob_threshold: float = 0.42

    # ---- 2. Utterance Audio Conditioning (USM Conformer Input) --------------
    trim_win_samples: int = 320               # 20ms window
    trim_pad_pre_wins: int = 6                 # 120ms leading pad
    trim_pad_post_wins: int = 8                # 160ms trailing pad
    min_conditioned_samples: int = 3200       # >=200ms
    target_utterance_rms: float = 0.085
    max_utterance_gain: float = 5.0
    clip_peak: float = 0.96

    # ---- 3. Stage-1 Thinker Decoding & Context Management -------------------
    max_new_tokens: int = 112
    max_context_tokens: int = 2600
    keep_recent_memories: int = 8

    # ---- 4. Stage-2 Talker Prosody & Stage-3 Progressive Vocoder ------------
    talker_temperature: float = 0.55
    turn_end_temperature: float = 0.55
    turn_end_subchunk_size: int = 10
    prog_bucket_sizes: Tuple[int, ...] = field(default_factory=lambda: (10, 22, 30))
    tail_chunk_units: int = 45
    vocoder_coalesce_after_units: int = 62
    vocoder_min_chunk_units: int = 7
    default_tool_filler: str = "好的，稍等。"


DEFAULT_CONFIG = OmniHarnessConfig()
