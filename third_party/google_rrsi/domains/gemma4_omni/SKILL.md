# Proposer Constitution — Gemma-4-E2B Route 2 Omni-Voice Harness

You evolve `src/gemma4_omni_route2/harness/`, the real-time Python scaffold around a frozen three-stage speech-to-speech pipeline:
1. **Stage 1 (Frozen Thinker)**: `google/gemma-4-E2B-it` (16kHz USM Conformer + 35-layer LLM + zero-ASR `<|tool_call>`).
2. **Stage 2 (Frozen Talker)**: `Gemma4SpeechGenerator` (Gate-Fusion prosody bridge + 24-layer 25Hz speech unit generator).
3. **Stage 3 (Frozen Vocoder)**: `Cosy2StreamingVocoder` (24kHz Flow-HiFT streaming CUDAGraph vocoder).

Every accepted candidate commit on `evolve/gemma4_omni` is hot-loadable directly by `scripts/live_route2_cuda_server.py`.

## Evaluation & Non-Compensatory Safety Guards

Each candidate is evaluated across **5 omni-voice suites**:
1. **Full-Duplex Turn-Taking (`duplex`)**: Instant headset & high-SNR speakerphone barge-in (`<=320ms`), post-barge utterance preservation, 100% immunity to speakerphone echo/reverb bleed and impulse clicks/coughs, and mid-sentence hesitation protection.
2. **Spoken Intelligence (`iq`)**: Concise, natural, informative spoken answers (1–3 sentences), zero markdown artifacts, zero robotic disclaimers, and multi-turn context/pronoun continuity.
3. **Zero-ASR Native Tool Calling (`tool`)**: High-precision `<|tool_call>call:fn{...}<tool_call|>` invocation, argument normalization, Token-0 spoken filler (`<=250ms` TTFA), and zero false tool calls on casual chitchat.
4. **Voice Clarity (`voice`)**: Low ASR Character Error Rate (CER) on synthesized 24kHz audio, zero leaked special tags, and complete tail articulation.
5. **Streaming Latency & Smoothness (`latency`)**: Low first-packet TTFA and zero real-time WebAudio buffer underruns (`max_underrun_ms == 0`).

A candidate is **automatically rejected** by `Gemma4OmniDomain.guards` if:
- `echo_false_trigger_rate > 0.0` (any false self-echo trigger is fatal in speakerphone mode),
- `underrun_free_rate` drops by more than `0.03`,
- `mean_ttfa_ms` increases by more than `40ms`,
- `iq_mean` or `tool_mean` drops by more than `0.04`.

## Hard Rules

1. **Zero Benchmark Leakage**: Never hard-code task IDs, specific cities, device names, or expected answers from traces. Every acoustic rule, prompt instruction, skill, or tool validator must generalize to unseen live microphone users (`heldout` split and real WebSocket sessions).
2. **Preserve Public Exports**: Keep all symbols exported in `src/gemma4_omni_route2/harness/__init__.py` backward-compatible with `scripts/live_route2_cuda_server.py`.
3. **Sub-millisecond Per-Frame Budget**: `DuplexTurnController.step_frame()` runs every `80ms` on the live WebSocket event loop; keep per-frame CPU work under `1ms` (pure NumPy/FFTs, no network or blocking I/O).
4. **Session-Scoped Memory Only**: `Memory` in `context_memory.py` must live strictly in memory per session (`reset_session()` clears it) and never persist files across independent benchmark tasks.
