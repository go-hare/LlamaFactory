# Verified Design Patterns — Real-Time Three-Stage Speech-to-Speech Harnesses

## Pattern 1: Post-Barge Grace Capture (`control_flow`)
When a user interrupts ongoing AI speech (`trigger_barge_in = True`), browser clients over WebSocket tunnels still have `1–4` in-flight `mic_frame` packets carrying `ai_playing = True`. Always maintain a `barge_capture_until` grace window (`~2.0–3.0s`) during which stale `ai_playing = True` flags cannot re-enter the playback suppression branch or clear `utterance_frames`.

## Pattern 2: Harmonic + Crest-Factor Discrimination (`control_flow` / `config`)
Mechanical desk taps, mouse clicks, and coughs have high RMS but either extreme crest factor (`peak / rms > 9`) or broadband flat spectra (`flatness > 0.35`, weak fundamental/formant energy in `120–3800Hz`). Checking vocal formant concentration alongside crest factor blocks impulse false triggers without delaying real human consonants.

## Pattern 3: Clause-Length-Aware Hesitation Endpointing (`control_flow` / `config`)
A fixed ultra-short silence threshold (`<=240ms`) cuts users off when they pause briefly after an opening phrase (`"我想查一下……"`), while a globally slow threshold (`>=640ms`) adds sluggish turn latency. Granting `+1` to `+2` extra frames (`80–160ms`) only when voiced duration so far is very short (`<=6` frames) preserves mid-sentence hesitation while keeping crisp `320ms` endpointing on complete utterances.

## Pattern 4: Progressive CUDAGraph Vocoder Buckets (`config`)
CosyVoice2's causal Flow-HiFT vocoder achieves sub-200ms TTFA when Chunk 0 flushes at `10` units (`~120ms` audio via the `(10, 0)` CUDAGraph), followed by geometric buckets `(22, 30)` matching the `(32, 7)` and `(62, 29)` CUDAGraphs so generation stays strictly ahead of the 24kHz real-time WebAudio cursor (`0ms` underrun).

## Pattern 5: Spoken Sanitization & Token-0 Tool Filler (`output_plumbing` / `prompt`)
Instructing `Gemma-4-E2B-it` to emit `<|tool_call>call:fn{...}<tool_call|>` at Token 0 when a tool is needed allows immediate injection of a short natural spoken filler (`"好的，稍等。"`), cutting perceived tool-turn TTFA from `>1200ms` down to `<200ms`. Always strip residual special tags and markdown symbols before Talker/UI output.
