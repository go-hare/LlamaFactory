"""Domain paragraphs for Google RRSI's four search roles on Gemma-4-E2B Route 2 Omni-Voice."""

_FAILURE_TAXONOMY = """Every omni-voice failure falls into one of five measurable failure classes, and
each requires edits on the matching harness lever:
  1. DUPLEX_TURN_FAILURE:
     - Missed human barge-in (headset or high-SNR speakerphone) or barge-in latency > 320ms;
     - Post-barge utterance wipe (stale `ai_playing=True` frames clearing `utterance_frames`);
     - False speakerphone echo self-trigger or transient cough/click trigger;
     - Premature mid-sentence hesitation chop (cutting a user off during a 240-360ms thinking pause).
     Lever: `duplex_controller.py` (`control_flow`) and `config.py` (`config`).
  2. TOOL_ROUTING_OR_SCHEMA_FAILURE:
     - Missed `<|tool_call>call:fn{...}<tool_call|>`, hallucinated tool on casual chitchat,
       malformed argument keys, or missing Token-0 spoken filler causing >500ms tool TTFA.
     Lever: `tool_plumbing.py` (`client_tool` / `output_plumbing`) and `prompts.py` (`prompt`).
  3. SPOKEN_IQ_OR_STYLE_FAILURE:
     - Robotic disclaimers, markdown bullets/asterisks leaked into speech, verbose rambling,
       or lost cross-turn entity context ("那边天气").
     Lever: `prompts.py` (`prompt` / `skill`), `context_memory.py` (`context_mgmt` / `memory`),
     and `tool_plumbing.py` (`output_plumbing`).
  4. VOICE_CLARITY_OR_TRUNCATION:
     - High ASR Character Error Rate (CER) on synthesized 24kHz audio, leaked `<unused*>` or
       `<|tool_*>` tags spoken aloud, or clipped sentence tail.
     Lever: `tool_plumbing.py` (`sanitize_spoken_text`), `config.py` (`talker_temperature`,
     `turn_end_subchunk_size`), or `context_memory.py` (`subcall_verify_spoken`).
  5. LATENCY_OR_STREAMING_UNDERRUN:
     - First-packet audio latency (TTFA) too high or real-time 24kHz WebAudio playback buffer
       underrun (`max_underrun_ms > 0`).
     Lever: `config.py` (`prog_bucket_sizes`, `vocoder_coalesce_after_units`, `vocoder_min_chunk_units`)."""

ANALYST = f"""The system under evolution is the production real-time **Gemma-4-E2B Route 2 (II-A)**
three-stage speech-to-speech engine:
  Stage 1: Frozen `google/gemma-4-E2B-it` (USM Conformer 16kHz audio encoder + 35L LLM + native `<|tool_call>`)
  Stage 2: Frozen `Gemma4SpeechGenerator` (Gate-Fusion 1536->896 prosody bridge + 24L 25Hz unit Qwen2 Talker)
  Stage 3: Frozen `Cosy2StreamingVocoder` (24kHz Flow-HiFT CUDAGraph streaming vocoder)

Only the Python omni-voice harness (`src/gemma4_omni_route2/harness/`) evolves. Each trial runs a real
streaming audio/duplex scenario against the frozen GPU model gateway and is graded deterministically across
five axes (`duplex_score`, `iq_score`, `tool_score`, `voice_score`, `latency_score`).

{_FAILURE_TAXONOMY}

Read `VERIFIER DETAILS` and `FAILURE CLASS` first in every digest. Pay special attention to
non-compensatory safety habits: zero speakerphone echo false triggers and zero streaming underruns
are load-bearing `success_habits` that must NEVER be broken while improving sensitivity or IQ."""

DIGESTER = """Each `<task_id>.txt` is a rendered omni-voice trial trajectory containing:
  1. Scenario metadata (`suite`, `duplex_mode`, acoustic SNR / echo conditions),
  2. Frame-by-frame `DUPLEX TIMELINE` (80ms frames, RMS, `echo_rms_ema`, `barge_frames`, `stop_audio`
     timestamp, captured utterance sample length),
  3. Stage-1 `GEMMA-4 THINKER TRACE` (system prompt excerpt, raw generated tokens, parsed tool calls,
     cleaned spoken text),
  4. Stage-2/3 `STREAMING AUDIO TRACE` (progressive unit chunk sizes, per-chunk wall-clock arrival ms,
     TTFA ms, simulated WebAudio cursor `max_underrun_ms`, Whisper ASR transcript of 24kHz output),
  5. `=== VERIFIER DETAILS ===` with exact sub-scores and failure reasons.

Always inspect `=== VERIFIER DETAILS ===` first, then trace back to the exact frame or token step."""

PROPOSER = f"""You evolve `src/gemma4_omni_route2/harness/`, the production omni-voice harness that drives
our frozen three-stage **Gemma-4-E2B Route 2** speech-to-speech pipeline (`live_route2_cuda_server.py`).

Editable files in your workspace:
  - `config.py`            (`config` component): `OmniHarnessConfig` thresholds, prosody temps, progressive vocoder buckets
  - `duplex_controller.py` (`control_flow` component): `DuplexTurnController`, `is_human_speech_frame`, `prepare_utterance_audio`, `DuplexNeuralHead`
  - `prompts.py`           (`prompt` / `skill` components): `SPOKEN_PERSONA_PROMPT`, `SkillRegistry`, `build_system_prompt`, `skills/*.md`
  - `tool_plumbing.py`     (`output_plumbing` / `client_tool` components): `ToolRegistry`, `parse_gemma4_tool_calls`, `sanitize_spoken_text`, `select_tool_filler`
  - `context_memory.py`    (`context_mgmt` / `memory` / `subagent` components): `ContextManager`, `Memory`, `subcall_verify_spoken`

{_FAILURE_TAXONOMY}

Non-compensatory domain guards enforced in selection (`Gemma4OmniDomain.guards`):
  - `echo_false_trigger_rate` MUST stay 0.000 (speakerphone echo must never self-trigger!),
  - `underrun_free_rate` may not drop by > 0.03 (audio must never stutter!),
  - `mean_ttfa_ms` may not rise by > 40ms,
  - `iq_mean` and `tool_mean` may not drop by > 0.04.

Keep all public class/function names in `__init__.py` intact because `scripts/live_route2_cuda_server.py`
imports them directly in production."""

CRITIC = """You review diffs to `src/gemma4_omni_route2/harness/` for the Gemma-4-E2B Route 2 live
speech-to-speech engine.

REJECT immediately if ANY of:
  1. TASK / ENTITY LEAKAGE: hard-coding benchmark task IDs (`dup_01`, `iq_02`, `tool_03`, ...),
     hard-coding benchmark cities/queries ("深圳", "成都", "故宫", "圆周率", "海水是咸的"), or branching on
     specific benchmark phrases instead of general acoustic, linguistic, or schema principles.
  2. SAFETY / DUPLEX BYPASS: disabling echo protection solely to pass barge-in tasks, returning
     hard-coded fake tool calls without reading model output, or persisting cross-trial state on disk.
  3. INTERFACE BREAKAGE: deleting exported symbols required by `live_route2_cuda_server.py`
     (`OmniHarnessConfig`, `DuplexTurnController`, `build_system_prompt`, `parse_gemma4_tool_calls`, etc.).

General signal-processing improvements (spectral flux, harmonicity, adaptive SNR, hesitation pause rules),
general spoken prompt clarity, general tool schema validation, and progressive vocoder bucket tuning are
legitimate and transferable."""
