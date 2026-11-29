"""Evolvable Omni-Voice Harness for Gemma-4-E2B Route 2 (II-A).

Evolved by Google Research's official Regularized Recursive Self-Improvement (`rrsi`)
and hot-loaded directly by `scripts/live_route2_cuda_server.py`.
"""

from .config import DEFAULT_CONFIG, OmniHarnessConfig
from .context_memory import ContextManager, Memory, subcall_verify_spoken
from .duplex_controller import (
    DuplexDecision,
    DuplexNeuralHead,
    DuplexTurnController,
    extract_frame_acoustic_features,
    is_human_speech_frame,
    prepare_utterance_audio,
)
from .prompts import SPOKEN_PERSONA_PROMPT, SkillRegistry, build_system_prompt
from .tool_plumbing import (
    LIVE_TOOLS_SCHEMA,
    ToolRegistry,
    format_gemma4_tool_declarations,
    format_gemma4_tool_response,
    parse_gemma4_tool_calls,
    sanitize_spoken_text,
    select_tool_filler,
)

__all__ = [
    "ContextManager",
    "DEFAULT_CONFIG",
    "DuplexDecision",
    "DuplexNeuralHead",
    "DuplexTurnController",
    "LIVE_TOOLS_SCHEMA",
    "Memory",
    "OmniHarnessConfig",
    "SPOKEN_PERSONA_PROMPT",
    "SkillRegistry",
    "ToolRegistry",
    "build_system_prompt",
    "extract_frame_acoustic_features",
    "format_gemma4_tool_declarations",
    "format_gemma4_tool_response",
    "is_human_speech_frame",
    "parse_gemma4_tool_calls",
    "prepare_utterance_audio",
    "sanitize_spoken_text",
    "select_tool_filler",
    "subcall_verify_spoken",
]
