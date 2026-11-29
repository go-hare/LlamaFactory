"""Multi-turn KV-context window policy and entity-free session memory.

RRSI component tags: `context_mgmt`, `memory`, `subagent`.
NOTE: Memory is strictly scoped to a single live conversation session (`reset()` clears it)
so cross-turn pronouns ("那边天气呢") resolve cleanly across KV compactions without ever
persisting or leaking data across independent benchmark trials.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

from .config import DEFAULT_CONFIG, OmniHarnessConfig


@dataclass
class Memory:
    """In-session conversational turn memory (`memory` component)."""

    max_items: int = 8
    _turns: List[Dict[str, str]] = field(default_factory=list)

    def remember(self, role: str, text: str) -> None:
        clean = re.sub(r"\s+", " ", (text or "").strip())
        if not clean:
            return
        self._turns.append({"role": role, "text": clean[:120]})
        if len(self._turns) > self.max_items:
            self._turns = self._turns[-self.max_items :]

    def recall(self, last_n: int = 4) -> str:
        if not self._turns:
            return ""
        items = self._turns[-last_n:]
        return "；".join(f"{x['role']}:{x['text']}" for x in items)

    def clear(self) -> None:
        self._turns.clear()


class ContextManager:
    """Manages Gemma-4 KV cache budget and context compaction (`context_mgmt` component)."""

    def __init__(self, cfg: OmniHarnessConfig = DEFAULT_CONFIG) -> None:
        self.cfg = cfg
        self.memory = Memory(max_items=cfg.keep_recent_memories)

    def should_compact(self, seq_len: int) -> bool:
        return seq_len > self.cfg.max_context_tokens

    def record_assistant_turn(self, clean_spoken: str, tool_calls: Optional[List[dict]] = None) -> None:
        if tool_calls:
            summary = ", ".join(f"{c.get('name')}({c.get('args')})" for c in tool_calls)
            self.memory.remember("工具", summary)
        if clean_spoken:
            self.memory.remember("助手", clean_spoken)

    def record_user_hint(self, text_or_tag: str) -> None:
        if text_or_tag:
            self.memory.remember("用户", text_or_tag)

    def reset_session(self) -> None:
        self.memory.clear()


def subcall_verify_spoken(
    spoken_text: str,
    verifier_fn: Optional[Callable[[str], str]] = None,
) -> str:
    """Optional lightweight post-check hook (`subagent` component)."""
    if verifier_fn is not None:
        return verifier_fn(spoken_text)
    return spoken_text
