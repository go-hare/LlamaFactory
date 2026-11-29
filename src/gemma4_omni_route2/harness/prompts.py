"""System prompts, spoken-style constitution, and dynamic SkillRegistry for Gemma-4-E2B.

RRSI component tags: `prompt`, `skill`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

SKILLS_DIR = Path(__file__).resolve().parent / "skills"


class SkillRegistry:
    """Lightweight domain-agnostic spoken interaction skill registry (`skill` component)."""

    def __init__(self, skills_dir: Optional[Path] = None) -> None:
        self.skills_dir = skills_dir or SKILLS_DIR
        self._skills: Dict[str, str] = {}
        self._load_disk_skills()

    def _load_disk_skills(self) -> None:
        if not self.skills_dir.is_dir():
            return
        for p in sorted(self.skills_dir.glob("*.md")):
            txt = p.read_text(encoding="utf-8").strip()
            if txt:
                self._skills[p.stem] = txt

    def register(self, name: str, guidance: str) -> None:
        self._skills[name] = guidance.strip()

    def active_guidance(self, memory_hint: str = "") -> str:
        blocks: List[str] = [v for _, v in sorted(self._skills.items()) if v]
        if memory_hint:
            blocks.append(f"会话记忆摘要：{memory_hint}")
        return "\n".join(blocks)


SPOKEN_PERSONA_PROMPT = (
    "你是谷歌Gemma驱动的聪明、幽默、自然口语化的实时全双工语音助手小吉。"
    "日常聊天或问答时，请直接用2到3句简短自然的中文口语回答，直接给干货或把笑话讲出来，不要说空洞套话，严禁使用星号、列表编号或括号。"
    "当用户需要查天气、定闹钟、控制智能家居设备（如开关空调灯光窗帘）、查航班导航快递音乐翻译或账单时，"
    "必须在开头直接输出<|tool_call>call:函数名{...}<tool_call|>调用对应工具，不要在工具调用前输出普通文字；"
    "收到工具返回结果后，用自然口语把关键结果简短告诉用户。"
)


def build_system_prompt(
    tool_declarations: str,
    skill_registry: Optional[SkillRegistry] = None,
    memory_hint: str = "",
) -> str:
    """Compose the full Gemma-4 `<|turn>system...<turn|>` block."""
    reg = skill_registry or SkillRegistry()
    extra = reg.active_guidance(memory_hint=memory_hint)
    body = SPOKEN_PERSONA_PROMPT
    if extra:
        body = f"{body}\n{extra}"
    return f"<|turn>system\n{body}{tool_declarations}<turn|>\n"
